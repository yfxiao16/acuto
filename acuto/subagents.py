"""Sub-agents: a parent agent hands subtasks to sub-agents and waits for them.

The developer declares the kinds of sub-agent the parent may use
(:class:`SubagentType`: its tools, model, step budget, instructions). The
parent gets one tool, ``spawn_subagents``. When it calls the tool with a
list of ``{type, task}`` subtasks, the :class:`Spawner`:

1. gives each sub-agent its contract: the parent's safety contracts that
   mention a tool the sub-agent holds, copied as they are ("rules travel
   with tools"), the parent's fact extractors for those tools, and the
   type's own rules. Nothing is written by a model and nothing is checked
   for refinement. A sub-agent can call only the tools of its type.
2. starts every sub-agent at once, each in its own thread and its own
   Acuto loop under its own :class:`~acuto.controller.Controller`, which
   starts from the parent's facts and the parent's call history (so a
   precedence or a count rule judges the whole system's trace);
3. waits until every sub-agent has ended: it answered (``completed``), ran
   out of steps (``max_steps``), had no admissible call left
   (``dead_end``), or raised (``error``);
4. replays, in the order of the subtasks, every call the sub-agents made
   into the parent's controller, so the parent's contracts count work its
   sub-agents did ("the symbol was read before the order"), and runs the
   parent controller's ``post_hooks`` on each, so state the parent keeps
   in those hooks follows too. ``replay`` can replace this step;
5. returns one report per sub-agent as the tool's result.

The call blocks until all sub-agents are done, so its result is the
signal that they are. The parent may call the tool again later in its run.

    from acuto.subagents import Spawner, SubagentType

    spawner = Spawner(
        [SubagentType("prices", "Read price bars", tools=["query_bars"], model=haiku)],
        tools=registry,
    )
    spawner.bind(parent_controller)        # or: agent.add_subagents(spawner)
    parent_tools.register(spawner.tool())

Obligations (``when(...).obligates(...)``) stay with the parent: a
sub-agent is never obliged to act. A count limit (``at_most``) is judged
per sub-agent from the parent's count, not across sub-agents running at
the same time.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

from contragent.kernel import demands_eventuality

from acuto.contracts import CompiledContracts, Contract, compile_contracts
from acuto.controller import Controller
from acuto.decisions import ProposedAction
from acuto.loop import run
from acuto.models.base import Model
from acuto.tools import Tool, ToolRegistry, ToolResult

TOOL_NAME = "spawn_subagents"

# Atom predicates whose first argument names a tool.
_TOOL_ATOMS = frozenset({"called", "called_with", "count_with", "count"})

DEFAULT_SYSTEM = (
    "You are a sub-agent. Another agent gave you one task; you cannot ask it "
    "questions. Use your tools to do the task, then reply with your answer as "
    "plain text and no tool call. State the exact values you found and the "
    "call each came from (an id or receipt the tool returned, if any). If a "
    "value could not be found, say so instead of guessing."
)


@dataclass
class SubagentType:
    """A kind of sub-agent the parent may spawn, defined by the developer.

    ``tools`` are names in the :class:`Spawner`'s registry. ``model``
    falls back to the Spawner's. ``system`` replaces the default
    instructions; ``rules`` are contract specs (``acuto.action(...)``,
    ``CustomRule``, ...) added to the contracts the sub-agent inherits."""

    name: str
    description: str
    tools: list[str]
    model: Model | None = None
    max_steps: int = 12
    system: str | None = None
    rules: list = field(default_factory=list)


@dataclass
class SubagentRun:
    """What one sub-agent did. ``results`` holds every executed call with
    its full output, in order; :meth:`report` is what the parent sees."""

    type: str
    task: str
    status: str  # "completed" | "max_steps" | "dead_end" | "error"
    answer: str | None = None
    results: list[ToolResult] = field(default_factory=list)
    refused: list[dict] = field(default_factory=list)  # {tool, args, reasons}
    facts: dict[str, Any] = field(default_factory=dict)  # established by this run
    violations: list[str] = field(default_factory=list)
    steps: int = 0
    model_calls: int = 0
    seconds: float = 0.0
    error: str | None = None

    def report(self, *, outputs: bool = False, limit: int = 2000) -> dict:
        calls = []
        for r in self.results:
            c: dict[str, Any] = {"tool": r.tool, "args": r.args, "ok": r.ok}
            if not r.ok:
                c["error"] = (r.error or "")[:limit]
            elif outputs:
                c["output"] = _clip(r.output, limit)
            calls.append(c)
        out: dict[str, Any] = {
            "type": self.type,
            "task": self.task,
            "status": self.status,
            "answer": self.answer,
            "calls": calls,
        }
        if self.facts:
            out["facts"] = self.facts
        if self.refused:
            out["refused"] = self.refused[:10]
        if self.violations:
            out["violations"] = self.violations
        if self.error:
            out["error"] = self.error
        return out


class Spawner:
    """The ``spawn_subagents`` tool of one parent agent.

    ``types`` are the kinds of sub-agent on offer, ``tools`` a registry
    holding every tool any type names, ``model`` the default model.
    ``replay`` is called with each executed sub-agent call (a
    :class:`ToolResult`) and the :class:`SubagentRun` it came from, after
    all sub-agents of a spawn have ended; the default commits the call into
    the bound parent controller and runs that controller's ``post_hooks``
    on it. Keep the state your parent tracks beside the controller in a
    post hook and sub-agents need no extra wiring. Pass ``replay=False``
    to skip replay.
    ``serialize_tools`` runs one tool call at a time across sub-agents
    (model calls still overlap); turn it off for thread-safe tools.
    ``outputs`` puts each call's output in the parent's report, clipped to
    ``output_limit`` characters; by default the parent sees the answers
    and the calls' arguments only."""

    def __init__(
        self,
        types: Iterable[SubagentType],
        *,
        tools: ToolRegistry | Iterable[Tool],
        model: Model | None = None,
        parent: Controller | None = None,
        replay: Callable[[ToolResult, SubagentRun], None] | bool | None = None,
        max_per_call: int = 8,
        max_workers: int | None = None,
        serialize_tools: bool = True,
        outputs: bool = False,
        output_limit: int = 2000,
        name: str = TOOL_NAME,
    ) -> None:
        self.types = {t.name: t for t in types}
        if not self.types:
            raise ValueError("a Spawner needs at least one SubagentType")
        if isinstance(tools, ToolRegistry):
            self.registry = tools
        else:
            self.registry = ToolRegistry()
            for t in tools:
                self.registry.register(t)
        for t in self.types.values():
            missing = [n for n in t.tools if n not in self.registry]
            if missing:
                raise ValueError(f"sub-agent type {t.name!r} names unknown tools: {missing}")
            if t.model is None and model is None:
                raise ValueError(f"sub-agent type {t.name!r} has no model and the Spawner none")
            if name in t.tools:
                raise ValueError(f"sub-agent type {t.name!r} may not hold {name!r}")
        self.model = model
        self.parent = parent
        self.replay = replay
        self.max_per_call = max_per_call
        self.max_workers = max_workers
        self.serialize_tools = serialize_tools
        self.outputs = outputs
        self.output_limit = output_limit
        self.name = name
        self._lock = threading.Lock()
        self.runs: list[SubagentRun] = []  # every sub-agent run, in order

    # -- wiring ---------------------------------------------------------

    def bind(self, parent: Controller) -> None:
        """The parent's controller: whose contracts sub-agents inherit and
        into which their calls are replayed. Bind it before the parent
        runs; ``Agent.add_subagents`` does this on every run."""
        self.parent = parent

    def describe(self) -> str:
        lines = [
            "Hand subtasks to sub-agents that run at the same time, and wait "
            "for all of them. Each sub-agent sees only its task (not this "
            "conversation), so write a complete, self-contained task. The "
            "result has one report per subtask, in order: its status "
            "(completed, max_steps, dead_end, error), its answer and the "
            "calls it made. Sub-agent types:"
        ]
        for t in self.types.values():
            lines.append(f"- {t.name}: {t.description} (tools: {', '.join(t.tools)})")
        return "\n".join(lines)

    def tool(self) -> Tool:
        return Tool(
            name=self.name,
            description=self.describe(),
            parameters={
                "type": "object",
                "properties": {
                    "subtasks": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": self.max_per_call,
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {"type": "string", "enum": sorted(self.types)},
                                "task": {"type": "string"},
                            },
                            "required": ["type", "task"],
                        },
                    }
                },
                "required": ["subtasks"],
            },
            fn=self.spawn,
        )

    # -- the tool -------------------------------------------------------

    def spawn(self, subtasks: list[dict]) -> dict:
        """Run the subtasks at once, wait for all, replay, and report."""
        problems = self._problems(subtasks)
        if problems:
            raise ValueError("; ".join(problems))
        start_facts = self.parent.facts.snapshot() if self.parent is not None else {}
        history = list(self.parent.symbolic.events) if self.parent is not None else []
        workers = self.max_workers or len(subtasks)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [
                pool.submit(self._run_one, self.types[s["type"]], s["task"], start_facts, history)
                for s in subtasks
            ]
            runs = [f.result() for f in futures]
        self.runs.extend(runs)
        for r in runs:  # in the order of the subtasks, after all have ended
            for result in r.results:
                self._replay(result, r)
        return {"results": [r.report(outputs=self.outputs, limit=self.output_limit) for r in runs]}

    def _problems(self, subtasks: Any) -> list[str]:
        if not isinstance(subtasks, list) or not subtasks:
            return ["subtasks must be a non-empty list of {type, task}"]
        out = []
        if len(subtasks) > self.max_per_call:
            out.append(f"at most {self.max_per_call} subtasks per call, got {len(subtasks)}")
        for i, s in enumerate(subtasks):
            if not isinstance(s, dict) or not isinstance(s.get("task"), str) or not s["task"]:
                out.append(f"subtask {i}: needs a non-empty 'task'")
            elif s.get("type") not in self.types:
                out.append(
                    f"subtask {i}: unknown type {s.get('type')!r}; one of {sorted(self.types)}"
                )
        return out

    def _replay(self, result: ToolResult, r: SubagentRun) -> None:
        if self.replay is False:
            return
        if callable(self.replay):
            self.replay(result, r)
            return
        if self.parent is None:
            return
        action = ProposedAction(result.tool, dict(result.args))
        self.parent.commit(action, result)
        # The parent's own after-call hooks see the call too, as if the
        # parent had run it: state a parent keeps beside its controller
        # ("which symbols were read") follows its sub-agents' work.
        executor = self.parent.executor
        for hook in executor.post_hooks if executor is not None else ():
            hook(action, result)

    # -- one sub-agent ----------------------------------------------------

    def contracts_for(self, t: SubagentType) -> CompiledContracts:
        """The sub-agent's contract: the parent's safety contracts that
        mention one of its tools, the parent's fact extractors for its
        tools, and the type's own rules."""
        held = set(t.tools)
        own = compile_contracts(list(t.rules))
        if self.parent is None:
            return own
        p: CompiledContracts = self.parent.symbolic.contracts
        inherited = [c for c in p.contracts if _mentions(c, held) and _is_safety(c)]
        return _merge(
            replace(
                p,
                contracts=inherited,
                extractors={k: list(v) for k, v in p.extractors.items() if k in held},
                invalidations={k: list(v) for k, v in p.invalidations.items() if k in held},
                obligations=[],
                asserted_by={
                    f: [x for x in ts if x in held]
                    for f, ts in p.asserted_by.items()
                    if any(x in held for x in ts)
                },
            ),
            own,
        )

    def _registry(self, t: SubagentType) -> ToolRegistry:
        reg = ToolRegistry()
        for n in t.tools:
            tool = self.registry.get(n)
            fn = self._serial(tool.fn) if self.serialize_tools else tool.fn
            reg.register(replace(tool, fn=fn))
        return reg

    def _serial(self, fn: Callable) -> Callable:
        def call(**args):
            with self._lock:
                return fn(**args)

        return call

    def _run_one(self, t: SubagentType, task: str, start_facts: dict, history: list) -> SubagentRun:
        began = time.perf_counter()
        out = SubagentRun(type=t.name, task=task, status="error")
        try:
            sym = self.parent.symbolic if self.parent is not None else None
            ctl = Controller(
                self.contracts_for(t),
                tools=self._registry(t),
                facts=start_facts,
                predicate_evaluator=getattr(sym, "_pe", None),
                context_deriver=getattr(sym, "_context_deriver", None),
                agent_id=f"subagent:{t.name}",
                post_hooks=[lambda action, result: out.results.append(result)],
            )
            # Answering is always open to a sub-agent, so a lone admissible
            # tool is not called for it unless stopping would break a rule.
            ctl.symbolic.idle_is_action = True
            for e in history:  # the parent's calls so far, as this trace's past
                if e.event_type == "tool_call":
                    ctl.symbolic.observe_call(e.tool, args=dict(e.args))
            result = run(
                task,
                model=t.model or self.model,
                tools=ctl.registry,
                controller=ctl,
                system=t.system or DEFAULT_SYSTEM,
                max_steps=t.max_steps,
            )
            out.status = result.status
            out.answer = result.final_text
            out.steps = result.steps
            out.model_calls = result.model_calls
            out.refused = [
                {"tool": rec.get("tool"), "args": rec.get("args"), "reasons": rec.get("reasons")}
                for rec in result.tracer.by_kind("action/blocked")
            ]
            out.violations = sorted(
                {
                    n
                    for rec in result.tracer.by_kind("contract/violation")
                    for n in rec.get("contracts", [])
                }
            )
            now = ctl.facts.snapshot()
            out.facts = {k: v for k, v in now.items() if start_facts.get(k) != v}
        except Exception as exc:  # noqa: BLE001 - one sub-agent's failure is its own
            out.status = "error"
            out.error = f"{type(exc).__name__}: {exc}"
        out.seconds = time.perf_counter() - began
        return out


def _mentions(c: Contract, held: set[str]) -> bool:
    # A rule built with ``action(tool)`` constrains that tool alone; its
    # prerequisites ("query before save") constrain nothing the holder of a
    # prerequisite does.
    if c.tool is not None:
        return c.tool in held
    for formula in (c.formula, c.assumption):
        for node in _walk(formula):
            pred = getattr(node, "predicate", None)
            args = getattr(node, "args", None)
            if pred in _TOOL_ATOMS and args and args[0] in held:
                return True
    return False


def _is_safety(c: Contract) -> bool:
    """A sub-agent inherits only what it can keep by refusing calls; an
    eventuality ("eventually save") stays with the parent."""
    try:
        return not demands_eventuality(c.formula)
    except Exception:  # noqa: BLE001 - unknown shape: keep it with the parent
        return False


def _walk(node: Any):
    if node is None:
        return
    yield node
    for attr in ("child", "left", "right", "arg"):
        sub = getattr(node, attr, None)
        if sub is not None:
            yield from _walk(sub)
    for sub in getattr(node, "children", None) or ():
        yield from _walk(sub)


def _merge(a: CompiledContracts, b: CompiledContracts) -> CompiledContracts:
    if not (b.contracts or b.extractors or b.invalidations or b.obligations):
        return a
    out = replace(
        a,
        contracts=a.contracts + b.contracts,
        extractors={k: list(v) for k, v in a.extractors.items()},
        invalidations={k: list(v) for k, v in a.invalidations.items()},
        obligations=a.obligations + b.obligations,
        fact_predicates=a.fact_predicates | b.fact_predicates,
        asserted_by={k: list(v) for k, v in a.asserted_by.items()},
        content_atoms={**a.content_atoms, **b.content_atoms},
    )
    for k, v in b.extractors.items():
        out.extractors.setdefault(k, []).extend(v)
    for k, v in b.invalidations.items():
        out.invalidations.setdefault(k, []).extend(v)
    for k, v in b.asserted_by.items():
        out.asserted_by.setdefault(k, []).extend(v)
    return out


def _clip(value: Any, limit: int) -> Any:
    text = value if isinstance(value, str) else repr(value)
    if len(text) <= limit:
        return value
    return text[:limit] + f"... [{len(text) - limit} more characters]"
