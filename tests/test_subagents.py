"""Sub-agents: spawn_subagents runs typed sub-agents at once, waits for all,
gives each the parent's contracts on its tools, and replays their calls."""

from __future__ import annotations

import threading
import time

import pytest
from contragent.formulas import F, G, Atom, Implies

import acuto
from acuto import Controller, ContractLibrary, CustomRule, Spawner, SubagentType, action, after
from acuto.models import MockModel, ModelTurn, ToolCall
from acuto.tools import ToolRegistry


class Policy:
    """A stateless model: the turn depends only on the messages, so one
    instance can serve sub-agents running at the same time."""

    def __init__(self, decide, delay: float = 0.0):
        self.decide = decide
        self.delay = delay
        self.seen_tools: list[list[str]] = []
        self.systems: list[str | None] = []
        self._lock = threading.Lock()

    def generate(self, messages, tools, system=None):
        with self._lock:
            self.seen_tools.append([t["name"] for t in tools])
            self.systems.append(system)
        if self.delay:
            time.sleep(self.delay)
        return self.decide(messages, [t["name"] for t in tools])


def read_once(tool: str, args_of=lambda task: {}):
    """Call ``tool`` once, then answer with what came back."""

    def decide(messages, tools):
        results = [m for m in messages if m["role"] == "tool"]
        if not results:
            return ModelTurn(tool_calls=[ToolCall(tool, args_of(messages[0]["content"]), "c1")])
        return ModelTurn(text=f"done: {results[-1]['content']}")

    return decide


@pytest.fixture
def world():
    return {"bars": [], "saved": []}


@pytest.fixture
def registry(world):
    reg = ToolRegistry()

    @reg.tool
    def query_bars(symbol: str = "AAPL") -> dict:
        "Price bars of a symbol."
        world["bars"].append(symbol)
        return {"symbol": symbol, "close": 150.29, "receipt_id": f"r_{symbol}"}

    @reg.tool
    def read_filing(symbol: str = "AAPL") -> dict:
        "Latest filing of a symbol."
        return {"symbol": symbol, "revenue": 94.9, "receipt_id": f"f_{symbol}"}

    @reg.tool
    def save_proposal(text: str = "") -> dict:
        "Save the proposal."
        world["saved"].append(text)
        return {"saved": True}

    return reg


def spawn_args(*pairs):
    return {"subtasks": [{"type": t, "task": task} for t, task in pairs]}


# -- the tool itself ------------------------------------------------------


def test_children_run_at_once_and_the_call_returns_when_all_end(registry):
    slow = Policy(read_once("query_bars"), delay=0.2)
    spawner = Spawner(
        [SubagentType("prices", "Read bars", tools=["query_bars"], model=slow)],
        tools=registry,
        serialize_tools=False,
    )
    began = time.perf_counter()
    out = spawner.spawn(**spawn_args(("prices", "AAPL"), ("prices", "MSFT"), ("prices", "NVDA")))
    wall = time.perf_counter() - began
    # Each sub-agent makes two model calls of 0.2 s: 0.4 s each, 1.2 s in a row.
    assert wall < 0.9
    assert [r["status"] for r in out["results"]] == ["completed"] * 3
    assert all(r["answer"].startswith("done:") for r in out["results"])
    assert [r["calls"][0]["tool"] for r in out["results"]] == ["query_bars"] * 3


def test_report_per_status(registry):
    def forever(messages, tools):
        return ModelTurn(tool_calls=[ToolCall("query_bars", {}, "c")])

    def boom(messages, tools):
        raise RuntimeError("provider down")

    types = [
        SubagentType("ok", "answers", tools=["query_bars"], model=Policy(read_once("query_bars"))),
        SubagentType(
            "loop", "never stops", tools=["query_bars"], model=Policy(forever), max_steps=2
        ),
        SubagentType(
            "stuck",
            "its only tool is never allowed",
            tools=["read_filing"],
            model=Policy(read_once("read_filing")),
            rules=[action("read_filing").requires("never_true")],
        ),
        SubagentType("crash", "its model raises", tools=["query_bars"], model=Policy(boom)),
    ]
    out = Spawner(types, tools=registry).spawn(
        **spawn_args(("ok", "a"), ("loop", "b"), ("stuck", "c"), ("crash", "d"))
    )
    status = {r["type"]: r for r in out["results"]}
    assert status["ok"]["status"] == "completed"
    assert status["loop"]["status"] == "max_steps"
    assert status["stuck"]["status"] == "dead_end"
    assert status["crash"]["status"] == "error"
    assert "provider down" in status["crash"]["error"]


def test_bad_subtasks_are_refused_before_anything_runs(registry, world):
    model = Policy(read_once("query_bars"))
    spawner = Spawner(
        [SubagentType("prices", "Read bars", tools=["query_bars"], model=model)],
        tools=registry,
        max_per_call=2,
    )
    with pytest.raises(ValueError, match="unknown type 'news'"):
        spawner.spawn(**spawn_args(("prices", "a"), ("news", "b")))
    with pytest.raises(ValueError, match="at most 2"):
        spawner.spawn(**spawn_args(("prices", "a"), ("prices", "b"), ("prices", "c")))
    assert world["bars"] == [] and model.seen_tools == []


def test_types_are_checked_when_the_spawner_is_built(registry):
    with pytest.raises(ValueError, match="unknown tools"):
        Spawner([SubagentType("x", "", tools=["nope"], model=MockModel([]))], tools=registry)
    with pytest.raises(ValueError, match="no model"):
        Spawner([SubagentType("x", "", tools=["query_bars"])], tools=registry)


def test_a_child_sees_only_its_tools_and_cannot_call_others(registry, world):
    def overreach(messages, tools):
        if not any(m["role"] == "tool" for m in messages):
            return ModelTurn(tool_calls=[ToolCall("save_proposal", {"text": "sneaky"}, "c")])
        return ModelTurn(text="gave up")

    model = Policy(overreach)
    out = Spawner(
        [SubagentType("prices", "Read bars", tools=["query_bars"], model=model)], tools=registry
    ).spawn(**spawn_args(("prices", "x")))
    assert world["saved"] == []
    assert model.seen_tools[0] == ["query_bars"]
    assert out["results"][0]["calls"] == []


# -- contracts ------------------------------------------------------------


def test_parent_rules_on_a_held_tool_travel_with_it(registry):
    parent = Controller(
        ContractLibrary(
            "desk",
            [
                action("query_bars").requires("market_open"),
                action("save_proposal").requires_before("query_bars"),
            ],
        ),
        tools=registry,
    )
    model = Policy(read_once("query_bars"))
    spawner = Spawner(
        [SubagentType("prices", "Read bars", tools=["query_bars"], model=model)],
        tools=registry,
        parent=parent,
    )
    names = [c.name for c in spawner.contracts_for(spawner.types["prices"]).contracts]
    assert any("query_bars" in n for n in names)
    assert not any("save_proposal" in n for n in names)

    closed = spawner.spawn(**spawn_args(("prices", "AAPL")))
    assert closed["results"][0]["status"] == "dead_end"  # market_open is not a fact

    parent.assert_fact("market_open")  # the child starts from the parent's facts
    opened = spawner.spawn(**spawn_args(("prices", "AAPL")))
    assert opened["results"][0]["status"] == "completed"


def test_eventualities_and_obligations_stay_with_the_parent(registry):
    eventually = CustomRule(F(Atom("called", "query_bars")), name="eventually read bars")
    safety = CustomRule(
        G(Implies(Atom("called", "query_bars"), Atom("fact", "market_open"))), name="only when open"
    )
    parent = Controller(
        ContractLibrary(
            "desk", [eventually, safety, acuto.when("alert").obligates("query_bars", args={})]
        ),
        tools=registry,
    )
    spawner = Spawner(
        [SubagentType("prices", "", tools=["query_bars"], model=Policy(read_once("query_bars")))],
        tools=registry,
        parent=parent,
    )
    cc = spawner.contracts_for(spawner.types["prices"])
    assert [c.name for c in cc.contracts] == ["only when open"]
    assert cc.obligations == []


def test_a_precedence_rule_counts_the_parents_earlier_calls(registry):
    parent = Controller(
        ContractLibrary("desk", [action("read_filing").requires_before("query_bars")]),
        tools=registry,
    )
    parent.execute(("query_bars", {"symbol": "AAPL"}))  # the parent read bars itself
    spawner = Spawner(
        [
            SubagentType(
                "filings", "", tools=["read_filing"], model=Policy(read_once("read_filing"))
            )
        ],
        tools=registry,
        parent=parent,
    )
    out = spawner.spawn(**spawn_args(("filings", "AAPL")))
    assert out["results"][0]["status"] == "completed"
    assert out["results"][0]["calls"][0]["ok"] is True


def test_type_rules_add_to_what_is_inherited(registry):
    model = Policy(read_once("query_bars", lambda task: {"symbol": task}))
    spawner = Spawner(
        [
            SubagentType(
                "prices",
                "",
                tools=["query_bars"],
                model=model,
                rules=[action("query_bars").forbidden_when("halted")],
            )
        ],
        tools=registry,
        parent=Controller(ContractLibrary("desk", []), tools=registry, facts={"halted": True}),
    )
    out = spawner.spawn(**spawn_args(("prices", "AAPL")))
    assert out["results"][0]["status"] == "dead_end"


# -- replay ---------------------------------------------------------------


def _desk(world, registry, spawner, script):
    lib = ContractLibrary(
        "desk",
        [
            action("save_proposal").requires("symbol_read"),
            after("query_bars").asserts("symbol_read"),
        ],
    )
    agent = acuto.Agent(MockModel(script), tools=registry, contracts=lib)
    agent.add_subagents(spawner)
    return agent


def test_replay_lets_the_parent_rules_count_what_children_did(registry, world):
    spawner = Spawner(
        [SubagentType("prices", "", tools=["query_bars"], model=Policy(read_once("query_bars")))],
        tools=registry,
    )
    script = [
        ModelTurn(tool_calls=[ToolCall("spawn_subagents", spawn_args(("prices", "AAPL")), "s")]),
        ModelTurn(tool_calls=[ToolCall("save_proposal", {"text": "hold"}, "p")]),
        ModelTurn(text="saved"),
    ]
    agent = _desk(world, registry, spawner, script)
    result = agent.run("Should I buy AAPL?")
    assert result.status == "completed"
    assert world["saved"] == ["hold"]
    assert result.controller.facts.value("symbol_read") is True
    assert result.blocked_proposals == 0
    # The parent's model was not offered save_proposal before the spawn.
    assert "save_proposal" not in agent.model.calls[0]["tools"]


def test_without_replay_the_parent_rules_do_not_see_child_work(registry, world):
    spawner = Spawner(
        [SubagentType("prices", "", tools=["query_bars"], model=Policy(read_once("query_bars")))],
        tools=registry,
        replay=False,
    )
    script = [
        ModelTurn(tool_calls=[ToolCall("spawn_subagents", spawn_args(("prices", "AAPL")), "s")]),
        ModelTurn(tool_calls=[ToolCall("save_proposal", {"text": "hold"}, "p")]),
        ModelTurn(text="could not save"),
    ]
    result = _desk(world, registry, spawner, script).run("Should I buy AAPL?")
    assert world["saved"] == []
    assert result.blocked_proposals == 1


def test_a_custom_replay_gets_every_call_with_its_output(registry):
    seen = []
    spawner = Spawner(
        [
            SubagentType(
                "prices",
                "",
                tools=["query_bars"],
                model=Policy(read_once("query_bars", lambda task: {"symbol": task})),
            )
        ],
        tools=registry,
        replay=lambda result, run: seen.append(
            (run.type, result.tool, result.output["receipt_id"])
        ),
    )
    spawner.spawn(**spawn_args(("prices", "AAPL"), ("prices", "MSFT")))
    assert seen == [("prices", "query_bars", "r_AAPL"), ("prices", "query_bars", "r_MSFT")]
    assert [r.results[0].output["close"] for r in spawner.runs] == [150.29, 150.29]


def test_a_parent_in_its_own_loop(registry, world):
    """The parent need not run on acuto's loop: bind its controller and
    dispatch spawn_subagents through it like any other tool."""
    reg = ToolRegistry()
    for name in registry.names():
        reg.register(registry.get(name))
    parent = Controller(
        ContractLibrary(
            "desk",
            [
                action("save_proposal").requires("symbol_read"),
                after("query_bars").asserts("symbol_read"),
            ],
        ),
        tools=reg,
    )
    spawner = Spawner(
        [SubagentType("prices", "", tools=["query_bars"], model=Policy(read_once("query_bars")))],
        tools=registry,
        parent=parent,
    )
    reg.register(spawner.tool())
    assert not parent.verify(("save_proposal", {"text": "x"})).allowed
    outcome = parent.execute(("spawn_subagents", spawn_args(("prices", "AAPL"))))
    assert outcome.result.ok
    assert outcome.result.output["results"][0]["status"] == "completed"
    assert parent.execute(("save_proposal", {"text": "x"})).result.ok
    assert world["saved"] == ["x"]


def test_outputs_are_reported_only_when_asked_and_clipped(registry):
    def make(outputs):
        return Spawner(
            [
                SubagentType(
                    "prices", "", tools=["query_bars"], model=Policy(read_once("query_bars"))
                )
            ],
            tools=registry,
            outputs=outputs,
            output_limit=20,
        )

    plain = make(False).spawn(**spawn_args(("prices", "a")))["results"][0]["calls"][0]
    full = make(True).spawn(**spawn_args(("prices", "a")))["results"][0]["calls"][0]
    assert "output" not in plain
    assert full["output"].endswith("more characters]")


def test_the_tool_description_lists_the_types(registry):
    tool = Spawner(
        [
            SubagentType("prices", "Read price bars", tools=["query_bars"], model=MockModel([])),
            SubagentType("filings", "Read SEC filings", tools=["read_filing"], model=MockModel([])),
        ],
        tools=registry,
    ).tool()
    assert tool.name == "spawn_subagents"
    assert "prices: Read price bars" in tool.description
    assert tool.parameters["properties"]["subtasks"]["items"]["properties"]["type"]["enum"] == [
        "filings",
        "prices",
    ]


def test_state_a_parent_keeps_in_post_hooks_follows_by_default(registry, world):
    """A parent shaped like a trading desk: what it has read lives in its own
    object, updated by a post hook, and a ctx rule reads it. Replay runs the
    hook on the sub-agents' calls, so nothing else needs wiring."""

    class Desk:
        def __init__(self):
            self.symbols: set[str] = set()

        def note(self, action, result):
            if result.ok and action.tool == "query_bars":
                self.symbols.add(result.output["symbol"])

        def context(self, action, facts):
            seen = action.args.get("symbol") in self.symbols
            return {"target_read": "yes" if seen else "no"}

    desk = Desk()
    save = Atom("called", "save_proposal")
    parent = Controller(
        ContractLibrary(
            "desk",
            [CustomRule(G(Implies(save, Atom("ctx", "target_read", "yes"))), name="read it first")],
        ),
        tools=registry,
        context_deriver=desk.context,
        post_hooks=[desk.note],
    )
    spawner = Spawner(
        [
            SubagentType(
                "prices",
                "",
                tools=["query_bars"],
                model=Policy(read_once("query_bars", lambda task: {"symbol": task})),
            )
        ],
        tools=registry,
        parent=parent,
    )
    assert not parent.verify(("save_proposal", {"symbol": "AAPL"})).allowed
    spawner.spawn(**spawn_args(("prices", "AAPL")))
    assert desk.symbols == {"AAPL"}
    assert parent.verify(("save_proposal", {"symbol": "AAPL"})).allowed
    assert not parent.verify(("save_proposal", {"symbol": "MSFT"})).allowed
