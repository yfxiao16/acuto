# Sub-agents

A parent agent can hand subtasks to sub-agents, run them at the same
time, and wait for their reports. Each sub-agent is an Acuto run of its
own, with its own tools, model and controller. This page covers what the
developer decides, what the parent decides, how the contracts are
handed down, and how the parent's contracts see what the sub-agents did.

Status: new in 0.2.0a1. The interface may still change before 0.2.0.

## Who decides what

| Decision | Who | When |
|---|---|---|
| The kinds of sub-agent, with their tools, model, step budget and instructions | the developer (`SubagentType`) | in code |
| Whether to spawn, how many, of which kind, with which task | the parent model | at run time |
| A sub-agent's contract | derived from the parent's, plus the type's own rules | at spawn |
| When a sub-agent stops | the sub-agent (it answers), or its step budget | during its run |

## Wiring

```python
import acuto

spawner = acuto.Spawner(
    [
        acuto.SubagentType("prices", "Reads daily closes", tools=["query_bars"], model=haiku),
        acuto.SubagentType("filings", "Reads the latest filing", tools=["read_filing"],
                           model=haiku, max_steps=8),
    ],
    tools=data_registry,          # holds every tool a type names
)

lead = acuto.Agent(opus, contracts=desk_contracts)
lead.add_subagents(spawner)       # registers spawn_subagents, binds on every run
lead.run("Compare AAPL and MSFT ...")
```

A parent that runs in its own loop binds its controller and dispatches
the tool like any other:

```python
controller = acuto.Controller(desk_contracts, tools=registry)
spawner.bind(controller)
registry.register(spawner.tool())
outcome = controller.execute(("spawn_subagents", {"subtasks": [...]}))
```

## What a spawn does

The parent calls `spawn_subagents({"subtasks": [{"type": ..., "task": ...}, ...]})`.

1. **Contracts.** Each sub-agent's controller gets the parent's safety
   contracts on the tools it holds: a rule written with `action(t)` when
   it holds `t`, and a raw formula when it names a call of a tool it
   holds. The parent's `after(t)` fact extractors for its tools come
   along, and the type's own `rules` are added. Contracts that demand
   something eventually happen, and obligations (`when(...)`), stay with
   the parent. No model writes or checks these contracts.
2. **Start.** Every sub-agent starts at once, in its own thread, from the
   parent's facts and the parent's call history (a "read before" or a
   count rule judges the whole trace, not only the sub-agent's part). It
   sees only its tools and its task, not the parent's conversation.
3. **Wait.** The call blocks until every sub-agent has ended. The
   result is the signal that they have.
4. **Replay.** In the order of the subtasks, each call a sub-agent ran is
   committed into the parent's controller with its result, so the
   parent's fact extractors and monitors see it, and the parent
   controller's `post_hooks` run on it as if the parent had made the call.
5. **Report.** One entry per subtask, in order:

```json
{"results": [
  {"type": "prices", "task": "...", "status": "completed",
   "answer": "AAPL fell 7.5% from 239.00 to 221.09 (bars:AAPL) ...",
   "calls": [{"tool": "query_bars", "args": {"symbol": "AAPL"}, "ok": true}]},
  {"type": "filings", "task": "...", "status": "max_steps", "answer": null, "calls": [...]}
]}
```

| Status | Meaning |
|---|---|
| `completed` | the sub-agent answered |
| `max_steps` | it ran out of steps; its calls so far are reported and replayed |
| `dead_end` | its contracts left it no call to make |
| `error` | its model or the harness raised; `error` holds the message. Other sub-agents are not affected |

`spawner.runs` keeps every `SubagentRun`, with each call's full
`ToolResult`.

## Options

- State the parent keeps beside its controller (which symbols were
  read, say) follows its sub-agents with no extra wiring when it is
  updated in a post hook: `Controller(..., post_hooks=[desk.note])`.
  Code that updates it after `controller.execute(...)` returns sees only
  the parent's own calls.
- `replay=callable(result, run)` replaces step 4; `replay=False` skips it.
- `outputs=True`: put each call's output in the parent's report, clipped
  to `output_limit` characters. By default the parent sees answers and
  call arguments only, which keeps its context small.
- `serialize_tools=True` (default): one tool call at a time across
  sub-agents; model calls still overlap. Turn it off for thread-safe
  tools.
- `max_per_call` (default 8), `max_workers` (default: one per subtask).

## Limits

- A count limit (`at_most`) is judged per sub-agent from the parent's
  count, not across sub-agents running at the same time.
- Sub-agents do not talk to each other or to the parent while they run,
  and cannot spawn sub-agents of their own.
- The parent waits for all sub-agents of a call; it cannot continue
  while they run. It may call `spawn_subagents` again later in its run.
- Nothing checks that the sub-agents' contracts together imply the
  parent's. They are copies, so a sub-agent cannot do what the parent
  could not; but an obligation or an eventuality is the parent's to meet.

`examples/research_subagents.py` runs a lead with two kinds of sub-agent,
scripted by default and on AWS Bedrock with `--bedrock`.
