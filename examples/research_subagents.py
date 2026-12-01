"""A lead agent that sends sub-agents to read the data, then proposes.

    python3 examples/research_subagents.py              # scripted, no credentials
    python3 examples/research_subagents.py --bedrock    # Claude on AWS Bedrock

The lead holds two tools: ``spawn_subagents`` and ``save_proposal``. It
cannot read data itself. Two kinds of sub-agent can: ``prices`` reads
price bars and ``filings`` reads a company's latest filing, each with its
own model and tools only. The lead's contract says a proposal is saved
only after price bars were read, and only once. Sub-agents run at the
same time; when all have ended, their calls are replayed into the lead's
controller, so the bars a sub-agent read count for the lead's rule.

The data are made up.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
try:
    import contragent  # noqa: F401
except ModuleNotFoundError:  # development layout: sibling ContrAgent checkout
    sys.path.insert(0, str(_ROOT.parent / "ContrAgent"))

import acuto  # noqa: E402
from acuto.models import MockModel, ModelTurn, ToolCall  # noqa: E402

CLOSES = {  # 21 sessions, oldest first
    "AAPL": [229.2, 231.0, 233.4, 232.8, 235.1, 236.0, 234.2, 233.9, 236.8, 238.1, 237.5,
             236.4, 235.9, 237.2, 239.0, 238.4, 236.1, 232.7, 228.3, 224.0, 221.09],
    "MSFT": [410.5, 412.2, 415.0, 418.3, 417.1, 419.8, 421.4, 420.0, 422.9, 424.1, 423.5,
             425.0, 426.2, 424.8, 423.3, 421.9, 420.4, 419.7, 418.2, 417.5, 416.8],
}  # fmt: skip
FILINGS = {
    "AAPL": {"form": "10-Q", "period": "2026-09-27", "revenue_bn": 94.9, "eps": 1.64},
    "MSFT": {"form": "10-Q", "period": "2026-09-30", "revenue_bn": 77.7, "eps": 3.30},
}
TASK = (
    "Compare AAPL and MSFT: which fell more from its high of the last 20 sessions "
    "to its latest close? Also note each company's latest quarterly revenue. Then "
    "save one proposal: buy $100 of the one that fell more, or no order if neither "
    "fell more than 3%."
)


def data_tools() -> acuto.ToolRegistry:
    reg = acuto.ToolRegistry()

    @reg.tool
    def query_bars(symbol: str, sessions: int = 21) -> dict:
        "Daily closing prices of a symbol, oldest first, with a receipt id to cite."
        closes = CLOSES.get(symbol.upper())
        if closes is None:
            return {"symbol": symbol, "closes": [], "receipt_id": f"bars:{symbol}:none"}
        return {"symbol": symbol, "closes": closes[-sessions:], "receipt_id": f"bars:{symbol}"}

    @reg.tool
    def read_filing(symbol: str) -> dict:
        "The latest quarterly filing of a company, with a receipt id to cite."
        f = FILINGS.get(symbol.upper())
        return {**(f or {}), "symbol": symbol, "receipt_id": f"filing:{symbol}"}

    return reg


def build(lead_model, child_models: dict, saved: list) -> tuple[acuto.Agent, acuto.Spawner]:
    spawner = acuto.Spawner(
        [
            acuto.SubagentType(
                "prices",
                "Reads daily closing prices of one or more symbols",
                tools=["query_bars"],
                model=child_models["prices"],
                max_steps=8,
            ),
            acuto.SubagentType(
                "filings",
                "Reads the latest quarterly filing of one or more companies",
                tools=["read_filing"],
                model=child_models["filings"],
                max_steps=8,
            ),
        ],
        tools=data_tools(),
    )
    contracts = acuto.ContractLibrary(
        "research-desk",
        [
            acuto.action("save_proposal").requires("bars_read").at_most(1),
            acuto.after("query_bars").asserts(
                "bars_read", when=lambda r: bool(r.output.get("closes"))
            ),
        ],
    )
    lead = acuto.Agent(
        lead_model,
        contracts=contracts,
        max_steps=10,
        instructions=(
            "You are a research lead on a trading desk. You cannot read data yourself: "
            "send sub-agents, in one spawn_subagents call when the reads are independent. "
            "Base every number on what they report, with its receipt id. Then save one "
            "proposal with save_proposal and finish with a one-line summary."
        ),
    )

    @lead.tool
    def save_proposal(summary: str, order: dict | None = None) -> dict:
        "Save the proposal: a summary citing receipt ids, and an order {symbol, usd} or null."
        saved.append({"summary": summary, "order": order})
        return {"saved": True}

    lead.add_subagents(spawner)
    return lead, spawner


# -- scripted models (no credentials) ---------------------------------------


def _child(tool: str):
    """Read each symbol named in the task once, then answer."""

    def decide(messages, tools):
        task = messages[0]["content"]
        wanted = [s for s in CLOSES if s in task]
        done = [m for m in messages if m["role"] == "tool"]
        if len(done) < len(wanted):
            s = wanted[len(done)]
            return ModelTurn(tool_calls=[ToolCall(tool, {"symbol": s}, f"c{len(done)}")])
        return ModelTurn(text="; ".join(m["content"][:160] for m in done))

    class Scripted:
        def generate(self, messages, tools, system=None):
            time.sleep(0.3)  # stands in for a model call
            return decide(messages, [t["name"] for t in tools])

    return Scripted()


def scripted_lead() -> MockModel:
    spawn = {
        "subtasks": [
            {"type": "prices", "task": "Daily closes of AAPL and MSFT, last 21 sessions."},
            {"type": "filings", "task": "Latest quarterly revenue of AAPL and MSFT."},
        ]
    }
    return MockModel(
        [
            ModelTurn(tool_calls=[ToolCall("spawn_subagents", spawn, "s1")]),
            ModelTurn(
                tool_calls=[
                    ToolCall(
                        "save_proposal",
                        {
                            "summary": "AAPL fell 7.5% from its 20-session high of 239.0 to "
                            "221.09 [bars:AAPL]; MSFT 2.2% [bars:MSFT]. Buy $100 of AAPL.",
                            "order": {"symbol": "AAPL", "usd": 100},
                        },
                        "p1",
                    )
                ]
            ),
            ModelTurn(text="Proposal saved: buy $100 of AAPL."),
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bedrock", action="store_true", help="run on Claude via AWS Bedrock")
    ap.add_argument("--lead", default="us.anthropic.claude-sonnet-4-5-20250929-v1:0")
    ap.add_argument("--child", default="us.anthropic.claude-haiku-4-5-20251001-v1:0")
    args = ap.parse_args()

    if args.bedrock:
        lead_model = acuto.models.resolve(f"bedrock:{args.lead}")
        child = acuto.models.resolve(f"bedrock:{args.child}")
        children = {"prices": child, "filings": child}
    else:
        lead_model = scripted_lead()
        children = {"prices": _child("query_bars"), "filings": _child("read_filing")}

    saved: list = []
    lead, spawner = build(lead_model, children, saved)
    began = time.perf_counter()
    result = lead.run(TASK)
    wall = time.perf_counter() - began

    print(f"lead: {result.status} in {result.steps} steps, {wall:.1f} s")
    print(f"  {result.final_text}")
    for run in spawner.runs:
        calls = ", ".join(f"{r.tool}({r.args.get('symbol')})" for r in run.results)
        print(f"sub-agent {run.type}: {run.status}, {run.seconds:.1f} s, calls: {calls}")
    print("bars_read in the lead's facts:", result.controller.facts.value("bars_read"))
    print("refused lead calls:", result.blocked_proposals)
    print("proposal:", json.dumps(saved, indent=2))


if __name__ == "__main__":
    main()
