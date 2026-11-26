"""Command line interface.

    dispo plan --date 2023-06-15              run the evening cycle for that delivery date
    dispo explain --date 2023-06-15 --station ST017 --product 32
    dispo chat --date 2023-06-15 [--offline]  ask the agent (Claude if ANTHROPIC_API_KEY is set)
    dispo experiments [--days 30]             reproduce every table and figure in reports/
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from dispo_agent.agent import DispoAgent, make_chat
from dispo_agent.config import load_config
from dispo_agent.network import build_network


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="dispo", description="TOPSIS replenishment agent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "explain", "chat"):
        p = sub.add_parser(name)
        p.add_argument("--date", default="2023-06-15", help="delivery date (June 2023)")
        p.add_argument("--policy", default="topsis")
        p.add_argument("--supply", type=float, default=None, help="warehouse supply ratio override")
        if name == "explain":
            p.add_argument("--station", required=True)
            p.add_argument("--product", type=int, required=True)
        if name == "chat":
            p.add_argument("--offline", action="store_true")
            p.add_argument("-q", "--question", help="ask one question and exit")
    e = sub.add_parser("experiments")
    e.add_argument("--days", type=int, default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(a.config)
    net = build_network(cfg)

    if a.cmd == "experiments":
        from dispo_agent.experiments import run_all
        logging.getLogger().setLevel(logging.INFO)
        run_all(cfg, net, days=a.days)
        print("Reports written to reports/")
        return

    agent = DispoAgent.at_date(cfg, net, a.date, policy=a.policy, supply_ratio=a.supply)
    res = agent.run_cycle(write=True)
    if a.cmd == "plan":
        print(agent.briefing(res))
        print("\nFiles:\n" + "\n".join(f"  {k}: {v}" for k, v in res.files.items()))
    elif a.cmd == "explain":
        print(json.dumps(agent.tool_explain(a.station, a.product), indent=2, ensure_ascii=False))
    elif a.cmd == "chat":
        chat = make_chat(agent, offline=a.offline)
        print(f"[{type(chat).__name__}] plan for {res.summary['delivery_date']} ready. Type 'exit' to quit.")
        if a.question:
            print(chat.ask(a.question))
            return
        for q in sys.stdin:
            q = q.strip()
            if q in ("exit", "quit"):
                break
            if q:
                print(chat.ask(q), flush=True)


if __name__ == "__main__":
    main()
