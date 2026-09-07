#!/usr/bin/env python
"""Run the multimodal client.

    python run_client.py --demo                      # offline: deterministic router + MCP tools, no LLM
    python run_client.py "How long is the tone clip?"  # CrewAI Router -> Specialist -> Responder (needs OPENAI_API_KEY)
    python run_client.py --demo --query "Pull 3 frames from colour_sweep.mp4"
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multimodal MCP router client.")
    parser.add_argument("query", nargs="?", help="User request for the CrewAI pipeline.")
    parser.add_argument("--demo", action="store_true", help="Offline demo without an LLM.")
    parser.add_argument("--query", dest="extra_queries", action="append", default=[], help="Demo query (repeatable; replaces the defaults).")
    parser.add_argument("--modality", choices=["text", "image", "audio", "video"], help="Force the modality instead of routing.")
    parser.add_argument("--media-root", default=None, help="Media directory (default: ./media).")
    parser.add_argument("--model", default=None, help="LLM id for the agents (default: env MODEL or gpt-4o-mini).")
    parser.add_argument("--json", action="store_true", help="Print the result as JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.demo:
        from client.demo import DEFAULT_QUERIES, run_demo

        queries = args.extra_queries or list(DEFAULT_QUERIES)
        results = run_demo(queries, args.media_root, verbose=not args.json)
        if args.json:
            print(json.dumps([{"query": r.query, "modality": r.decision.modality, "answer": r.answer, "tool_calls": r.tool_calls} for r in results], indent=2))
        return 0
    if not args.query:
        print("error: give a query, or use --demo for the offline path", file=sys.stderr)
        return 2
    if not os.environ.get("OPENAI_API_KEY"):
        print("error: OPENAI_API_KEY is not set (copy .env.example to .env); use --demo for the offline path", file=sys.stderr)
        return 2
    os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
    from client.crew import run_query

    result = run_query(args.query, modality=args.modality, llm=args.model, media_root=args.media_root)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"modality : {result['modality']} (via {result['routed_by']})")
        print(f"findings :\n{result['findings']}\n")
        print(f"answer   :\n{result['answer']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
