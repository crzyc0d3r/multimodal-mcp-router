"""Offline demo: the same Router -> Specialist -> Responder pipeline without an LLM.

The MCP server is started in-process over stdio with the ``mcp`` client, the
deterministic router picks the modality, a scripted "specialist" calls the
right tools, and a template "responder" writes the answer from the tool
results. It exercises the whole plumbing - server, transport, tools, routing -
and needs no API key.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Sequence

from .mcp_client import MCPToolClient
from .router import RouteDecision, default_path_for, route

DEFAULT_QUERIES: tuple[str, ...] = (
    "What colours dominate the sunset_gradient image and what does it show?",
    "How long is the tone_440hz audio clip and what is its sample rate?",
    "Search the docs: what does Pixeltable do with computed columns?",
)


@dataclass
class DemoResult:
    """One query's journey through the pipeline."""

    query: str
    decision: RouteDecision
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    answer: str = ""


def pick_path(decision: RouteDecision, known_media: Sequence[str]) -> str | None:
    """The file the specialist should look at: mentioned path, else first file of that modality."""
    for path in decision.paths:
        if path in known_media:
            return path
    return default_path_for(decision.modality, known_media)


def specialist_plan(decision: RouteDecision, query: str, path: str | None) -> list[tuple[str, dict[str, Any]]]:
    """Which tools a specialist of this modality calls (deterministic stand-in for the agent)."""
    if decision.modality == "text":
        return [("search_text", {"query": query, "top_k": 3})]
    if path is None:
        return [("list_media", {})]
    if decision.modality == "image":
        return [("image_caption", {"path": path}), ("image_info", {"path": path})]
    if decision.modality == "audio":
        return [("audio_info", {"path": path})]
    return [("video_frames", {"path": path, "n": 3})]


def compose_answer(modality: str, calls: list[dict[str, Any]]) -> str:
    """Template responder: turns tool results into a short answer (no LLM)."""
    results = {c["tool"]: c["result"] for c in calls}
    for result in results.values():
        if isinstance(result, dict) and "error" in result:
            return f"The {modality} specialist could not complete the request: {result.get('message', result['error'])}"
    if modality == "image":
        info, caption = results.get("image_info", {}), results.get("image_caption", {})
        by_name: dict[str, float] = {}
        for colour in info.get("dominant_colours", []):
            by_name[colour["name"]] = by_name.get(colour["name"], 0.0) + colour["share"]
        colours = ", ".join(f"{name} ({share:.0%})" for name, share in sorted(by_name.items(), key=lambda kv: -kv[1])[:3])
        return (
            f"{caption.get('caption', '')} The file {info.get('path')} is a {info.get('width')}x{info.get('height')} "
            f"{info.get('format')} in {info.get('mode')} mode; dominant colours: {colours}. "
            f"(caption source: {caption.get('source')})"
        )
    if modality == "audio":
        a = results.get("audio_info", {})
        return (
            f"{a.get('path')} lasts {a.get('duration_s')} s at {a.get('sample_rate_hz')} Hz with {a.get('channels')} channel(s); "
            f"RMS level {a.get('rms')}, peak {a.get('peak')}, dominant frequency {a.get('dominant_frequency_hz')} Hz."
        )
    if modality == "video":
        v = results.get("video_frames", {})
        frames = v.get("frames", [])
        described = "; ".join(f"frame {f['frame_index']}: {f['dominant_colours'][0]['name']}" for f in frames if f.get("dominant_colours"))
        return f"{v.get('path')} has {v.get('frame_count')} frames at {v.get('fps')} fps ({v.get('backend')}); sampled {len(frames)} frames - {described}."
    hits = results.get("search_text", {}).get("results", [])
    if not hits:
        return "No document matched the query."
    top = hits[0]
    return f"Best match: {top['path']} (score {top['score']}): \"{top['snippet']}\"" + (f" Also relevant: {', '.join(h['path'] for h in hits[1:])}." if len(hits) > 1 else "")


def run_demo(queries: Sequence[str] = DEFAULT_QUERIES, media_root: str | None = None, verbose: bool = True) -> list[DemoResult]:
    """Route every query, call the tools over MCP and compose an answer."""
    results: list[DemoResult] = []
    with MCPToolClient(media_root) as client:
        tools = client.list_tools()
        known_media = [item["path"] for item in client.call("list_media")["items"]]
        if verbose:
            print(f"MCP server up over stdio; tools: {', '.join(t['name'] for t in tools)}")
            print(f"media store: {len(known_media)} files -> {', '.join(known_media)}\n")
        for query in queries:
            decision = route(query, known_media)
            result = DemoResult(query, decision)
            path = pick_path(decision, known_media)
            for tool, arguments in specialist_plan(decision, query, path):
                result.tool_calls.append({"tool": tool, "arguments": arguments, "result": client.call(tool, **arguments)})
            result.answer = compose_answer(decision.modality, result.tool_calls)
            results.append(result)
            if verbose:
                _print_result(result)
    return results


def _print_result(result: DemoResult) -> None:
    print("=" * 78)
    print(f"QUERY      : {result.query}")
    print(f"ROUTER     : {result.decision.modality} (confidence {result.decision.confidence}) - {result.decision.reasons[0]}")
    print(f"SPECIALIST : {result.decision.modality}-specialist")
    for call in result.tool_calls:
        payload = json.dumps(call["result"], ensure_ascii=False)
        print(f"  -> {call['tool']}({', '.join(f'{k}={v!r}' for k, v in call['arguments'].items())})")
        print(f"     {payload[:300]}{'...' if len(payload) > 300 else ''}")
    print(f"RESPONDER  : {result.answer}\n")
