"""End-to-end MCP round trip over stdio: spawn the server, list tools, call them."""

from __future__ import annotations

from pathlib import Path

import pytest

from client.demo import DEFAULT_QUERIES, run_demo
from client.mcp_client import MCPToolClient
from server.make_samples import make_samples
from server.mcp_server import TOOL_NAMES

MEDIA_ROOT = Path(__file__).resolve().parent.parent / "media"


@pytest.fixture(scope="module", autouse=True)
def samples() -> None:
    make_samples(MEDIA_ROOT)


def test_stdio_round_trip_lists_and_calls_tools() -> None:
    with MCPToolClient(media_root=MEDIA_ROOT) as client:
        tools = client.list_tools()
        assert {t["name"] for t in tools} == set(TOOL_NAMES)
        image_schema = next(t for t in tools if t["name"] == "image_info")["input_schema"]
        assert image_schema["required"] == ["path"]

        listing = client.call("list_media")
        assert listing["count"] >= 7
        info = client.call("audio_info", path="audio/tone_440hz.wav")
        assert info["duration_s"] == pytest.approx(1.0)
        missing = client.call("image_info", path="nope.png")
        assert missing["error"] == "not_found"
        search = client.call("search_text", query="Model Context Protocol tools", top_k=1)
        assert search["results"][0]["path"] == "docs/mcp_overview.txt"


def test_offline_demo_routes_three_queries() -> None:
    results = run_demo(DEFAULT_QUERIES, media_root=MEDIA_ROOT, verbose=False)
    assert [r.decision.modality for r in results] == ["image", "audio", "text"]
    assert all(r.answer and "could not" not in r.answer for r in results)
    assert results[0].tool_calls[0]["tool"] == "image_caption"
    assert "440" in results[1].answer
    assert "pixeltable_notes" in results[2].answer


def test_offline_demo_video_query() -> None:
    if not (MEDIA_ROOT / "video" / "colour_sweep.mp4").exists():
        pytest.skip("video sample unavailable")
    [result] = run_demo(["Grab a few frames from the colour_sweep video"], media_root=MEDIA_ROOT, verbose=False)
    assert result.decision.modality == "video"
    assert result.tool_calls[0]["tool"] == "video_frames"
    assert "frames" in result.answer
