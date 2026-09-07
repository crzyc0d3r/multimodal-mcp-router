"""FastMCP server exposing the multimodal tools.

Run it directly::

    python -m server.mcp_server --transport stdio                 # for Claude Desktop / CrewAI / any stdio client
    python -m server.mcp_server --transport streamable-http --port 8000   # served at http://127.0.0.1:8000/mcp

or via ``python run_server.py`` at the repository root. The tools are thin
wrappers around :mod:`server.tools`; every wrapper returns a JSON object and
converts failures into ``{"error": ..., "message": ...}`` so clients never see
a raw traceback.
"""

from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", message=".*incomplete definition.*")  # noisy pydantic-settings notice inside mcp

from mcp.server.fastmcp import FastMCP  # noqa: E402

from . import tools
from .store import MediaStore, make_store

DEFAULT_MEDIA_ROOT = Path(__file__).resolve().parent.parent / "media"

TOOL_NAMES = ("search_text", "image_info", "image_caption", "audio_info", "video_frames", "list_media")


def build_server(store: MediaStore, name: str = "multimodal-media", host: str = "127.0.0.1", port: int = 8000) -> FastMCP:
    """Create a FastMCP server whose tools operate on ``store``."""
    server = FastMCP(
        name,
        instructions=(
            "Tools for inspecting a local multimodal media store: full-text search over documents, "
            "image metadata and captions, audio properties, video frame sampling, and a listing of "
            "every available file. Paths are relative to the media root (use list_media first)."
        ),
        host=host,
        port=port,
        log_level="WARNING",
    )

    def guarded(fn, **kwargs: Any) -> dict[str, Any]:
        try:
            return fn(store, **kwargs)
        except Exception as exc:  # noqa: BLE001 - surface any failure as structured data
            return tools.describe_error(exc)

    @server.tool()
    def search_text(query: str, top_k: int = 3) -> dict[str, Any]:
        """Search the store's text documents with TF-IDF; returns ranked paths, scores and snippets."""
        return guarded(tools.search_text, query=query, top_k=top_k)

    @server.tool()
    def image_info(path: str) -> dict[str, Any]:
        """Width, height, mode, format, EXIF tags and dominant colours of an image in the store."""
        return guarded(tools.image_info, path=path)

    @server.tool()
    def image_caption(path: str) -> dict[str, Any]:
        """Caption an image: sidecar .txt if present, otherwise a metadata-based description."""
        return guarded(tools.image_caption, path=path)

    @server.tool()
    def audio_info(path: str) -> dict[str, Any]:
        """Duration, sample rate, channels, loudness and dominant frequency of an audio file (.wav natively)."""
        return guarded(tools.audio_info, path=path)

    @server.tool()
    def video_frames(path: str, n: int = 4) -> dict[str, Any]:
        """Sample n evenly spaced frames from a video, save them as PNGs and describe their colours."""
        return guarded(tools.video_frames, path=path, n=n)

    @server.tool()
    def list_media() -> dict[str, Any]:
        """List every file in the media store with its modality (text/image/audio/video) and size."""
        return guarded(tools.list_media)

    return server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multimodal MCP server.")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--media-root", default=os.environ.get("MEDIA_ROOT", str(DEFAULT_MEDIA_ROOT)))
    parser.add_argument("--store", choices=["filesystem", "pixeltable"], default=os.environ.get("MEDIA_STORE", "filesystem"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = make_store(args.store, args.media_root)
    server = build_server(store, host=args.host, port=args.port)
    server.run(transport=args.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
