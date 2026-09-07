"""A small synchronous wrapper around the ``mcp`` stdio client.

:class:`MCPToolClient` spawns ``python -m server.mcp_server --transport stdio``
as a subprocess, performs the MCP handshake, and exposes ``list_tools()`` and
``call(name, **arguments)`` that return plain Python data.

The MCP client library is async and its transports use anyio cancel scopes
that must be entered and exited by the *same* task. The wrapper therefore
runs one long-lived worker coroutine on a background thread and feeds it
requests through a queue; callers block on a future. That keeps the demo,
the tests and the CrewAI fallback code free of asyncio details.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Awaitable, Callable

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

REPO_ROOT = Path(__file__).resolve().parent.parent
Request = tuple[Future, Callable[[ClientSession], Awaitable[Any]]]


def server_parameters(media_root: str | Path | None = None, python: str = sys.executable) -> StdioServerParameters:
    """Command line that starts the bundled server over stdio."""
    args = ["-m", "server.mcp_server", "--transport", "stdio"]
    if media_root is not None:
        args += ["--media-root", str(media_root)]
    return StdioServerParameters(command=python, args=args, cwd=str(REPO_ROOT))


def parse_tool_result(result: Any) -> Any:
    """Prefer structured content; fall back to parsing the text block as JSON."""
    structured = getattr(result, "structuredContent", None)
    if structured:
        if isinstance(structured, dict) and set(structured) == {"result"}:
            return structured["result"]
        return structured
    texts = [c.text for c in getattr(result, "content", []) if getattr(c, "type", "") == "text"]
    joined = "\n".join(texts)
    try:
        return json.loads(joined)
    except json.JSONDecodeError:
        return joined


class MCPToolClient:
    """Synchronous facade over an MCP stdio session.

    Example::

        with MCPToolClient(media_root="media") as client:
            print(client.list_tools())
            print(client.call("image_info", path="images/blue_square.png"))
    """

    def __init__(self, media_root: str | Path | None = None, timeout: float = 60.0) -> None:
        self.params = server_parameters(media_root)
        self.timeout = timeout
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[Request | None] | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._startup_error: BaseException | None = None

    # -- lifecycle -------------------------------------------------------- #

    def __enter__(self) -> "MCPToolClient":
        self._thread = threading.Thread(target=self._thread_main, name="mcp-stdio-client", daemon=True)
        self._thread.start()
        if not self._ready.wait(self.timeout):
            raise TimeoutError("MCP server did not finish the handshake in time")
        if self._startup_error is not None:
            raise RuntimeError(f"could not start the MCP server: {self._startup_error}") from self._startup_error
        return self

    def __exit__(self, *exc: object) -> None:
        if self._loop is not None and self._queue is not None:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, None)
        if self._thread is not None:
            self._thread.join(self.timeout)

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._worker())
        except BaseException as exc:  # noqa: BLE001 - reported to the caller thread
            self._startup_error = exc
            self._ready.set()

    async def _worker(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue()
        async with stdio_client(self.params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                self._ready.set()
                while True:
                    request = await self._queue.get()
                    if request is None:
                        return
                    future, fn = request
                    try:
                        future.set_result(await fn(session))
                    except Exception as exc:  # noqa: BLE001 - propagate to the caller
                        future.set_exception(exc)

    def _submit(self, fn: Callable[[ClientSession], Awaitable[Any]]) -> Any:
        if self._loop is None or self._queue is None:
            raise RuntimeError("MCPToolClient must be used as a context manager")
        future: Future = Future()
        self._loop.call_soon_threadsafe(self._queue.put_nowait, (future, fn))
        return future.result(self.timeout)

    # -- operations ------------------------------------------------------- #

    def list_tools(self) -> list[dict[str, Any]]:
        """Names, descriptions and input schemas of the server's tools."""

        async def _list(session: ClientSession) -> list[dict[str, Any]]:
            response = await session.list_tools()
            return [{"name": t.name, "description": t.description or "", "input_schema": t.inputSchema} for t in response.tools]

        return self._submit(_list)

    def call(self, name: str, **arguments: Any) -> Any:
        """Call one tool and return its parsed result."""

        async def _call(session: ClientSession) -> Any:
            result = await session.call_tool(name, arguments)
            if getattr(result, "isError", False):
                return {"error": "tool_error", "message": parse_tool_result(result)}
            return parse_tool_result(result)

        return self._submit(_call)
