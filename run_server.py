#!/usr/bin/env python
"""Start the multimodal MCP server.

    python run_server.py                                  # stdio (Claude Desktop, CrewAI, mcp clients)
    python run_server.py --transport streamable-http --port 8000   # http://127.0.0.1:8000/mcp
    python run_server.py --media-root /path/to/media --store filesystem|pixeltable
"""

from server.mcp_server import main

if __name__ == "__main__":
    raise SystemExit(main())
