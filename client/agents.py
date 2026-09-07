"""CrewAI agents: a Router, four modality Specialists and a Responder.

The specialists get their tools straight from the MCP server through CrewAI's
native MCP support (``Agent(mcps=[MCPServerStdio(...)])``, CrewAI >= 1.x).
CrewAI spawns the stdio server, lists its tools, converts them to CrewAI
tools and filters them per agent, so the image specialist only sees
``image_info`` / ``image_caption`` / ``list_media`` and so on.

Building the agents needs an LLM (``OPENAI_API_KEY`` and optionally ``MODEL``
in the environment); the offline demo in :mod:`client.demo` does not import
this module.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Sequence

from crewai import Agent
from crewai.mcp import MCPServerStdio, create_static_tool_filter

REPO_ROOT = Path(__file__).resolve().parent.parent

SPECIALIST_TOOLS: dict[str, tuple[str, ...]] = {
    "image": ("image_info", "image_caption", "list_media"),
    "audio": ("audio_info", "list_media"),
    "video": ("video_frames", "list_media"),
    "text": ("search_text", "list_media"),
}


def default_llm() -> str:
    """Model name for every agent; override with ``MODEL`` (any LiteLLM-style id)."""
    return os.environ.get("MODEL", "gpt-4o-mini")


def stdio_server(allowed_tools: Sequence[str] | None = None, media_root: str | Path | None = None) -> MCPServerStdio:
    """MCP server config that launches the bundled server over stdio."""
    args = ["-m", "server.mcp_server", "--transport", "stdio"]
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    if media_root is not None:
        args += ["--media-root", str(media_root)]
    return MCPServerStdio(
        command=sys.executable,
        args=args,
        env=env,
        tool_filter=create_static_tool_filter(allowed_tool_names=list(allowed_tools)) if allowed_tools else None,
        cache_tools_list=True,
    )


def build_router_agent(llm: str | None = None) -> Agent:
    return Agent(
        role="Modality Router",
        goal="Decide whether a user request is about text documents, an image, an audio clip or a video.",
        backstory=(
            "You triage requests for a multimodal assistant. You answer with exactly one word - "
            "text, image, audio or video - based on the request wording and any file names it mentions."
        ),
        llm=llm or default_llm(),
        verbose=False,
        allow_delegation=False,
    )


def build_specialist(modality: str, llm: str | None = None, media_root: str | Path | None = None) -> Agent:
    """A specialist agent equipped only with the MCP tools of its modality."""
    if modality not in SPECIALIST_TOOLS:
        raise ValueError(f"unknown modality {modality!r}")
    descriptions = {
        "image": "You inspect images with the image_info and image_caption tools and report what they contain.",
        "audio": "You analyse audio clips with the audio_info tool: duration, sample rate, loudness, dominant frequency.",
        "video": "You sample frames from videos with the video_frames tool and describe what changes across them.",
        "text": "You search the document store with search_text and quote the most relevant passages.",
    }
    return Agent(
        role=f"{modality.capitalize()} Specialist",
        goal=f"Gather every fact about the {modality} the user asked about, using the MCP tools, and report them faithfully.",
        backstory=descriptions[modality] + " Always call list_media first if you are unsure which file the user means. Never invent facts the tools did not return.",
        llm=llm or default_llm(),
        mcps=[stdio_server(SPECIALIST_TOOLS[modality], media_root)],
        verbose=False,
        allow_delegation=False,
    )


def build_responder(llm: str | None = None) -> Agent:
    return Agent(
        role="Response Writer",
        goal="Write a concise, accurate final answer to the user from the specialist's findings.",
        backstory=(
            "You turn raw tool findings into a clear answer for the user. You only use facts present in the "
            "findings, you mention the file that was analysed, and you keep the answer under 150 words."
        ),
        llm=llm or default_llm(),
        verbose=False,
        allow_delegation=False,
    )


def build_agents(llm: str | None = None, media_root: str | Path | None = None) -> dict[str, Agent]:
    """All agents keyed by name: ``router``, ``image``, ``audio``, ``video``, ``text``, ``responder``."""
    agents = {"router": build_router_agent(llm), "responder": build_responder(llm)}
    for modality in SPECIALIST_TOOLS:
        agents[modality] = build_specialist(modality, llm, media_root)
    return agents
