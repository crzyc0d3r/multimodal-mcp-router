"""The multi-agent pipeline: Router -> Specialist (MCP tools) -> Responder.

Implemented as a CrewAI ``Flow`` whose ``@router`` step emits the modality
label; one ``@listen`` handler per modality runs a two-task crew (specialist
task, then responder task). The router step first asks the Router agent and
falls back to the deterministic :func:`client.router.route` heuristics when
the LLM answer is not one of the four labels (or when ``--modality`` forces
one).

Requires an LLM (``OPENAI_API_KEY``); see :mod:`client.demo` for the offline
path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from crewai import Agent, Crew, Process, Task
from crewai.flow.flow import Flow, listen, or_, router, start
from pydantic import BaseModel

from .agents import build_agents
from .mcp_client import MCPToolClient
from .router import MODALITIES, route


class PipelineState(BaseModel):
    """Everything the flow carries between steps."""

    query: str = ""
    forced_modality: str | None = None
    media_root: str | None = None
    known_media: list[str] = []
    modality: str = ""
    routed_by: str = ""
    findings: str = ""
    answer: str = ""


def specialist_task(agent: Agent, modality: str, query: str, known_media: list[str]) -> Task:
    listing = ", ".join(known_media) or "(call list_media)"
    return Task(
        description=(
            f"User request: {query!r}\n"
            f"Available media files: {listing}\n"
            f"Use your {modality} tools to gather every relevant fact (call list_media if the file is unclear). "
            "Report the tool results as a factual bullet list, including the file path you analysed."
        ),
        expected_output="A bullet list of verified facts from the tools, with the file path(s) used.",
        agent=agent,
    )


def responder_task(agent: Agent, query: str, context: list[Task]) -> Task:
    return Task(
        description=(
            f"Write the final answer to the user request {query!r} using only the specialist's findings. "
            "Be concise, mention the file analysed, and say so if the findings do not fully answer the question."
        ),
        expected_output="A short, accurate answer in plain prose (under 150 words).",
        agent=agent,
        context=context,
    )


def build_crew(agents: dict[str, Agent], modality: str, query: str, known_media: list[str]) -> Crew:
    """Sequential crew: specialist gathers context, responder writes the answer."""
    gather = specialist_task(agents[modality], modality, query, known_media)
    answer = responder_task(agents["responder"], query, [gather])
    return Crew(agents=[agents[modality], agents["responder"]], tasks=[gather, answer], process=Process.sequential, verbose=False)


class MultimodalPipeline(Flow[PipelineState]):
    """Router -> Specialist -> Responder as a CrewAI Flow."""

    def __init__(self, agents: dict[str, Agent] | None = None, llm: str | None = None, media_root: str | Path | None = None) -> None:
        super().__init__()
        self.agents = agents or build_agents(llm, media_root)

    @start()
    def classify(self) -> str:
        with MCPToolClient(self.state.media_root) as client:
            self.state.known_media = [item["path"] for item in client.call("list_media")["items"]]
        if self.state.forced_modality in MODALITIES:
            self.state.modality, self.state.routed_by = self.state.forced_modality, "forced"
            return self.state.modality
        heuristic = route(self.state.query, self.state.known_media)
        task = Task(
            description=(
                f"Classify this request as exactly one of: text, image, audio, video.\n"
                f"Request: {self.state.query!r}\nKnown media files: {self.state.known_media}\n"
                f"A keyword heuristic suggests {heuristic.modality!r} (confidence {heuristic.confidence}). "
                "Answer with the single word only."
            ),
            expected_output="One word: text, image, audio or video.",
            agent=self.agents["router"],
        )
        raw = str(Crew(agents=[self.agents["router"]], tasks=[task], verbose=False).kickoff()).strip().lower()
        label = next((m for m in MODALITIES if m in raw.split() or raw == m), None)
        if label is None:
            label, self.state.routed_by = heuristic.modality, "heuristic-fallback"
        else:
            self.state.routed_by = "router-agent"
        self.state.modality = label
        return label

    @router(classify)
    def dispatch(self) -> str:
        return self.state.modality

    def _run_specialist(self) -> str:
        crew = build_crew(self.agents, self.state.modality, self.state.query, self.state.known_media)
        result = crew.kickoff()
        outputs = getattr(result, "tasks_output", None) or []
        self.state.findings = str(outputs[0]) if outputs else ""
        self.state.answer = str(result)
        return self.state.answer

    @listen("text")
    def text_specialist(self) -> str:
        return self._run_specialist()

    @listen("image")
    def image_specialist(self) -> str:
        return self._run_specialist()

    @listen("audio")
    def audio_specialist(self) -> str:
        return self._run_specialist()

    @listen("video")
    def video_specialist(self) -> str:
        return self._run_specialist()

    @listen(or_(text_specialist, image_specialist, audio_specialist, video_specialist))
    def done(self) -> str:
        return self.state.answer


def run_query(query: str, modality: str | None = None, llm: str | None = None, media_root: str | Path | None = None) -> dict[str, Any]:
    """Run the full pipeline and return ``{modality, routed_by, findings, answer}``."""
    pipeline = MultimodalPipeline(llm=llm, media_root=media_root)
    pipeline.kickoff(inputs={"query": query, "forced_modality": modality, "media_root": str(media_root) if media_root else None})
    state = pipeline.state
    return {"modality": state.modality, "routed_by": state.routed_by, "findings": state.findings, "answer": state.answer}
