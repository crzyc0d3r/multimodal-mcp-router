"""Deterministic router heuristics."""

from __future__ import annotations

import pytest

from client.router import default_path_for, extract_paths, route

KNOWN = ["audio/tone_440hz.wav", "docs/mcp_overview.txt", "images/sunset_gradient.png", "video/colour_sweep.mp4"]


@pytest.mark.parametrize(
    "query,expected",
    [
        ("Describe the picture and its dominant colours", "image"),
        ("What is in photo.jpg?", "image"),
        ("How loud is the recording and what is its frequency?", "audio"),
        ("Give me the duration of tone_440hz", "audio"),
        ("Pull three frames from the clip", "video"),
        ("Summarise the footage in colour_sweep.mp4", "video"),
        ("Search the docs for the MCP handshake", "text"),
        ("What does the article say about embeddings?", "text"),
        ("hello there", "text"),
    ],
)
def test_route_picks_expected_modality(query: str, expected: str) -> None:
    assert route(query, KNOWN).modality == expected


def test_file_extension_beats_keywords() -> None:
    decision = route("Caption this picture: notes/lecture.wav", KNOWN)
    assert decision.modality == "audio"
    assert decision.paths == ["notes/lecture.wav"]


def test_known_media_mention_adds_path() -> None:
    decision = route("what colours are in sunset_gradient?", KNOWN)
    assert decision.modality == "image"
    assert "images/sunset_gradient.png" in decision.paths


def test_confidence_and_reasons_are_populated() -> None:
    strong = route("caption the image photo.png", KNOWN)
    weak = route("hello", KNOWN)
    assert strong.confidence > weak.confidence
    assert strong.reasons and weak.reasons


def test_tie_prefers_text() -> None:
    decision = route("a note about a song", KNOWN)  # note (1, text) vs song (1.5, audio) -> audio wins; force a tie:
    assert decision.modality in {"audio", "text"}
    tie = route("document photo", KNOWN)  # document 2 vs photo 2
    assert tie.modality == "text"


def test_extract_paths_and_default_path() -> None:
    assert extract_paths("open clips/a.mp4 and img.PNG, then notes.txt") == ["clips/a.mp4", "img.PNG", "notes.txt"]
    assert extract_paths("no files here") == []
    assert default_path_for("video", KNOWN) == "video/colour_sweep.mp4"
    assert default_path_for("audio", []) is None
