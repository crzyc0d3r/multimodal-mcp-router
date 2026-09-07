"""Deterministic modality router (keywords + file extensions).

Used by the offline demo and as a fallback when the LLM-based router agent is
unavailable or returns something unexpected. It never calls a model.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

from server.store import modality_of

MODALITIES: tuple[str, ...] = ("text", "image", "audio", "video")

KEYWORDS: dict[str, dict[str, float]] = {
    "image": {
        "image": 2, "images": 2, "photo": 2, "photos": 2, "picture": 2, "pictures": 2, "png": 2, "jpg": 2, "jpeg": 2,
        "caption": 2, "screenshot": 2, "thumbnail": 1.5, "colour": 1, "colours": 1, "color": 1, "colors": 1,
        "pixel": 1, "pixels": 1, "resolution": 1, "exif": 2, "drawing": 1, "diagram": 1,
    },
    "audio": {
        "audio": 2, "sound": 2, "sounds": 2, "wav": 2, "mp3": 2, "flac": 2, "tone": 1.5, "recording": 1.5, "podcast": 2,
        "frequency": 1, "hz": 1.5, "loud": 1, "loudness": 1, "volume": 1, "song": 1.5, "music": 1.5, "voice": 1, "speech": 1,
        "listen": 1.5, "pitch": 1,
    },
    "video": {
        "video": 2, "videos": 2, "clip": 1.5, "clips": 1.5, "mp4": 2, "mov": 2, "footage": 2, "frame": 1, "frames": 1.5,
        "scene": 1, "scenes": 1, "movie": 1.5, "fps": 1.5, "watch": 1,
    },
    "text": {
        "document": 2, "documents": 2, "doc": 1.5, "docs": 1.5, "text": 1.5, "article": 2, "notes": 1.5, "note": 1,
        "search": 1, "find": 0.5, "explain": 1, "summarize": 1, "summarise": 1, "definition": 1, "define": 1,
        "what is": 1, "readme": 1.5, "paragraph": 1.5, "written": 1, "wrote": 1, "says": 1,
    },
}

_PATH_RE = re.compile(r"[\w./\\-]+\.(?:png|jpe?g|gif|bmp|webp|tiff?|wav|mp3|flac|ogg|m4a|mp4|mov|avi|mkv|webm|txt|md|csv|json)\b", re.IGNORECASE)


@dataclass(frozen=True)
class RouteDecision:
    """Outcome of routing one query."""

    modality: str
    confidence: float
    reasons: list[str] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)


def extract_paths(query: str) -> list[str]:
    """File-like tokens (with a media extension) mentioned in the query."""
    return [m.group(0).strip("\"'") for m in _PATH_RE.finditer(query)]


def route(query: str, known_media: Sequence[str] = ()) -> RouteDecision:
    """Pick a modality for ``query``.

    Priority: (1) modality of file paths mentioned in the query; (2) mentions of
    known media file names (without extension); (3) weighted keyword scores.
    Ties and empty evidence fall back to ``text``.
    """
    scores: Counter = Counter()
    reasons: list[str] = []
    paths = extract_paths(query)
    for path in paths:
        mod = modality_of(path)
        if mod in MODALITIES:
            scores[mod] += 5
            reasons.append(f"path {path!r} looks like {mod}")

    lowered = query.lower()
    for name in known_media:
        stem = name.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
        if len(stem) >= 4 and stem in lowered and name not in paths:
            mod = modality_of(name)
            if mod in MODALITIES:
                scores[mod] += 4
                reasons.append(f"mentions known {mod} file {name!r}")
                paths.append(name)

    for modality, weights in KEYWORDS.items():
        for keyword, weight in weights.items():
            hits = len(re.findall(rf"\b{re.escape(keyword)}\b", lowered))
            if hits:
                scores[modality] += weight * hits
                reasons.append(f"keyword {keyword!r} -> {modality} (+{weight * hits:g})")

    if not scores:
        return RouteDecision("text", 0.25, ["no evidence; defaulting to text"], paths)
    ranked = scores.most_common()
    best, best_score = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
    if runner_up == best_score:  # tie -> prefer text, the safest specialist
        best = "text" if scores["text"] == best_score else best
        reasons.append("tie broken in favour of text" if best == "text" else "tie broken by insertion order")
    total = sum(scores.values())
    confidence = round(min(1.0, 0.5 + 0.5 * (best_score - runner_up) / max(total, 1e-9)), 2)
    return RouteDecision(best, confidence, reasons, paths)


def default_path_for(modality: str, known_media: Sequence[str]) -> str | None:
    """First known file of the requested modality (used when the query names none)."""
    for name in known_media:
        if modality_of(name) == modality:
            return name
    return None
