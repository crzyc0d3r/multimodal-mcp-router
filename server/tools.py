"""Multimodal tool implementations (plain functions, independent of MCP).

Each function takes a :class:`~server.store.MediaStore` and returns a JSON
serialisable ``dict``. :mod:`server.mcp_server` registers thin wrappers as
MCP tools; the tests call these functions directly.

Optional dependencies degrade gracefully:

* ``mutagen`` - duration/bitrate for non-WAV audio (``audio_info``)
* ``imageio`` (+ ``imageio-ffmpeg``) or ``opencv-python`` - ``video_frames``
"""

from __future__ import annotations

import colorsys
import re
import wave
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ExifTags
from sklearn.feature_extraction.text import TfidfVectorizer

from .store import MediaStore, StoreError, modality_of

CaptionModel = Callable[[Path], str]

# --------------------------------------------------------------------------- #
# Text
# --------------------------------------------------------------------------- #


_GENERIC_TERMS = frozenset({"search", "find", "docs", "doc", "document", "documents", "what", "does", "with", "the", "this", "that", "about", "tell"})


def _snippet(text: str, query: str, width: int = 160) -> str:
    """A window of ``text`` around the most specific query term that occurs in it.

    Query terms are tried longest-first (longer words tend to be more specific)
    and generic words such as "search" or "docs" are skipped, so the snippet
    centres on content rather than on the phrasing of the request.
    """
    lowered = text.lower()
    terms = sorted({t for t in re.findall(r"\w+", query.lower()) if len(t) >= 4 and t not in _GENERIC_TERMS}, key=len, reverse=True)
    for term in terms:
        pos = lowered.find(term)
        if pos >= 0:
            start = max(0, pos - width // 4)
            if start > 0:  # snap to a word boundary
                start = lowered.rfind(" ", 0, start) + 1
            return " ".join(text[start : start + width].split())
    return " ".join(text[:width].split())


def search_text(store: MediaStore, query: str, top_k: int = 3) -> dict[str, Any]:
    """TF-IDF search over the store's text documents."""
    docs = store.text_documents()
    if not docs:
        return {"query": query, "results": [], "note": "the store has no text documents"}
    vectoriser = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    matrix = vectoriser.fit_transform([d.text for d in docs])
    scores = (matrix @ vectoriser.transform([query]).T).toarray().ravel()
    order = np.argsort(-scores)[: max(1, top_k)]
    results = [
        {"path": docs[i].path, "score": round(float(scores[i]), 4), "snippet": _snippet(docs[i].text, query)}
        for i in order
        if scores[i] > 0
    ]
    return {"query": query, "results": results, "documents_indexed": len(docs)}


# --------------------------------------------------------------------------- #
# Images
# --------------------------------------------------------------------------- #


def _colour_name(rgb: tuple[int, int, int]) -> str:
    """Rough human-readable colour name from hue/saturation/value."""
    r, g, b = (c / 255.0 for c in rgb)
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if v < 0.15:
        return "black"
    if s < 0.15:
        return "white" if v > 0.85 else "grey"
    hue = h * 360
    names = [(15, "red"), (45, "orange"), (70, "yellow"), (160, "green"), (200, "cyan"), (260, "blue"), (300, "purple"), (345, "pink")]
    for limit, name in names:
        if hue < limit:
            return name
    return "red"


def dominant_colours(image: Image.Image, k: int = 5) -> list[dict[str, Any]]:
    """Top-``k`` colours by pixel share after a coarse quantisation."""
    small = image.convert("RGB").resize((64, 64))
    quantised = small.quantize(colors=k, method=Image.Quantize.MEDIANCUT)
    palette = quantised.getpalette()
    counts = Counter(np.asarray(quantised).ravel().tolist())
    total = sum(counts.values())
    result = []
    for index, count in counts.most_common(k):
        rgb = tuple(palette[index * 3 : index * 3 + 3])
        result.append({"hex": "#%02x%02x%02x" % rgb, "name": _colour_name(rgb), "share": round(count / total, 3)})
    return result


def _exif(image: Image.Image) -> dict[str, str]:
    exif = image.getexif()
    return {str(ExifTags.TAGS.get(tag, tag)): str(value)[:100] for tag, value in exif.items()}


def image_info(store: MediaStore, path: str) -> dict[str, Any]:
    """Size, mode, format, EXIF and dominant colours of an image."""
    file = store.resolve(path)
    with Image.open(file) as image:
        return {
            "path": path,
            "format": image.format,
            "mode": image.mode,
            "width": image.width,
            "height": image.height,
            "exif": _exif(image),
            "dominant_colours": dominant_colours(image),
        }


def image_caption(store: MediaStore, path: str, caption_model: CaptionModel | None = None) -> dict[str, Any]:
    """Caption an image.

    Resolution order:

    1. ``caption_model(path)`` if one is injected - this is where a vision
       model (BLIP, a hosted multimodal API, a Pixeltable computed column)
       plugs in.
    2. A sidecar text file next to the image (``photo.png`` -> ``photo.txt``
       or ``photo.caption.txt``).
    3. A description built from the image metadata (size, orientation,
       dominant colours) so the tool never returns nothing.
    """
    file = store.resolve(path)
    if caption_model is not None:
        return {"path": path, "caption": caption_model(file), "source": "model"}
    for sidecar in (file.with_suffix(".txt"), file.with_suffix(".caption.txt")):
        if sidecar.is_file():
            return {"path": path, "caption": sidecar.read_text(encoding="utf-8").strip(), "source": f"sidecar:{sidecar.name}"}
    info = image_info(store, path)
    colours = ", ".join(c["name"] for c in info["dominant_colours"][:3])
    orientation = "landscape" if info["width"] > info["height"] else "portrait" if info["height"] > info["width"] else "square"
    caption = f"A {info['width']}x{info['height']} {orientation} {info['format'] or 'image'} in {info['mode']} mode, dominated by {colours}."
    return {"path": path, "caption": caption, "source": "metadata"}


# --------------------------------------------------------------------------- #
# Audio
# --------------------------------------------------------------------------- #


def _wav_info(file: Path) -> dict[str, Any]:
    with wave.open(str(file), "rb") as wav:
        channels, sample_width, frame_rate, n_frames = wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()
        raw = wav.readframes(n_frames)
    info: dict[str, Any] = {
        "container": "wav",
        "channels": channels,
        "sample_width_bytes": sample_width,
        "sample_rate_hz": frame_rate,
        "frames": n_frames,
        "duration_s": round(n_frames / frame_rate, 3) if frame_rate else None,
    }
    if sample_width == 2 and raw:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        info["rms"] = round(float(np.sqrt(np.mean(samples**2))), 4)
        info["peak"] = round(float(np.max(np.abs(samples))), 4)
        if channels == 1 and frame_rate:
            spectrum = np.abs(np.fft.rfft(samples[: min(len(samples), frame_rate)]))
            freqs = np.fft.rfftfreq(min(len(samples), frame_rate), d=1.0 / frame_rate)
            info["dominant_frequency_hz"] = round(float(freqs[int(np.argmax(spectrum[1:])) + 1]), 1)
    return info


def audio_info(store: MediaStore, path: str) -> dict[str, Any]:
    """Duration, sample rate and loudness for ``.wav``; other formats via ``mutagen`` if installed."""
    file = store.resolve(path)
    if file.suffix.lower() == ".wav":
        return {"path": path, **_wav_info(file)}
    try:
        import mutagen  # type: ignore
    except ImportError:
        return {"path": path, "error": "only .wav is supported without the optional `mutagen` package (pip install mutagen)"}
    meta = mutagen.File(str(file))  # pragma: no cover - optional dependency
    if meta is None or meta.info is None:
        return {"path": path, "error": "mutagen could not parse this file"}
    return {
        "path": path,
        "container": type(meta).__name__,
        "duration_s": round(float(getattr(meta.info, "length", 0.0)), 3),
        "sample_rate_hz": getattr(meta.info, "sample_rate", None),
        "channels": getattr(meta.info, "channels", None),
        "bitrate": getattr(meta.info, "bitrate", None),
    }


# --------------------------------------------------------------------------- #
# Video
# --------------------------------------------------------------------------- #


def _read_frames_imageio(file: Path, n: int) -> tuple[list[np.ndarray], dict[str, Any]]:
    import imageio.v2 as imageio  # type: ignore

    reader = imageio.get_reader(str(file))
    meta = reader.get_meta_data()
    frames = [np.asarray(f) for f in reader]
    reader.close()
    total = len(frames)
    picks = np.linspace(0, total - 1, num=min(n, total)).round().astype(int).tolist() if total else []
    return [frames[i] for i in picks], {"frame_count": total, "fps": meta.get("fps"), "backend": "imageio", "picked": picks}


def _read_frames_cv2(file: Path, n: int) -> tuple[list[np.ndarray], dict[str, Any]]:
    import cv2  # type: ignore

    capture = cv2.VideoCapture(str(file))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    picks = np.linspace(0, max(total - 1, 0), num=min(n, max(total, 1))).round().astype(int).tolist()
    frames = []
    for index in picks:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if ok:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()
    return frames, {"frame_count": total, "fps": fps, "backend": "opencv", "picked": picks}


def video_frames(store: MediaStore, path: str, n: int = 4, output_dir: str | Path = "data/frames") -> dict[str, Any]:
    """Sample ``n`` evenly spaced frames, save them as PNGs and describe each one.

    Requires ``imageio`` (with ``imageio-ffmpeg``) or ``opencv-python``; returns
    a structured error instead of raising when neither is installed.
    """
    file = store.resolve(path)
    n = max(1, int(n))
    frames: list[np.ndarray] = []
    meta: dict[str, Any] = {}
    errors = []
    for reader in (_read_frames_imageio, _read_frames_cv2):
        try:
            frames, meta = reader(file, n)
            break
        except ImportError as exc:
            errors.append(f"{reader.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001 - backend-specific decode failures
            errors.append(f"{reader.__name__}: {type(exc).__name__}: {exc}")
    if not frames:
        return {
            "path": path,
            "error": "no video backend could decode this file; install `imageio imageio-ffmpeg` or `opencv-python`",
            "details": errors,
        }
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for order, (index, frame) in enumerate(zip(meta.get("picked", range(len(frames))), frames)):
        image = Image.fromarray(frame[..., :3] if frame.ndim == 3 else frame)
        target = out_dir / f"{file.stem}_frame{index:04d}.png"
        image.save(target)
        saved.append({"frame_index": int(index), "file": target.as_posix(), "width": image.width, "height": image.height, "dominant_colours": dominant_colours(image, 3)})
    return {"path": path, "frame_count": meta.get("frame_count"), "fps": meta.get("fps"), "backend": meta.get("backend"), "frames": saved}


# --------------------------------------------------------------------------- #
# Listing
# --------------------------------------------------------------------------- #


def list_media(store: MediaStore) -> dict[str, Any]:
    """Every file in the store with its modality and size."""
    items = store.list_media()
    return {
        "count": len(items),
        "items": [{"path": i.path, "modality": i.modality, "size_bytes": i.size_bytes} for i in items],
        "by_modality": dict(Counter(i.modality for i in items)),
    }


def describe_error(exc: Exception) -> dict[str, str]:
    """Uniform error payload for tool wrappers."""
    kind = "not_found" if isinstance(exc, StoreError) else type(exc).__name__
    return {"error": kind, "message": str(exc)}


__all__ = [
    "audio_info",
    "describe_error",
    "dominant_colours",
    "image_caption",
    "image_info",
    "list_media",
    "modality_of",
    "search_text",
    "video_frames",
]
