"""Tool functions against the shipped sample media (no MCP transport involved)."""

from __future__ import annotations

from pathlib import Path

import pytest

from server import tools
from server.make_samples import make_samples
from server.store import FilesystemStore, StoreError, modality_of

MEDIA_ROOT = Path(__file__).resolve().parent.parent / "media"


@pytest.fixture(scope="module")
def store() -> FilesystemStore:
    make_samples(MEDIA_ROOT)  # no-op when the files already exist
    return FilesystemStore(MEDIA_ROOT)


def test_modality_of_extensions() -> None:
    assert modality_of("a/b.PNG") == "image"
    assert modality_of("x.wav") == "audio"
    assert modality_of("clip.mp4") == "video"
    assert modality_of("notes.md") == "text"
    assert modality_of("archive.zip") == "other"


def test_list_media_reports_every_sample(store: FilesystemStore) -> None:
    listing = tools.list_media(store)
    paths = {item["path"] for item in listing["items"]}
    assert {"images/sunset_gradient.png", "images/blue_square.png", "audio/tone_440hz.wav", "docs/mcp_overview.txt"} <= paths
    assert listing["by_modality"]["image"] == 2
    assert listing["by_modality"]["audio"] == 1
    assert all(item["size_bytes"] > 0 for item in listing["items"])


def test_search_text_ranks_the_relevant_document(store: FilesystemStore) -> None:
    result = tools.search_text(store, "sample rate and duration of a WAV file", top_k=2)
    assert result["results"][0]["path"] == "docs/audio_basics.txt"
    assert result["results"][0]["score"] > 0
    assert "sample" in result["results"][0]["snippet"].lower()
    assert tools.search_text(store, "zzzz qqqq")["results"] == []


def test_image_info_dimensions_and_colours(store: FilesystemStore) -> None:
    info = tools.image_info(store, "images/sunset_gradient.png")
    assert (info["width"], info["height"], info["mode"], info["format"]) == (160, 100, "RGB", "PNG")
    assert info["exif"] == {}
    colours = info["dominant_colours"]
    assert 1 <= len(colours) <= 5
    assert all(c["hex"].startswith("#") and 0 < c["share"] <= 1 for c in colours)
    assert abs(sum(c["share"] for c in colours) - 1.0) < 0.02
    assert colours[0]["name"] in {"orange", "red", "black", "yellow"}


def test_image_caption_prefers_sidecar_then_metadata(store: FilesystemStore) -> None:
    with_sidecar = tools.image_caption(store, "images/sunset_gradient.png")
    assert with_sidecar["source"].startswith("sidecar:")
    assert "sunset" in with_sidecar["caption"].lower()
    without = tools.image_caption(store, "images/blue_square.png")
    assert without["source"] == "metadata"
    assert "64x64" in without["caption"] and "blue" in without["caption"]
    injected = tools.image_caption(store, "images/blue_square.png", caption_model=lambda p: f"model saw {p.name}")
    assert injected == {"path": "images/blue_square.png", "caption": "model saw blue_square.png", "source": "model"}


def test_audio_info_reads_the_wav_header_and_signal(store: FilesystemStore) -> None:
    info = tools.audio_info(store, "audio/tone_440hz.wav")
    assert info["sample_rate_hz"] == 16000 and info["channels"] == 1
    assert info["duration_s"] == pytest.approx(1.0)
    assert info["dominant_frequency_hz"] == pytest.approx(440.0, abs=2.0)
    assert 0.3 < info["rms"] < 0.4 and info["peak"] <= 0.5


def test_video_frames_or_graceful_error(store: FilesystemStore, tmp_path) -> None:
    if not (MEDIA_ROOT / "video" / "colour_sweep.mp4").exists():
        pytest.skip("video sample could not be generated (no ffmpeg backend)")
    result = tools.video_frames(store, "video/colour_sweep.mp4", n=3, output_dir=tmp_path)
    if "error" in result:
        assert "install" in result["error"]  # no decoding backend available: documented degradation
        return
    assert result["frame_count"] == 12 and len(result["frames"]) == 3
    assert [f["frame_index"] for f in result["frames"]] == [0, 6, 11]
    assert all(Path(f["file"]).exists() for f in result["frames"])


def test_missing_and_escaping_paths_are_rejected(store: FilesystemStore) -> None:
    with pytest.raises(StoreError):
        tools.image_info(store, "images/does_not_exist.png")
    with pytest.raises(StoreError):
        store.resolve("../../etc/passwd")
    assert tools.describe_error(StoreError("x"))["error"] == "not_found"


def test_make_samples_is_idempotent(tmp_path) -> None:
    first = make_samples(tmp_path)
    assert {p.name for p in first} >= {"sunset_gradient.png", "blue_square.png", "tone_440hz.wav", "mcp_overview.txt"}
    assert make_samples(tmp_path) == []
