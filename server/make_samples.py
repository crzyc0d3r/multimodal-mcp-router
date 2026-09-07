"""Generate the tiny sample media files under ``media/``.

Everything is synthetic and small (a few KB), so the repository ships with
working fixtures and no external downloads:

* ``images/sunset_gradient.png`` + ``sunset_gradient.txt`` (sidecar caption)
* ``images/blue_square.png`` (no sidecar -> metadata caption)
* ``audio/tone_440hz.wav`` (1 s, 16 kHz mono sine wave)
* ``video/colour_sweep.mp4`` (12 frames; only if a video writer is available)
* ``docs/*.txt`` (three short documents for ``search_text``)

Run ``python -m server.make_samples [--root media] [--force]``.
"""

from __future__ import annotations

import argparse
import wave
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw

DOCS = {
    "mcp_overview.txt": (
        "The Model Context Protocol (MCP) is an open protocol that lets applications expose tools, "
        "resources and prompts to language-model clients over stdio or HTTP. A server declares tools "
        "with JSON schemas; a client lists them and calls them by name. Claude Desktop, IDE assistants "
        "and agent frameworks such as CrewAI can act as MCP clients."
    ),
    "pixeltable_notes.txt": (
        "Pixeltable is multimodal data infrastructure for AI applications. Tables have native image, "
        "video, audio and document column types. Computed columns run models such as captioning, "
        "object detection or embeddings incrementally as rows arrive, and views can iterate over "
        "video frames or document chunks. Embedding indexes make similarity search a table operation."
    ),
    "audio_basics.txt": (
        "Digital audio is a sequence of samples taken at a fixed sample rate, such as 16 kHz or 44.1 kHz. "
        "A WAV file stores raw PCM samples with a header describing channels, sample width and rate. "
        "The duration equals the number of frames divided by the sample rate. Loudness can be summarised "
        "with the RMS of the samples, and the dominant frequency with a Fourier transform."
    ),
}


def make_gradient_png(path: Path) -> None:
    """A 160x100 sunset-like gradient with a dark horizon band."""
    width, height = 160, 100
    rows = []
    for y in range(height):
        t = y / (height - 1)
        r = int(250 * (1 - t) + 40 * t)
        g = int(140 * (1 - t) + 30 * t)
        b = int(60 * (1 - t) + 90 * t)
        rows.append([(r, g, b)] * width)
    image = Image.new("RGB", (width, height))
    image.putdata([px for row in rows for px in row])
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 70, width, height], fill=(25, 20, 35))
    draw.ellipse([60, 35, 100, 75], fill=(255, 230, 120))
    image.save(path)


def make_square_png(path: Path) -> None:
    """A 64x64 blue square with a white border (no sidecar caption)."""
    image = Image.new("RGB", (64, 64), (30, 90, 200))
    ImageDraw.Draw(image).rectangle([0, 0, 63, 63], outline=(255, 255, 255), width=4)
    image.save(path)


def make_tone_wav(path: Path, frequency: float = 440.0, seconds: float = 1.0, rate: int = 16000) -> None:
    """A mono 16-bit sine tone with a short fade in/out."""
    t = np.arange(int(seconds * rate)) / rate
    signal = 0.5 * np.sin(2 * np.pi * frequency * t)
    fade = min(len(t) // 20, 800)
    envelope = np.ones_like(signal)
    envelope[:fade] = np.linspace(0, 1, fade)
    envelope[-fade:] = np.linspace(1, 0, fade)
    samples = (signal * envelope * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())


def make_sweep_video(path: Path, frames: int = 12, size: tuple[int, int] = (48, 32), fps: int = 6) -> bool:
    """A short colour sweep clip. Returns ``False`` if no writer backend is available."""
    width, height = size
    images = []
    for i in range(frames):
        hue_shift = int(255 * i / max(frames - 1, 1))
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[..., 0] = hue_shift
        frame[..., 1] = 255 - hue_shift
        frame[..., 2] = 128
        images.append(frame)
    try:
        import imageio.v2 as imageio  # type: ignore

        writer = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=5, macro_block_size=1)
        for frame in images:
            writer.append_data(frame)
        writer.close()
        return True
    except Exception as exc:  # noqa: BLE001 - imageio-ffmpeg missing or codec unavailable
        print(f"skipping video sample ({type(exc).__name__}: {exc}); install imageio-ffmpeg to generate it")
        return False


def make_samples(root: Path, force: bool = False) -> list[Path]:
    """Create every sample file that does not exist yet; return the paths written."""
    written: list[Path] = []
    for sub in ("images", "audio", "video", "docs"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    targets: list[tuple[Path, Callable[[Path], None]]] = [
        (root / "images" / "sunset_gradient.png", make_gradient_png),
        (root / "images" / "blue_square.png", make_square_png),
        (root / "audio" / "tone_440hz.wav", make_tone_wav),
    ]
    for path, maker in targets:
        if force or not path.exists():
            maker(path)
            written.append(path)
    caption = root / "images" / "sunset_gradient.txt"
    if force or not caption.exists():
        caption.write_text("A synthetic sunset: an orange-to-purple gradient sky over a dark horizon with a pale yellow sun.\n", encoding="utf-8")
        written.append(caption)
    for name, text in DOCS.items():
        doc = root / "docs" / name
        if force or not doc.exists():
            doc.write_text(text + "\n", encoding="utf-8")
            written.append(doc)
    video = root / "video" / "colour_sweep.mp4"
    if (force or not video.exists()) and make_sweep_video(video):
        written.append(video)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate sample media files.")
    parser.add_argument("--root", default="media")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files.")
    args = parser.parse_args(argv)
    written = make_samples(Path(args.root), args.force)
    for path in written:
        print(f"wrote {path} ({path.stat().st_size} bytes)")
    if not written:
        print("all sample files already exist (use --force to regenerate)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
