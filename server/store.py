"""Media stores: where the MCP tools find text, image, audio and video files.

Two implementations share the :class:`MediaStore` interface:

* :class:`FilesystemStore` (default) - a directory tree such as ``media/``.
  Paths handed to tools are resolved *inside* the root, so a client cannot
  read arbitrary files on the host.
* :class:`PixeltableStore` - the same interface backed by a
  `Pixeltable <https://github.com/pixeltable/pixeltable>`_ table. Pixeltable
  is multimodal data infrastructure: tables with native image / audio / video
  / document column types, computed columns (captions, embeddings, frame
  extraction) that are materialised incrementally, and built-in similarity
  indexes. The import is guarded; this class is a reference implementation and
  raises a clear error if ``pixeltable`` is not installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tiff"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".gif"}
TEXT_EXTENSIONS = {".txt", ".md", ".rst", ".csv", ".json"}


def modality_of(path: str | Path) -> str:
    """Classify a file by extension: ``image`` / ``audio`` / ``video`` / ``text`` / ``other``."""
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_EXTENSIONS and suffix != ".gif":
        return "image"
    if suffix in AUDIO_EXTENSIONS:
        return "audio"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    if suffix in TEXT_EXTENSIONS:
        return "text"
    return "other"


@dataclass(frozen=True)
class MediaItem:
    """One file known to the store."""

    path: str  # path relative to the store root (what clients pass to tools)
    modality: str
    size_bytes: int


@dataclass(frozen=True)
class TextDocument:
    """A text document available to ``search_text``."""

    path: str
    text: str


class MediaStore(Protocol):
    """Interface used by :mod:`server.tools`."""

    def list_media(self) -> list[MediaItem]:
        """Every file in the store."""

    def resolve(self, path: str) -> Path:
        """Turn a client-supplied path into a readable local path (or raise)."""

    def text_documents(self) -> list[TextDocument]:
        """All text documents (for the TF-IDF index)."""


class StoreError(ValueError):
    """Raised for missing files or paths outside the store."""


class FilesystemStore:
    """Media store over a directory tree.

    Args:
        root: Directory containing the media files.
        allow_outside_root: If ``True``, absolute paths outside ``root`` are
            allowed (handy for ad-hoc use; off by default for safety).
    """

    def __init__(self, root: str | Path, allow_outside_root: bool = False) -> None:
        self.root = Path(root).resolve()
        self.allow_outside_root = allow_outside_root

    def _iter_files(self) -> Iterable[Path]:
        if not self.root.exists():
            return []
        return sorted(p for p in self.root.rglob("*") if p.is_file() and not p.name.startswith("."))

    def list_media(self) -> list[MediaItem]:
        return [
            MediaItem(path=p.relative_to(self.root).as_posix(), modality=modality_of(p), size_bytes=p.stat().st_size)
            for p in self._iter_files()
        ]

    def resolve(self, path: str) -> Path:
        candidate = Path(path)
        resolved = (candidate if candidate.is_absolute() else self.root / candidate).resolve()
        inside = resolved == self.root or self.root in resolved.parents
        if not inside and not self.allow_outside_root:
            raise StoreError(f"{path!r} is outside the media root {self.root}")
        if not resolved.is_file():
            raise StoreError(f"{path!r} does not exist (known files: {[m.path for m in self.list_media()][:10]})")
        return resolved

    def text_documents(self) -> list[TextDocument]:
        docs = []
        for p in self._iter_files():
            if modality_of(p) == "text":
                docs.append(TextDocument(path=p.relative_to(self.root).as_posix(), text=p.read_text(encoding="utf-8", errors="replace")))
        return docs


class PixeltableStore:
    """Reference :class:`MediaStore` over a Pixeltable table (import guarded).

    Expected table layout (create it once with :meth:`create_table`)::

        media(
            path: pxt.String,   # relative key handed to MCP clients
            kind: pxt.String,   # image | audio | video | text
            file: pxt.String,   # local file path (or use pxt.Image / pxt.Audio / pxt.Video columns)
            text: pxt.String,   # document text for text rows
        )

    With Pixeltable you would normally go further: store images in a
    ``pxt.Image`` column, add computed columns for captions or CLIP embeddings,
    use ``FrameIterator`` views to extract video frames, and put an embedding
    index on the text column so ``search_text`` becomes a vector search.
    """

    def __init__(self, table_name: str = "mcp_media") -> None:
        try:
            import pixeltable as pxt  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("PixeltableStore requires `pip install pixeltable`.") from exc
        self._pxt = pxt
        self.table_name = table_name
        self._table = pxt.get_table(table_name)

    @classmethod
    def create_table(cls, table_name: str = "mcp_media") -> "PixeltableStore":  # pragma: no cover - optional
        """Create the table if it does not exist, then return a store over it."""
        import pixeltable as pxt  # type: ignore

        if table_name not in pxt.list_tables():
            pxt.create_table(table_name, {"path": pxt.String, "kind": pxt.String, "file": pxt.String, "text": pxt.String})
        return cls(table_name)

    def list_media(self) -> list[MediaItem]:  # pragma: no cover - optional
        rows = self._table.select(self._table.path, self._table.kind, self._table.file).collect()
        items = []
        for row in rows:
            file = Path(row["file"]) if row["file"] else None
            size = file.stat().st_size if file and file.exists() else 0
            items.append(MediaItem(path=row["path"], modality=row["kind"], size_bytes=size))
        return items

    def resolve(self, path: str) -> Path:  # pragma: no cover - optional
        rows = self._table.where(self._table.path == path).select(self._table.file).collect()
        if len(rows) == 0:
            raise StoreError(f"{path!r} is not in Pixeltable table {self.table_name!r}")
        return Path(rows[0]["file"])

    def text_documents(self) -> list[TextDocument]:  # pragma: no cover - optional
        rows = self._table.where(self._table.kind == "text").select(self._table.path, self._table.text).collect()
        return [TextDocument(path=r["path"], text=r["text"] or "") for r in rows]


def make_store(kind: str, root: str | Path = "media") -> MediaStore:
    """Factory used by the CLI: ``filesystem`` (default) or ``pixeltable``."""
    if kind == "filesystem":
        return FilesystemStore(root)
    if kind == "pixeltable":
        return PixeltableStore()
    raise ValueError(f"unknown store kind {kind!r}; choose filesystem or pixeltable")
