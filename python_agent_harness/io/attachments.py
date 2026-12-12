"""File attachment utilities: @file parsing, validation, and part creation.

The TUI detects ``@path`` references in user input, validates the file
(e.g. image type, size), and converts it into the appropriate content
part (``ImagePart`` for images, ``TextPart`` for text files).
"""

from __future__ import annotations

import base64
import os
import re
from dataclasses import dataclass
from pathlib import Path

from ..core.models import ImagePart, TextPart
from .paths import msys_to_native

# Maximum image file size: 20 MB (generous; most APIs accept up to ~20 MB).
MAX_IMAGE_SIZE = 20 * 1024 * 1024

# Maximum text file size: 512 KB (larger files would blow up the context
# window; the model can use the Read tool for targeted access instead).
MAX_TEXT_SIZE = 512 * 1024

# Supported image MIME types by extension.
IMAGE_EXTENSIONS: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

# Magic-byte signatures for the supported image types, used to reject
# files whose extension lies about their content (a renamed .txt or a
# truncated download).  Each type lists alternative signatures; a
# signature is a tuple of (offset, bytes) checks that must ALL match
# (WebP is RIFF at 0 *and* WEBP at 8 — RIFF alone is also WAV/AVI).
# JPEG starts with an SOI marker (FF D8) followed by another marker (FF).
_IMAGE_SIGNATURES: dict[str, tuple[tuple[tuple[int, bytes], ...], ...]] = {
    "image/png": (((0, b"\x89PNG\r\n\x1a\n"),),),
    "image/jpeg": (((0, b"\xff\xd8\xff"),),),
    "image/gif": (((0, b"GIF87a"),), ((0, b"GIF89a"),)),
    "image/webp": (((0, b"RIFF"), (8, b"WEBP")),),
}
# Bytes needed to tell every signature above apart.
SNIFF_BYTES = 16

# Text-like file extensions (read as UTF-8 text).
TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".java",
        ".c",
        ".cpp",
        ".cc",
        ".h",
        ".hpp",
        ".rs",
        ".go",
        ".rb",
        ".php",
        ".swift",
        ".kt",
        ".scala",
        ".sh",
        ".bash",
        ".zsh",
        ".fish",
        ".ps1",
        ".md",
        ".rst",
        ".txt",
        ".log",
        ".csv",
        ".tsv",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".conf",
        ".xml",
        ".html",
        ".css",
        ".scss",
        ".less",
        ".sql",
        ".graphql",
        ".proto",
        ".env",
        ".gitignore",
        ".dockerignore",
        ".makefile",
        ".cmake",
    }
)

# Files without an extension that should be treated as text.
TEXT_BASENAMES: frozenset[str] = frozenset(
    {
        "Makefile",
        "Dockerfile",
        "Rakefile",
        "Gemfile",
        "LICENSE",
        "README",
        "CHANGELOG",
        ".gitignore",
        ".dockerignore",
        ".env",
    }
)


# Placeholder written into saved sessions for image attachments.  The
# image bytes themselves are not persisted; the source (file path or
# web URL) is recorded so a restored session can re-attach the image
# (re-reading the file when it still exists, or reusing the URL).
IMAGE_PLACEHOLDER_RE = re.compile(
    r"^\[(\d+) image attachment\(s\)(?: from ([^\n]+))?"
    r" — (not available in restored session|re-attached on restore)\]"
    r"(?=\n|$)"
)


def _format_paths(paths: list[str]) -> str:
    """Join paths with ', ', escaping backslashes and commas so the
    list can be split back exactly (paths may contain commas)."""
    return ", ".join(p.replace("\\", "\\\\").replace(",", "\\,") for p in paths)


def _split_paths(raw: str) -> list[str]:
    """Reverse of ``_format_paths``: split on unescaped commas."""
    out: list[str] = []
    cur = ""
    i = 0
    while i < len(raw):
        c = raw[i]
        if c == "\\" and i + 1 < len(raw) and raw[i + 1] in ",\\":
            cur += raw[i + 1]
            i += 2
        elif c == ",":
            out.append(cur.strip())
            cur = ""
            i += 1
        else:
            cur += c
            i += 1
    out.append(cur.strip())
    return [p for p in out if p]


def image_placeholder(count: int, sources: list[str] | None = None) -> str:
    """Build the image-attachment placeholder line for session saves.

    SOURCES are the image origins: file paths and/or web URLs.
    """
    loc = f" from {_format_paths(sources)}" if sources else ""
    return f"[{count} image attachment(s){loc} — not available in restored session]"


@dataclass
class AttachmentError:
    """A validation error for a file attachment."""

    path: str
    message: str


def load_image(
    path: str,
    display_path: str | None = None,
    media_type: str | None = None,
    *,
    keep_bytes: bool = True,
) -> ImagePart | AttachmentError:
    """Load PATH as an ``ImagePart``, or return why it is not an image.

    Shared by ``@file`` attachment and the Read tool, so both apply the
    same size and magic-byte checks.  DISPLAY_PATH (default: PATH) is
    what the message names, so a caller that resolved a relative path
    still reports the path the user typed.  MEDIA_TYPE (default: from
    the extension) lets a caller pass a sniffed type for an
    extensionless image.  KEEP_BYTES false holds the image only as a
    data URL (one copy instead of raw bytes plus their base64), for
    callers that never need the raw bytes again.
    """
    shown = display_path or path
    ext = Path(path).suffix.lower()
    if media_type is None:
        media_type = IMAGE_EXTENSIONS.get(ext)
    if media_type is None:
        return AttachmentError(shown, f"not a supported image type: {shown}")
    try:
        size = os.path.getsize(path)
    except OSError as e:
        return AttachmentError(shown, f"cannot read {shown}: {e}")
    if size > MAX_IMAGE_SIZE:
        return AttachmentError(
            shown,
            f"image too large ({size // 1024 // 1024} MB); "
            f"max is {MAX_IMAGE_SIZE // 1024 // 1024} MB",
        )
    if size == 0:
        return AttachmentError(shown, f"image file is empty: {shown}")
    try:
        with open(path, "rb") as f:
            # bounded: the file may have grown since the size check
            data = f.read(MAX_IMAGE_SIZE + 1)
    except OSError as e:
        return AttachmentError(shown, f"cannot read {shown}: {e}")
    if len(data) > MAX_IMAGE_SIZE:
        return AttachmentError(
            shown, f"image too large; max is {MAX_IMAGE_SIZE // 1024 // 1024} MB"
        )
    if not _has_image_signature(data, media_type):
        # the bytes decide: a JPEG saved as .png is still a usable image
        sniffed = sniff_image_type(data[:SNIFF_BYTES])
        if sniffed is None:
            detail = f" (content does not match the {ext} extension)" if ext else ""
            return AttachmentError(shown, f"file does not look like a {media_type} image{detail}")
        media_type = sniffed
    if not keep_bytes:
        url = f"data:{media_type};base64,{base64.b64encode(data).decode('ascii')}"
        return ImagePart(url=url, media_type=media_type, path=path)
    return ImagePart(data=data, media_type=media_type, path=path)


@dataclass
class ParsedAttachment:
    """A successfully parsed file attachment."""

    path: str
    part: TextPart | ImagePart


def parse_at_references(
    text: str, project_dir: str
) -> tuple[str, list[ParsedAttachment], list[AttachmentError]]:
    """Find ``@path`` references in TEXT and resolve them to content parts.

    Returns ``(cleaned_text, attachments, errors)``:

    - ``cleaned_text``: the input text with ``@path`` tokens replaced —
      image references become ``[image]`` (the image bytes are already
      in an ``ImagePart``; leaving the path invites the model to try
      reading the file with tools), text references become just the
      path (the content is inlined, the path provides context).
    - ``attachments``: successfully parsed ``ParsedAttachment`` objects
      (one per valid ``@path``), in order of appearance.
    - ``errors``: validation errors for files that could not be attached.

    Path resolution: relative paths are resolved against ``project_dir``;
    ``~`` is expanded; absolute paths are used as-is.

    Only ``@`` followed by a non-whitespace path-like token is treated as
    a reference.  ``@`` at the start of the input or after a space is
    a reference; ``@`` inside an email address or word (e.g. ``user@host``)
    is NOT treated as a reference.
    """
    # Match @path where @ is at start of text, preceded by whitespace,
    # or preceded by an opening bracket ("(@file.png)").  The path token
    # is non-whitespace, non-empty, and must contain at least one
    # path-like character (/, ., ~, or alphanumeric).
    #
    # Trailing punctuation is NOT part of the path: a sentence-final
    # "@file.png." or a comma-separated "@a.png, @b.png" must resolve
    # the bare path.  A closing paren/bracket/quote directly after the
    # path is likewise stripped (e.g. "(@file.png)").  The stripped
    # characters stay in the text — only the @ and the path token are
    # replaced.
    pattern = re.compile(r"(?:^|[\s(\[{])@([^\s@]+)")
    attachments: list[ParsedAttachment] = []
    errors: list[AttachmentError] = []
    replacements: list[tuple[str, str]] = []

    for match in pattern.finditer(text):
        raw_path = match.group(1)
        stripped = raw_path.rstrip(".,;:!?)]}>\"'")
        if not stripped:
            continue
        resolved = _resolve_path(stripped, project_dir)
        result = _validate_and_create(resolved, stripped)
        if isinstance(result, AttachmentError):
            errors.append(result)
            # Keep the original @path in the text on error so the user
            # can see what failed
            continue
        attachments.append(result)
        full_match = match.group(0)
        if isinstance(result.part, ImagePart):
            replacements.append((full_match, full_match.replace("@" + stripped, "[image]", 1)))
        else:
            replacements.append((full_match, full_match.replace("@" + stripped, stripped, 1)))

    cleaned = text
    for old, new in replacements:
        cleaned = cleaned.replace(old, new, 1)

    return cleaned, attachments, errors


def sniff_image_type(data: bytes) -> str | None:
    """The MIME type DATA's magic bytes identify, or None.

    Lets a caller recognise an image whose name carries no extension
    (a screenshot written as ``shot``), which would otherwise be read
    as text and dump binary into the context.
    """
    for media_type in _IMAGE_SIGNATURES:
        if _has_image_signature(data, media_type):
            return media_type
    return None


def _has_image_signature(data: bytes, media_type: str) -> bool:
    """True when DATA's magic bytes match MEDIA_TYPE's signature.

    Any one of the type's alternative signatures matching is enough
    (GIF87a or GIF89a); within a signature every check must match.
    """
    signatures = _IMAGE_SIGNATURES.get(media_type)
    if not signatures:
        return True  # unknown type: no signature to check, accept
    return any(
        all(data[offset : offset + len(sig)] == sig for offset, sig in checks)
        for checks in signatures
    )


def _resolve_path(raw_path: str, project_dir: str) -> str:
    """Resolve a raw @path token to an absolute filesystem path."""
    expanded = msys_to_native(os.path.expanduser(raw_path))
    if os.path.isabs(expanded):
        return expanded
    return os.path.join(project_dir, expanded)


def _validate_and_create(resolved: str, display_path: str) -> ParsedAttachment | AttachmentError:
    """Validate a file and create the appropriate content part.

    Returns ``ParsedAttachment`` on success, ``AttachmentError`` on failure.
    """
    if not os.path.isfile(resolved):
        return AttachmentError(display_path, f"file not found: {display_path}")

    ext = Path(resolved).suffix.lower()
    basename = os.path.basename(resolved)

    if ext in IMAGE_EXTENSIONS:
        part = load_image(resolved, display_path)
        if isinstance(part, AttachmentError):
            return part
        return ParsedAttachment(resolved, part)

    # An extensionless image would otherwise be attached as text and
    # put binary garbage in the prompt.
    if not ext:
        try:
            with open(resolved, "rb") as f:
                sniffed = sniff_image_type(f.read(SNIFF_BYTES))
        except OSError as e:
            return AttachmentError(display_path, f"cannot read file: {e}")
        if sniffed:
            part = load_image(resolved, display_path, sniffed)
            if isinstance(part, AttachmentError):
                return part
            return ParsedAttachment(resolved, part)

    if ext in TEXT_EXTENSIONS or basename in TEXT_BASENAMES or not ext:
        size = os.path.getsize(resolved)
        if size > MAX_TEXT_SIZE:
            return AttachmentError(
                display_path,
                f"file too large ({size // 1024} KB); max is {MAX_TEXT_SIZE // 1024} KB "
                f"for text attachments — use the Read tool instead",
            )
        try:
            with open(resolved, encoding="utf-8", errors="replace") as f:
                content = f.read()
        except OSError as e:
            return AttachmentError(display_path, f"cannot read file: {e}")
        return ParsedAttachment(resolved, TextPart(text=content))

    size = os.path.getsize(resolved)
    if size > MAX_TEXT_SIZE:
        return AttachmentError(
            display_path,
            f"file too large ({size // 1024} KB); max is {MAX_TEXT_SIZE // 1024} KB "
            f"for text attachments — use the Read tool instead",
        )
    try:
        with open(resolved, encoding="utf-8", errors="replace") as f:
            content = f.read()
    except OSError as e:
        return AttachmentError(display_path, f"cannot read file: {e}")
    return ParsedAttachment(resolved, TextPart(text=content))


def reattach_images(text: str) -> tuple[str, list[ImagePart]]:
    """Re-attach images from a saved-session placeholder line.

    TEXT must be a message body whose first line is an image-attachment
    placeholder (see ``image_placeholder``).  Returns ``(new_text,
    parts)``: for each recorded source, the image is re-attached when
    it is a web URL (always re-attachable) or a file path whose file
    still exists and passes validation.  The placeholder line is
    rewritten as a ``re-attached on restore`` variant and the rebuilt
    ``ImagePart`` objects are returned.  When no image can be
    re-attached, the text is returned unchanged.
    """
    m = IMAGE_PLACEHOLDER_RE.match(text)
    if not m:
        return text, []
    sources = _split_paths(m.group(2) or "")
    parts: list[ImagePart] = []
    for source in sources:
        if source.startswith(("http://", "https://")):
            parts.append(ImagePart.from_url(source))
            continue
        result = _validate_and_create(source, source)
        if isinstance(result, ParsedAttachment) and isinstance(result.part, ImagePart):
            parts.append(result.part)
    if not parts:
        return text, []
    locs = [loc for loc in (p.path or p.url for p in parts) if loc]
    new_line = (
        f"[{len(parts)} image attachment(s) from {_format_paths(locs)} — re-attached on restore]"
    )
    return new_line + text[m.end() :], parts
