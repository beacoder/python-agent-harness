"""Image loading utilities shared by the Read tool and the MCP adapter.

``load_image`` validates a local image file (type, size, magic bytes)
and turns it into an ``ImagePart`` the model can see;
``sniff_image_type`` recognises an image from its bytes (an
extensionless file, or MCP base64 data).
"""

from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from pathlib import Path

from ..core.models import ImagePart

# Maximum image file size: 20 MB (generous; most APIs accept up to ~20 MB).
MAX_IMAGE_SIZE = 20 * 1024 * 1024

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


@dataclass
class AttachmentError:
    """A validation error for an image that could not be loaded."""

    path: str
    message: str


def load_image(
    path: str,
    display_path: str | None = None,
    media_type: str | None = None,
) -> ImagePart | AttachmentError:
    """Load PATH as an ``ImagePart``, or return why it is not an image.

    Used by the Read tool.  DISPLAY_PATH (default: PATH) is what the
    message names, so a caller that resolved a relative path still
    reports the path the user typed.  MEDIA_TYPE (default: from the
    extension) lets a caller pass a sniffed type for an extensionless
    image.  The image is held only as a data URL: one copy instead of
    raw bytes plus their base64.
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
    url = f"data:{media_type};base64,{base64.b64encode(data).decode('ascii')}"
    return ImagePart(url=url, media_type=media_type, path=path)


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
