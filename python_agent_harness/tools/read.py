"""Read tool: whole-file reads with a size limit, streamed line ranges.

Read mirrors `gptel-agent--read-file-lines`: whole-file reads are
refused above READ_SIZE_LIMIT (400 KB, matching
`gptel-agent-read-file-size-threshold`), and line ranges are streamed
instead of loading the whole file into memory.  Oversized range
results are spilled to a temp file like Glob/Grep results, so nothing
is ever silently truncated.
"""

from __future__ import annotations

import os

from ..io.attachments import (
    IMAGE_EXTENSIONS,
    SNIFF_BYTES,
    AttachmentError,
    load_image,
    sniff_image_type,
)
from .base import Tool, ToolContext, ToolResult, resolve_path
from .filesystem import READ_SIZE_LIMIT, _spool


class Read(Tool):
    name = "Read"
    is_readonly = True
    instructions = """\
**When to use `Read`:**
- You need to examine file contents
- Before editing any file (required)
- You know the exact file path
- Understanding code structure and implementation
- You need to SEE an image (screenshot, diagram, chart) — the image is
  returned to you, so this is how you verify rendered output

**When NOT to use `Read`:**
- Searching for files by name → use `Glob`
- Searching file contents across multiple files → use `Grep`

**How to use `Read`:**
- Read the whole file when possible; omit `start_line` and `end_line`.
- For large files, use `start_line` and `end_line` to read specific sections.
- Always read a file before editing it; `Edit` requires prior reading.
- Multiple files can be read in parallel using separate `Read` calls.
- Line ranges do not apply to images.
- Local files only: web URLs are refused.
"""
    description = (
        "Read file contents between specified line numbers `start_line` and "
        "`end_line`, with both ends included.\n\n"
        'Consider using the "Grep" tool to find the right range to read first.\n\n'
        "Reads the whole file if the line range is not provided.\n\n"
        f"Files over {READ_SIZE_LIMIT // 1024} KB require a line range.\n\n"
        "Very large line ranges are spilled to a temp file (see the 'Stored "
        "in:' path); use Read to view the full output.\n\n"
        "Image files (png/jpg/gif/webp) are returned as images, not text."
    )
    parameters = {
        "type": "object",
        "properties": {
            "file_path": {"type": "string", "description": "The path to the file to be read"},
            "start_line": {
                "type": "integer",
                "description": "The line to start reading from, defaults to the start of the file",
            },
            "end_line": {
                "type": "integer",
                "description": "The line up to which to read, defaults to the end of the file.",
            },
        },
        "required": ["file_path"],
    }

    @staticmethod
    def _image_type(full: str) -> str | None:
        """The image MIME type of FULL, or None when it is not an image.

        The magic-byte check catches an extensionless screenshot, which
        would otherwise be read as text and dump binary into context.
        It runs whatever the size: an oversized image must be reported
        as one by ``load_image``, not fall through to the text path.
        """
        ext = os.path.splitext(full)[1].lower()
        if ext in IMAGE_EXTENSIONS:
            return IMAGE_EXTENSIONS[ext]
        if ext:
            return None
        try:
            with open(full, "rb") as f:
                return sniff_image_type(f.read(SNIFF_BYTES))
        except OSError:
            return None

    def run(self, args: dict, ctx: ToolContext) -> str:
        path = args["file_path"]
        if path.lower().startswith(("http://", "https://")):
            # no network access from a read-only tool (plan mode allows it)
            return (
                f"Error: cannot read {path}: Read takes local files only; "
                "download the file first (e.g. with Bash), then Read the local copy"
            )
        full = resolve_path(path, ctx.cwd)
        if os.path.isdir(full):
            return f"Error: cannot read {path}: is a directory"
        try:
            size = os.path.getsize(full)
        except OSError as e:
            return f"Error: cannot read {path}: {e}"
        start = args.get("start_line")
        end = args.get("end_line")
        # Images are returned as media parts, not text: the runner
        # delivers them as a harness-injected user message.  Checked
        # before the size limit — images may be far larger than text.
        media_type = self._image_type(full)
        if media_type is not None:
            if start is not None or end is not None:
                return f"Error: {path} is an image; line ranges do not apply"
            part = load_image(full, path, media_type)
            if isinstance(part, AttachmentError):
                return f"Error: {part.message}"
            kb = f"{size / 1024:.0f} KB" if size >= 1024 else f"{size} bytes"
            # neutral wording: the runner notes it if the image is not shown after all
            return ToolResult(f"[image: {path} ({part.media_type}, {kb})]", [part])
        if start is None and end is None:
            if size > READ_SIZE_LIMIT:
                return (
                    f"Error: File is too large ({size // 1024} KB > "
                    f"{READ_SIZE_LIMIT // 1024} KB). Please specify a line "
                    "range to read"
                )
            try:
                with open(full, encoding="utf-8", errors="replace") as f:
                    return f.read()
            except OSError as e:
                return f"Error: cannot read {path}: {e}"
        start = int(start or 1)
        if start < 1:
            start = 1
        if end is not None:
            end = int(end)
            if start > end:
                return f"Error: start_line {start} > end_line {end}"
        # Stream the file line by line instead of loading it whole, so
        # huge files can be read in ranges with constant memory.
        selected: list[str] = []
        total: int | None = None  # exact line count once EOF is reached
        reached_eof = True
        try:
            with open(full, encoding="utf-8", errors="replace") as f:
                for lineno, line in enumerate(f, 1):
                    if end is not None and lineno > end:
                        reached_eof = False
                        break
                    total = lineno
                    if lineno >= start:
                        selected.append(line)
        except OSError as e:
            return f"Error: cannot read {path}: {e}"
        if end is not None and reached_eof and total is not None:
            end = min(end, total)  # clamp to the real file end
        if total is None:
            total = 0  # empty file
        if start > total:
            return f"Error: start_line {start} > end_line {end if end is not None else total}"
        end_eff = end if end is not None else total
        if total is not None and reached_eof:
            header = f"Showing lines {start}-{end_eff} of {total}:\n\n"
        else:
            header = f"Showing lines {start}-{end_eff}:\n\n"
        return _spool(header + "".join(selected), "read")
