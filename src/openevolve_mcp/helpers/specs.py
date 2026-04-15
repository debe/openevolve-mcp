"""Markdown spec loader.

Not an evaluator — the MCP server does not call into this at commit time.
Claude Code imports it directly from its session when it wants to read a
user-supplied markdown spec, pull out its assertions, and use them as
part of the evaluation step.

Spec format: standard markdown. `- [ ] ...` task-list items (checked or
unchecked) are pulled out as structured assertions; the rest is left
intact as `.context` so Claude can read the full document alongside.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_TASK_LIST_RE = re.compile(
    r"^[ \t]*-[ \t]+\[[ xX]\][ \t]+(.+)$", re.MULTILINE
)
_H1_RE = re.compile(r"^#[ \t]+(.+)$", re.MULTILINE)
_REQ_LINE_RE = re.compile(
    r"^[ \t]*-[ \t]+(?:MUST|SHOULD|SHALL|MUST NOT|SHALL NOT):?[ \t]+(.+)$",
    re.MULTILINE | re.IGNORECASE,
)


@dataclass
class Spec:
    """Parsed markdown spec file.

    Attributes:
        path: Resolved filesystem path of the spec.
        title: The first `# H1` heading if present.
        assertions: Structured assertions pulled from task-list items and
            `MUST`/`SHOULD`/`SHALL` bullets.
        context: The full raw markdown, unchanged.
    """

    path: Path
    title: str | None
    assertions: list[str]
    context: str


def load_spec(path: str | Path) -> Spec:
    """Load a markdown spec from disk and extract assertions."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Spec file not found: {resolved}")

    raw = resolved.read_text(encoding="utf-8")

    assertions: list[str] = []
    for m in _TASK_LIST_RE.finditer(raw):
        assertions.append(m.group(1).strip())
    for m in _REQ_LINE_RE.finditer(raw):
        assertion = m.group(1).strip()
        if assertion not in assertions:
            assertions.append(assertion)

    title_match = _H1_RE.search(raw)
    title = title_match.group(1).strip() if title_match else None

    return Spec(
        path=resolved,
        title=title,
        assertions=assertions,
        context=raw,
    )


def format_as_context(spec: Spec) -> str:
    """Render a spec as a single string suitable for inclusion in a prompt.

    Lists the structured assertions at the top for easy scanning, then
    appends the full raw markdown below.
    """
    lines: list[str] = []
    if spec.title:
        lines.append(f"# Spec: {spec.title}")
    else:
        lines.append(f"# Spec: {spec.path.name}")
    lines.append(f"Source: {spec.path}")
    lines.append("")
    if spec.assertions:
        lines.append("## Assertions ({})".format(len(spec.assertions)))
        for i, assertion in enumerate(spec.assertions, 1):
            lines.append(f"{i}. {assertion}")
        lines.append("")
    lines.append("## Full spec")
    lines.append(spec.context)
    return "\n".join(lines)
