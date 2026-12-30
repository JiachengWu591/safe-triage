"""Every word safe-triage publishes comes from this file.

The only values filled in are issue numbers that the act job has checked and
label names from the maintainer's own list. Nothing a model wrote goes in.
"""

from __future__ import annotations

from collections.abc import Sequence

from safetriage.config import Language, Mode

# Marks a comment as ours, so that an issue is commented on only once.
MARKER = "<!-- safe-triage -->"

_TEXT: dict[Language, dict[str, str]] = {
    "en": {
        "suggest": "Suggested labels: {labels}",
        "apply": "Labels added: {labels}",
        "duplicates": "Possibly the same as: {numbers}",
        "footer": (
            "_Automated message from a fixed template. Nothing was closed or edited; "
            "a maintainer decides what happens next._"
        ),
    },
    "zh": {
        "suggest": "建议的标签：{labels}",
        "apply": "已添加标签：{labels}",
        "duplicates": "可能与这些 issue 重复：{numbers}",
        "footer": "_这是按固定模板自动生成的消息。没有关闭或修改任何内容，后续由维护者决定。_",
    },
}


def render_comment(
    language: Language,
    mode: Mode,
    labels: Sequence[str],
    duplicates: Sequence[int],
) -> str:
    """Build the one comment safe-triage posts on an issue."""
    if not labels and not duplicates:
        raise ValueError("nothing to say")
    text = _TEXT[language]
    lines = [MARKER]
    if labels:
        lines.append(text[mode].format(labels=", ".join(f"`{name}`" for name in labels)))
    if duplicates:
        lines.append(
            text["duplicates"].format(numbers=", ".join(f"#{number}" for number in duplicates))
        )
    lines.append("")
    lines.append(text["footer"])
    return "\n".join(lines)
