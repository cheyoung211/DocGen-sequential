"""What the checkers should read as "the document text" of a stored artifact.

The real producers (``adapters.TextAgentProducer`` / ``BlockPatchProducer``)
persist an artifact's content as the JSON of what they produced: a SECTION
is a ``TextAgentOutput`` (``{"blocks": [...]}``), a BLOCK is one
``ContentBlock``. That is the right thing to store (it keeps the declared
``math_claims`` and their anchors next to the text), but it is the wrong
thing to *scan*: line numbers in a one-line JSON string are meaningless,
``\\n`` and ``\\\\Cref`` are JSON-escaped, and an anchor computed against a
block's ``content`` cannot match a character offset into the envelope.
Before B4 the dependency checker (C4) read the envelope as if it were text;
that was a latent bug of the same shape the observed-anchor gate would have
hit, so both now go through this module.

Detection is by *shape*, not by trusting a caller flag: only a JSON object
that parses as a ``TextAgentOutput`` or a ``ContentBlock`` is unwrapped.
Anything else -- plain text, a JSON array of numbers (a source-data
artifact), malformed JSON -- is returned unchanged, so every artifact that
was already plain text keeps behaving exactly as before.
"""

from __future__ import annotations

import json
from typing import List, Optional, Sequence

from src.common.schemas import ContentBlock, TextAgentOutput


def render_draft_with_anchors(blocks: Sequence[ContentBlock]) -> str:
    """Identical to ``TextAgent._render_draft_with_anchors`` -- the
    ``% <layout-anchor:id>`` comment ahead of each block is what lets a
    line number be mapped back to a block (``locate_block_for_line``). A
    test pins the two together so they cannot drift."""
    rendered: List[str] = []
    for block in blocks:
        rendered.append(f"% <layout-anchor:{block.block_id}>")
        rendered.append(block.content.strip())
    return "\n\n".join(rendered) + "\n"


def parse_content_blocks(content: Optional[str]) -> Optional[List[ContentBlock]]:
    """The blocks inside a stored artifact's content, or ``None`` when the
    content is not a block/section envelope at all."""
    if not content or not content.lstrip().startswith("{"):
        return None
    try:
        data = json.loads(content)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    try:
        if isinstance(data.get("blocks"), list):
            return list(TextAgentOutput.model_validate(data).blocks)
        if "type" in data and ("content" in data or "text" in data):
            return [ContentBlock.model_validate(data)]
    except Exception:  # noqa: BLE001 -- anything that does not validate is simply "not an envelope"
        return None
    return None


def section_text(content: Optional[str]) -> Optional[str]:
    """Plain text of a SECTION artifact: the anchored draft for an
    envelope, the content itself otherwise (``None`` stays ``None``)."""
    if content is None:
        return None
    blocks = parse_content_blocks(content)
    if blocks is None:
        return content
    return render_draft_with_anchors(blocks)


def block_text(content: Optional[str], block_id: Optional[str]) -> Optional[str]:
    """The exact ``content`` string of block ``block_id`` -- the string a
    ``MathAnchor`` was computed against. For a single-block envelope,
    ``block_id=None`` (or the block's own id) selects it. ``None`` when the
    artifact is not an envelope or the block is not in it: the caller must
    treat that as "cannot anchor", never fall back to scanning something
    else."""
    blocks = parse_content_blocks(content)
    if blocks is None:
        return None
    if block_id is None:
        return blocks[0].content if len(blocks) == 1 else None
    for block in blocks:
        if block.block_id == block_id:
            return block.content
    return None


def locate_block_for_line(text: str, line: int) -> Optional[str]:
    """Block id owning 1-indexed ``line`` of an anchored draft (the nearest
    preceding ``% <layout-anchor:id>`` comment), or ``None`` when the line
    sits before the first anchor."""
    owner: Optional[str] = None
    prefix = "% <layout-anchor:"
    for index, raw in enumerate(text.replace("\r\n", "\n").split("\n"), start=1):
        if index > line:
            break
        stripped = raw.strip()
        if stripped.startswith(prefix) and stripped.endswith(">"):
            owner = stripped[len(prefix) : -1]
    return owner


__all__ = [
    "block_text",
    "locate_block_for_line",
    "parse_content_blocks",
    "render_draft_with_anchors",
    "section_text",
]
