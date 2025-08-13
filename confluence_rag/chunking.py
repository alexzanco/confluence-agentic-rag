from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

from bs4 import BeautifulSoup
from markdownify import markdownify as md
from slugify import slugify


HEADING_TAGS = [f"h{i}" for i in range(1, 7)]


@dataclass
class SectionChunk:
    anchor: str
    h_level: int
    title: str
    html: str
    text: str


def html_to_sections(storage_html: str) -> List[SectionChunk]:
    soup = BeautifulSoup(storage_html, "html.parser")

    # Extract headings and their following siblings until the next heading
    sections: List[SectionChunk] = []
    all_nodes = list(soup.children)
    # Confluence storage often wraps in a <div>
    if len(all_nodes) == 1 and getattr(all_nodes[0], "name", None) == "div":
        container = all_nodes[0]
    else:
        container = soup

    headings = container.find_all(HEADING_TAGS)
    if not headings:
        # Fallback: treat entire doc as one section
        plain = md(str(container))
        sections.append(
            SectionChunk(anchor="top", h_level=1, title="Document", html=str(container), text=plain)
        )
        return sections

    for idx, h in enumerate(headings):
        level = int(h.name[1])
        title = h.get_text(strip=True)
        anchor = h.get("id") or slugify(title)

        # Collect nodes until next heading
        content_nodes = []
        for sib in h.next_siblings:
            if getattr(sib, "name", None) in HEADING_TAGS:
                break
            content_nodes.append(sib)
        html_content = "".join(str(n) for n in content_nodes)
        text_content = md(str(h) + html_content)
        sections.append(
            SectionChunk(anchor=anchor, h_level=level, title=title, html=str(h) + html_content, text=text_content)
        )

    return sections


