"""Load reStructuredText documents and cut them into overlapping, section-aware chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADING_MARKS = set("=-~^'\"`#*+")
WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class Chunk:
    id: str            # "pep-0572#3"
    doc: str           # "pep-0572"
    title: str         # "PEP 572 – Assignment Expressions"
    section: str       # "Rationale > Capturing condition values"
    text: str          # the chunk body

    @property
    def indexed_text(self) -> str:
        """What gets embedded and searched: the body with its document and section in front."""
        return f"{self.title} | {self.section}\n{self.text}" if self.section else f"{self.title}\n{self.text}"


def _is_underline(line: str, above: str) -> bool:
    s = line.rstrip()
    return len(s) >= 3 and len(set(s)) == 1 and s[0] in HEADING_MARKS and len(s) >= len(above.rstrip()) > 0


def parse_rst(raw: str) -> tuple[dict[str, str], list[tuple[list[str], str]]]:
    """Split one RST document into its header fields and a list of (section path, body text)."""
    lines = raw.splitlines()
    fields: dict[str, str] = {}
    i = 0
    while i < len(lines) and (m := re.match(r"^([A-Za-z-]+):\s*(.*)$", lines[i])):
        fields[m.group(1)] = m.group(2).strip()
        i += 1
        while i < len(lines) and lines[i].startswith((" ", "\t")):      # wrapped header value
            i += 1
    levels: list[str] = []                 # underline characters in order of first use: h1, h2, ...
    path: list[str] = []
    sections: list[tuple[list[str], list[str]]] = [([], [])]
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if line.strip() and not line.startswith((" ", "..")) and _is_underline(nxt, line):
            mark = nxt.strip()[0]
            if mark not in levels:
                levels.append(mark)
            depth = levels.index(mark)
            path = path[:depth] + [line.strip()]
            sections.append((list(path), []))
            i += 2
            continue
        if _is_underline(line, line) and nxt.strip() and i + 2 < len(lines) and _is_underline(lines[i + 2], nxt):
            i += 1                          # overline of an over/underlined title; the next pass takes the title
            continue
        sections[-1][1].append(line)
        i += 1
    return fields, [(p, "\n".join(body).strip()) for p, body in sections if "\n".join(body).strip()]


def _clean(text: str) -> str:
    text = re.sub(r"^\.\. [\w-]+::.*$", "", text, flags=re.M)             # directives
    text = re.sub(r":[\w-]+:`~?([^`<]+?)(?: <[^>]+>)?`", r"\1", text)     # :pep:`572` -> 572, :class:`x` -> x
    text = re.sub(r"`([^`<]+?) <[^>]+>`__?", r"\1", text)                 # `text <url>`_ -> text
    text = text.replace("``", "`")
    return text


def chunk_text(text: str, max_words: int = 180, overlap: int = 40) -> list[str]:
    """Greedy paragraph packing up to max_words; a long paragraph is split on words, with overlap."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    cur: list[str] = []
    count = 0

    def flush():
        nonlocal cur, count
        if cur:
            chunks.append("\n\n".join(cur))
            tail = " ".join(WORD.findall(cur[-1])[-overlap:]) if overlap else ""
            cur, count = ([tail], len(WORD.findall(tail))) if tail and len(WORD.findall(cur[-1])) > overlap else ([], 0)

    for para in paras:
        words = WORD.findall(para)
        if len(words) > max_words:
            flush()
            cur, count = [], 0
            step = max_words - overlap
            for s in range(0, len(words), step):
                chunks.append(" ".join(words[s:s + max_words]))
                if s + max_words >= len(words):
                    break
            continue
        if count + len(words) > max_words:
            flush()
        cur.append(para)
        count += len(words)
    if cur and (len(cur) > 1 or not chunks or cur[0] not in chunks[-1]):
        chunks.append("\n\n".join(cur))
    return chunks


SKIP_SECTIONS = {"copyright", "references", "footnotes", "acknowledgements", "acknowledgments"}


def load_corpus(folder: str | Path, max_words: int = 180, overlap: int = 40) -> list[Chunk]:
    """Every .rst file in the folder, as chunks. Chunk ids are stable for a given text and settings."""
    out: list[Chunk] = []
    for path in sorted(Path(folder).glob("*.rst")):
        fields, sections = parse_rst(path.read_text(encoding="utf-8"))
        doc = path.stem
        number = fields.get("PEP", doc.split("-")[-1]).lstrip("0") or "0"
        title = f"PEP {number} – {fields.get('Title', doc)}"
        n = 0
        for sec_path, body in sections:
            if sec_path and sec_path[-1].strip().lower() in SKIP_SECTIONS:
                continue
            for piece in chunk_text(_clean(body), max_words, overlap):
                if len(WORD.findall(piece)) < 8:
                    continue
                out.append(Chunk(f"{doc}#{n}", doc, title, " > ".join(sec_path), piece))
                n += 1
    return out
