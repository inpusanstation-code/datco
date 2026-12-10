"""제조 문서 코퍼스 읽기.

문서마다 머리말(front matter: doc_id, title...)이 있다.
본문은 번호 붙은 제목(## 2, ### 2.1)으로 나뉜다.
조항 하나 = 인용 단위. 인용 주소는 'SOP-101#4.2' 처럼 "문서번호#조항번호"다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CORPUS = Path("data/corpus")
HEADING = re.compile(r"^(#{2,3})\s+(\d+(?:\.\d+)*)\s+(.+?)\s*$")


@dataclass(frozen=True)
class Section:
    doc_id: str
    doc_title: str
    number: str  # 예: "4.2"
    title: str
    text: str

    @property
    def cite(self) -> str:
        return f"{self.doc_id}#{self.number}"


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    doc_type: str
    version: str
    synthetic: bool
    sections: list[Section]


def _front_matter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        raise ValueError("머리말(---)이 없습니다")
    _, head, body = text.split("---", 2)
    meta = {}
    for line in head.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip().strip('"')
    return meta, body


def parse(text: str) -> Document:
    meta, body = _front_matter(text)
    sections: list[Section] = []
    current: tuple[str, str] | None = None
    buf: list[str] = []

    def flush() -> None:
        if current and "".join(buf).strip():
            sections.append(
                Section(
                    meta["doc_id"], meta["title"], current[0], current[1], "\n".join(buf).strip()
                )
            )

    for line in body.splitlines():
        m = HEADING.match(line)
        if m:
            flush()
            current, buf = (m.group(2), m.group(3)), []
        elif current:
            buf.append(line)
    flush()
    return Document(
        doc_id=meta["doc_id"],
        title=meta["title"],
        doc_type=meta.get("doc_type", ""),
        version=meta.get("version", ""),
        synthetic=meta.get("synthetic", "").lower() == "true",
        sections=sections,
    )


def load_corpus(path: Path = DEFAULT_CORPUS) -> list[Document]:
    docs = [parse(p.read_text(encoding="utf-8")) for p in sorted(path.glob("*.md"))]
    ids = [d.doc_id for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("doc_id 가 중복됩니다")
    return docs


def section_index(docs: list[Document]) -> dict[str, Section]:
    return {s.cite: s for d in docs for s in d.sections}
