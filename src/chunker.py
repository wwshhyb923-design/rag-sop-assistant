"""切分：按标题层级切，保留"章节路径"作为引用依据。

不按固定字数硬切 —— 一条规则被切断，检索回来就是半句话，
模型会拿半句话编出一个看起来很对的答案。
"""

from __future__ import annotations

from dataclasses import dataclass

from .loader import Doc

MAX_CHARS = 600


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    dept: str
    level: str
    text: str

    @property
    def citation(self) -> str:
        return f"《{self.doc_title}》· {self.section}"


def split_doc(doc: Doc) -> list[Chunk]:
    chunks: list[Chunk] = []
    section = "正文"
    buf: list[str] = []
    idx = 0

    def flush() -> None:
        nonlocal idx, buf
        text = "\n".join(buf).strip()
        if text:
            idx += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{idx}",
                    doc_id=doc.doc_id,
                    doc_title=doc.title,
                    section=section,
                    dept=doc.dept,
                    level=doc.level,
                    text=text,
                )
            )
        buf = []

    for line in doc.body.splitlines():
        if line.startswith("## "):
            flush()
            section = line[3:].strip()
            continue
        buf.append(line)
        # 单章节过长时按段落再切一刀，避免召回段落过大挤占上下文
        if sum(len(x) for x in buf) > MAX_CHARS:
            flush()

    flush()
    return chunks


def split_all(docs: list[Doc]) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(split_doc(d))
    return out
