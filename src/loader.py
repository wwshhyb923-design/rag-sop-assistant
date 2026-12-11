"""知识库文档加载：解析 front-matter 里的权限元数据。

关键点：权限不是靠"回答时打码"，而是在**加载阶段就把元数据带出来**，
后面检索时才能做检索前裁剪。
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field

DEFAULT_LEVEL = "internal"


@dataclass
class Doc:
    doc_id: str
    title: str
    dept: str
    level: str
    updated: str
    path: str
    text: str
    body: str = field(default="")


def _parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    """极简 front-matter 解析，不引入 yaml 依赖（只支持 key: value）。"""
    if not raw.startswith("---"):
        return {}, raw
    parts = raw.split("---", 2)
    if len(parts) < 3:
        return {}, raw
    meta: dict[str, str] = {}
    for line in parts[1].strip().splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip()
    return meta, parts[2].strip()


def load_dir(path: str | pathlib.Path) -> list[Doc]:
    root = pathlib.Path(path)
    docs: list[Doc] = []
    for p in sorted(root.glob("*.md")):
        raw = p.read_text(encoding="utf-8")
        meta, body = _parse_front_matter(raw)
        docs.append(
            Doc(
                doc_id=p.stem,
                title=meta.get("title", p.stem),
                dept=meta.get("dept", "all"),
                level=meta.get("level", DEFAULT_LEVEL),
                updated=meta.get("updated", ""),
                path=str(p),
                text=body,
                body=body,
            )
        )
    return docs
