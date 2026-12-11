"""回答：默认走抽取式（无模型也能演示），配了模型走生成式。

抽取式的存在意义：面试/演示时不依赖 API key 也能跑通全链路，
而且它天然不会编 —— 每句话都能指回原文。
"""

from __future__ import annotations

import json
import os
import urllib.request

from .retriever import highlight
from .chunker import Chunk

NO_CONTEXT = (
    "当前权限范围内没有检索到可依据的制度条款。\n"
    "这类问题请不要凭经验回答，转交业务负责人确认后再回复客户。"
)

SYSTEM_PROMPT = """你是企业内部制度问答助手，只回答知识库中明确写到的内容。

硬性要求：
1. 只能使用给定的【资料】作答，不得补充资料之外的常识或推测。
2. 每条结论后面用 [序号] 标注来源，如 [1]。
3. 资料不足以回答时，直接说"制度中未明确规定"，并建议转交业务负责人。
4. 涉及金额、时效、权限的数字必须原样引用，不得改写。"""


def build_context(chunks: list[Chunk]) -> str:
    lines = []
    for i, c in enumerate(chunks, 1):
        lines.append(f"[{i}] {c.doc_title} · {c.section}\n{c.text}")
    return "\n\n".join(lines)


def _call_llm(query: str, context: str) -> str | None:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return None
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("LLM_MODEL", "gpt-4o-mini")
    payload = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"【资料】\n{context}\n\n【问题】{query}"},
        ],
    }
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"].strip()
    except Exception as exc:  # 网络或配额问题不该让整个问答挂掉
        return f"（模型调用失败，已降级为原文摘录：{exc}）\n\n" + _extractive(query, [])


def _extractive(query: str, chunks: list[Chunk]) -> str:
    if not chunks:
        return NO_CONTEXT
    out = ["根据制度条款，检索到以下内容：\n"]
    for i, c in enumerate(chunks, 1):
        out.append(f"{i}. {highlight(c.text, query)} [{i}]")
    out.append("\n（当前为抽取式回答，未启用模型生成；引用见下方来源。）")
    return "\n".join(out)


def answer(query: str, chunks: list[Chunk], allow_llm: bool = True) -> dict:
    """返回结构化答案：内容 + 引用 + 是否降级。"""
    if not chunks:
        return {"answer": NO_CONTEXT, "citations": [], "mode": "none"}

    text = _call_llm(query, build_context(chunks)) if allow_llm else None
    mode = "llm" if text else "extractive"
    if text is None:
        text = _extractive(query, chunks)

    return {
        "answer": text,
        "citations": [
            {"n": i, "source": c.citation, "doc_id": c.doc_id}
            for i, c in enumerate(chunks, 1)
        ],
        "mode": mode,
    }
