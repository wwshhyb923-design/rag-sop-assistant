"""检索：BM25 + 中文二元切分。

不用向量库的理由：企业 SOP 是**术语高度固定**的文本（"补发""尾期验货""毛利"），
关键词检索在术语命中上比向量更稳，而且零依赖、可解释——能说清为什么召回这一段。
生产环境里通常做成 BM25 与向量的混合检索，见 README 的下一步。
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .chunker import Chunk

CJK = re.compile(r"[\u4e00-\u9fff]")
ASCII_WORD = re.compile(r"[a-z0-9]+")
ASCII_STOP = {
    "the", "a", "an", "of", "to", "and", "is", "are", "for", "on", "in",
    "how", "what", "why", "do", "does", "i", "my", "we", "you",
}

# 中文疑问/虚词二元组。不加这个表，问"今天天气怎么样"也能靠"怎么"命中"客户问交期怎么答"，
# 看起来召回了，实际是噪声 —— 弱相关召回比召回为空更有害。
CJK_STOP = {
    "怎么", "么样", "什么", "如何", "是否", "是不", "不是", "可以",
    "请问", "一下", "我们", "你们", "他们", "这个", "那个", "为什",
}


def tokenize(text: str) -> list[str]:
    """中文按字二元切，英文按词。不依赖分词器，避免为部署多装一个模型。"""
    text = text.lower()
    tokens = [w for w in ASCII_WORD.findall(text) if w not in ASCII_STOP]
    cjk = "".join(CJK.findall(text))
    tokens.extend(
        bg for bg in (cjk[i : i + 2] for i in range(len(cjk) - 1))
        if bg not in CJK_STOP
    )
    return tokens


class BM25:
    """BM25，带章节标题加权。

    标题加权是这里唯一一处"手工调"的地方，理由很实在：
    SOP 里"补发""毛利目标""交期风险"这类标题本身就是最强的相关性信号，
    首版只索引正文时，问"多少钱以内能补发"会命中"金额审批权限"那一节（因为都有"以内""超过"），
    而真正该看的《补发与补偿规则·补发》排在第二 —— 标题加权把这个问题解决了。
    """

    TITLE_WEIGHT = 2

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.docs = [
            tokenize(c.section) * self.TITLE_WEIGHT + tokenize(c.text)
            for c in chunks
        ]
        self.doc_len = [len(d) for d in self.docs]
        self.avg_len = (sum(self.doc_len) / len(self.doc_len)) if self.docs else 0.0
        self.tf = [Counter(d) for d in self.docs]
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        # BM25 的 idf 让"到处都出现的词"降权，这里加 1 保证非负
        self.idf = {
            term: math.log(1 + (n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out: list[float] = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / (self.avg_len or 1))
            for term in q:
                f = tf.get(term)
                if not f:
                    continue
                s += self.idf.get(term, 0.0) * (f * (self.k1 + 1)) / (f + norm)
            out.append(s)
        return out

    def search(
        self, query: str, k: int = 3, min_score: float = 1.0
    ) -> list[tuple[Chunk, float]]:
        """低于 min_score 的召回一律丢弃。

        宁可返回空，也不要为了凑满 top-k 塞一段弱相关的内容 ——
        模型拿到弱相关内容，一定会顺着它编出一个像模像样的答案。
        """
        scored = list(zip(self.chunks, self.scores(query)))
        scored = [x for x in scored if x[1] >= min_score]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


def highlight(text: str, query: str, width: int = 90) -> str:
    """取包含查询词的一段作为摘录，让答案有据可查。"""
    terms = [t for t in tokenize(query) if len(t) == 2]
    pos = -1
    for t in terms:
        pos = text.find(t)
        if pos >= 0:
            break
    if pos < 0:
        return text[:width].replace("\n", " ")
    start = max(0, pos - width // 3)
    return text[start : start + width].replace("\n", " ")
