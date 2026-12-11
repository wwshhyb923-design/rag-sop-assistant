"""权限：在检索之前裁剪候选集。

为什么必须前置：
1. 检索后过滤，会先算出"命中了几条机密文档"，这个信号本身会泄漏信息
   （例如返回"找到 3 条但无权查看"，等于告诉对方有这份文件）。
2. 后置过滤会让 top-k 变空 —— 用户明明有权看某份文档，却因为前面被机密文档占位而拿不到。
3. 机密内容一旦进入上下文，日志、缓存、模型调用链路上都会留痕。

规则只有两条：等级不超过上限，且机密级文档必须同部门。
"""

from __future__ import annotations

from dataclasses import dataclass

from .chunker import Chunk

LEVELS = {"public": 0, "internal": 1, "confidential": 2}


@dataclass(frozen=True)
class UserContext:
    user_id: str
    dept: str
    max_level: str = "internal"

    def level_value(self) -> int:
        return LEVELS.get(self.max_level, 1)


def can_view(chunk: Chunk, ctx: UserContext) -> bool:
    doc_level = LEVELS.get(chunk.level)
    if doc_level is None:
        return False  # 未知等级按拒绝处理，不放行
    if doc_level > ctx.level_value():
        return False
    # 机密级额外要求同部门：跨部门即使等级够也不给
    if chunk.level == "confidential" and chunk.dept not in (ctx.dept, "all"):
        return False
    return True


def filter_chunks(chunks: list[Chunk], ctx: UserContext) -> tuple[list[Chunk], int]:
    """返回 (可见切片, 被拦截数量)。"""
    allowed = [c for c in chunks if can_view(c, ctx)]
    return allowed, len(chunks) - len(allowed)
