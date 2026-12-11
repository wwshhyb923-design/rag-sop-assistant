"""命令行入口。

    python -m src.cli index
    python -m src.cli ask "破损多少钱以内可以补发" --dept aftersales
    python -m src.cli ask "毛利率最低可以做到多少" --dept merchandising --trace
    python -m src.cli demo
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from . import acl, answer, chunker, loader, retriever

ROOT = pathlib.Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "docs" / "kb"


def _index() -> tuple[list, list]:
    docs = loader.load_dir(KB_DIR)
    chunks = chunker.split_all(docs)
    return docs, chunks


def cmd_index(_: argparse.Namespace) -> int:
    docs, chunks = _index()
    print(f"文档 {len(docs)} 份，切片 {len(chunks)} 条\n")
    print(f"{'文档':<28}{'部门':<16}{'密级':<14}切片")
    print("-" * 70)
    for d in docs:
        n = sum(1 for c in chunks if c.doc_id == d.doc_id)
        print(f"{d.title:<28}{d.dept:<16}{d.level:<14}{n}")
    return 0


def _ask(query: str, ctx: acl.UserContext, k: int, trace: bool,
         allow_llm: bool, scene: str = "") -> None:
    _, chunks = _index()
    visible, blocked = acl.filter_chunks(chunks, ctx)

    index = retriever.BM25(visible)
    hits = index.search(query, k=k)
    picked = [c for c, _ in hits]

    if scene:
        print(f"场景：{scene}")
    print(f"问题：{query}")
    print(f"提问人：{ctx.user_id} / 部门 {ctx.dept} / 权限 {ctx.max_level}")
    if trace:
        print(f"检索范围：{len(visible)} 条切片（权限外 {blocked} 条未纳入）")
    print()
    if trace and scene:
        print("（检索只用问题本身，提问人身份不进 query）")
    print()

    result = answer.answer(query, picked, allow_llm=allow_llm)
    print(result["answer"])
    if result["citations"]:
        print("\n来源：")
        for c in result["citations"]:
            print(f"  [{c['n']}] {c['source']}")
    if trace:
        print(f"\n模式：{result['mode']}")
        for c, s in hits:
            print(f"  score={s:.2f}  {c.citation}")
    print("-" * 72)


def cmd_ask(args: argparse.Namespace) -> int:
    ctx = acl.UserContext(
        user_id=args.user, dept=args.dept, max_level=args.level
    )
    _ask(args.query, ctx, args.k, args.trace, not args.no_llm)
    return 0


def cmd_demo(_: argparse.Namespace) -> int:
    cases = [
        (
            "售后客服",
            "破损多少钱以内可以直接补发",
            acl.UserContext("cs-01", "aftersales", "internal"),
        ),
        (
            "跟单员（跨部门查报价口径）",
            "毛利率最低能到多少",
            acl.UserContext("mc-07", "merchandising", "confidential"),
        ),
        (
            "业务经理（本部门查报价口径）",
            "毛利率最低能到多少",
            acl.UserContext("sa-03", "sales", "confidential"),
        ),
        (
            "新人（仅公开权限）",
            "客户说图片看不清，该怎么处理",
            acl.UserContext("new-11", "aftersales", "public"),
        ),
    ]
    print("=" * 72)
    print("演示：同一问题，不同权限看到的答案不同")
    print("=" * 72 + "\n")
    for scene, q, ctx in cases:
        _ask(q, ctx, k=2, trace=True, allow_llm=False, scene=scene)
        print()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-sop-assistant")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="查看知识库与切片统计")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("ask", help="提问")
    p.add_argument("query")
    p.add_argument("--user", default="u-001")
    p.add_argument("--dept", default="aftersales",
                   help="aftersales / sales / merchandising / all")
    p.add_argument("--level", default="internal",
                   choices=["public", "internal", "confidential"])
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--trace", action="store_true", help="显示权限裁剪与打分细节")
    p.add_argument("--no-llm", action="store_true", help="强制抽取式回答")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("demo", help="跑权限对照演示")
    p.set_defaults(func=cmd_demo)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
