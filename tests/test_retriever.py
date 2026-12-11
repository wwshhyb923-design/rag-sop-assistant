from __future__ import annotations

import pathlib
import unittest

from src import acl, chunker, loader, retriever

KB = pathlib.Path(__file__).resolve().parent.parent / "docs" / "kb"


class TestRetriever(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = chunker.split_all(loader.load_dir(KB))
        # 全权限视角，单独测检索质量
        ctx = acl.UserContext("adm", "sales", "confidential")
        cls.visible, _ = acl.filter_chunks(cls.chunks, ctx)
        cls.index = retriever.BM25(cls.visible)

    def test_tokenize_handles_chinese_and_ascii(self):
        toks = retriever.tokenize("补发金额不能超过 300 元 RMB")
        self.assertTrue(any(len(t) == 2 and "\u4e00" <= t[0] <= "\u9fff" for t in toks))
        self.assertIn("rmb", toks)

    def test_smallest_amount_query_hits_rule_doc(self):
        hits = self.index.search("破损多少钱以内可以补发", k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0][0].doc_id, "02-补发与补偿规则")

    def test_quote_query_hits_cost_doc(self):
        hits = self.index.search("毛利率最低可以做到多少", k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0][0].doc_id, "03-报价与成本口径")

    def test_unknown_query_returns_empty(self):
        """检索不到就该是空的 —— 不能为了凑 top-k 硬塞低相关段落。"""
        hits = self.index.search("今天天气怎么样", k=3)
        self.assertEqual(hits, [])

    def test_score_is_monotonic(self):
        hits = self.index.search("尾期验货在什么时候做", k=3)
        scores = [s for _, s in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))


if __name__ == "__main__":
    unittest.main()
