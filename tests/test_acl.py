from __future__ import annotations

import pathlib
import unittest

from src import acl, chunker, loader
from src.acl import UserContext

KB = pathlib.Path(__file__).resolve().parent.parent / "docs" / "kb"


class TestACL(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = loader.load_dir(KB)
        cls.chunks = chunker.split_all(cls.docs)

    def test_public_level_cannot_see_internal(self):
        ctx = UserContext("u1", "aftersales", "public")
        visible, blocked = acl.filter_chunks(self.chunks, ctx)
        self.assertGreater(blocked, 0)
        self.assertTrue(all(acl.LEVELS[c.level] <= 0 for c in visible))

    def test_confidential_needs_matching_dept(self):
        cross = UserContext("u2", "merchandising", "confidential")
        same = UserContext("u3", "sales", "confidential")
        v1, _ = acl.filter_chunks(self.chunks, cross)
        v2, _ = acl.filter_chunks(self.chunks, same)
        self.assertFalse(any(c.level == "confidential" for c in v1))
        self.assertTrue(any(c.level == "confidential" for c in v2))

    def test_internal_cannot_reach_confidential_even_in_dept(self):
        ctx = UserContext("u4", "sales", "internal")
        visible, _ = acl.filter_chunks(self.chunks, ctx)
        self.assertFalse(any(c.level == "confidential" for c in visible))

    def test_filter_happens_before_retrieval(self):
        """权限外的切片不能进入检索候选集，否则 top-k 会被挤占。"""
        ctx = UserContext("u5", "aftersales", "internal")
        visible, _ = acl.filter_chunks(self.chunks, ctx)
        self.assertLess(len(visible), len(self.chunks))
        for c in visible:
            self.assertTrue(acl.can_view(c, ctx))


class TestLoaderAndChunker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = loader.load_dir(KB)

    def test_every_doc_has_permission_metadata(self):
        for d in self.docs:
            self.assertIn(d.level, acl.LEVELS, f"{d.doc_id} 密级未定义")
            self.assertTrue(d.dept, f"{d.doc_id} 缺少部门")

    def test_chunks_keep_section_path(self):
        chunks = chunker.split_all(self.docs)
        self.assertTrue(chunks)
        for c in chunks:
            self.assertTrue(c.section)
            self.assertIn(c.doc_title, c.citation)


if __name__ == "__main__":
    unittest.main()
