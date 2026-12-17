"""步骤 8 验收测试：混合检索、RRF 融合、过滤与拒答。

自建小型双索引 + 可注入的假 embedder，完全不依赖真实模型下载或云端 API。
运行：.venv/Scripts/python.exe -m unittest tests.test_hybrid_search -v
"""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.config_loader import load_config
from src.retrieval.build_index import build_all_index
from src.retrieval.hybrid_search import HybridSearcher, role_allowed

DIM = 512


class FakeEmbedder:
    """建索引时给每个 chunk 一个 one-hot 向量；查询时返回指定向量。"""

    def __init__(self, query_vector=None, dimension: int = DIM):
        self.dimension = dimension
        self.query_vector = query_vector
        self.calls: list[list[str]] = []

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        self.calls.append(list(texts))
        vectors = []
        for index, _ in enumerate(texts):
            if self.query_vector is not None and len(texts) == 1:
                vector = np.asarray(self.query_vector, dtype="float32").copy()
            else:
                vector = np.zeros(self.dimension, dtype="float32")
                vector[index % self.dimension] = 1.0
            vectors.append(vector)
        return np.asarray(vectors, dtype="float32")


def _chunk(cid, text, status="现行", source="本院", roles="全部") -> dict:
    doc_id = cid.rsplit("-", 1)[0]
    return {
        "chunk_id": cid,
        "doc_id": doc_id,
        "family_id": "FAM-0001",
        "title": "压疮预防与护理制度",
        "doc_no": "护理部发〔2025〕1号",
        "issue_date": "2025-01-01",
        "version_label": "2025版",
        "status": status,
        "source": source,
        "doc_type": "制度",
        "visible_roles": roles,
        "block_types": ["paragraph"],
        "source_refs": [f"{doc_id}#p0"],
        "text": text,
        "char_count": len(text),
    }


class TestRrfAndRoles(unittest.TestCase):
    """纯逻辑：RRF 公式与角色判定，不需要索引。"""

    def test_rrf_formula(self):
        rows = HybridSearcher._rrf_merge(
            [("A", 0.9, 1)], [("A", 12.3, 1)], k=60
        )
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["rrf_score"], 2 / 61, places=6)

    def test_rrf_merges_same_chunk_from_both_lanes(self):
        rows = HybridSearcher._rrf_merge(
            [("A", 0.9, 2), ("B", 0.4, 3)],
            [("A", 5.0, 1)],
            k=60,
        )
        self.assertEqual(len(rows), 2)
        by_id = {r["chunk_id"]: r for r in rows}
        self.assertAlmostEqual(by_id["A"]["rrf_score"], 1 / 62 + 1 / 61, places=6)
        self.assertIsNotNone(by_id["A"]["vector_rank"])
        self.assertIsNotNone(by_id["A"]["bm25_rank"])

    def test_rrf_depends_on_rank_not_score_scale(self):
        first = HybridSearcher._rrf_merge([("A", 0.99, 1)], [], k=60)
        second = HybridSearcher._rrf_merge([("A", 0.01, 1)], [], k=60)
        self.assertEqual(first[0]["rrf_score"], second[0]["rrf_score"])

    def test_role_allowed_semantics(self):
        self.assertTrue(role_allowed("全部", None))
        self.assertTrue(role_allowed("全部", "临床护士"))
        self.assertTrue(role_allowed("护理部主任;护士长", "护士长"))
        self.assertFalse(role_allowed("护理部主任;护士长", "临床护士"))
        self.assertTrue(role_allowed("护理部主任，护士长", "护士长"))


class TestHybridSearch(unittest.TestCase):
    """端到端：自建索引上的检索、过滤、去重、拒答。"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.index_dir = Path(cls.tmp.name) / "index"
        cls.chunks = [
            _chunk("D-0001-C001", "高危患者评分阈值与复评频次，压力性损伤风险评估"),
            _chunk("D-0002-C002", "跌倒防范管理制度，住院患者跌倒风险评估", roles="护理部主任;护士长"),
            _chunk("D-0003-C003", "压疮预防制度历史版本，已废止", status="废止"),
            _chunk("D-0004-C004", "外院压力性损伤预防规范，仅供参考", source="示例外院某三甲医院"),
            _chunk("D-0005-C005", "高危患者评分阈值与复评频次，压力性损伤风险评估"),
        ]
        build_all_index(
            chunks=cls.chunks, embedder=FakeEmbedder(), output_dir=cls.index_dir
        )
        hit_vector = np.zeros(DIM, dtype="float32")
        hit_vector[0] = 1.0
        cls.query_embedder = FakeEmbedder(query_vector=hit_vector)
        cls.cfg = load_config()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def searcher(self, embedder=None, config=None) -> HybridSearcher:
        return HybridSearcher(
            index_dir=self.index_dir,
            chunks=self.chunks,
            embedder=embedder or self.query_embedder,
            config=config or self.cfg,
        )

    def test_default_search_excludes_deprecated_and_external(self):
        result = self.searcher().search("压力性损伤 评分阈值")
        self.assertFalse(result["refused"])
        ids = {r["chunk_id"] for r in result["results"]}
        self.assertNotIn("D-0003-C003", ids)
        self.assertNotIn("D-0004-C004", ids)

    def test_switches_include_history_and_external(self):
        result = self.searcher().search(
            "压力性损伤", include_history=True, include_external=True
        )
        self.assertFalse(result["refused"])
        self.assertEqual(result["filters"]["include_history"], True)
        self.assertEqual(result["filters"]["include_external"], True)
        self.assertGreater(result["stats"]["bm25_candidates"], 0)

    def test_role_filter_excludes_restricted_chunk(self):
        result = self.searcher().search("压力性损伤", role="临床护士")
        ids = {r["chunk_id"] for r in result["results"]}
        self.assertNotIn("D-0002-C002", ids)

    def test_near_duplicate_text_is_deduped(self):
        result = self.searcher().search("压力性损伤 评分阈值")
        ids = [r["chunk_id"] for r in result["results"]]
        self.assertFalse(
            "D-0001-C001" in ids and "D-0005-C005" in ids,
            "同质文本应只保留一条",
        )

    def test_dedupe_can_be_disabled_by_config(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["retrieval"]["dedupe_by_text"] = False
        result = self.searcher(config=cfg).search("压力性损伤 评分阈值", top_k=10)
        ids = [r["chunk_id"] for r in result["results"]]
        self.assertIn("D-0001-C001", ids)
        self.assertIn("D-0005-C005", ids)

    def test_low_similarity_refuses_before_bm25_and_cloud(self):
        miss = np.zeros(DIM, dtype="float32")
        miss[100] = 1.0
        embedder = FakeEmbedder(query_vector=miss)
        result = self.searcher(embedder=embedder).search("完全不相关的问题")
        self.assertTrue(result["refused"])
        self.assertEqual(result["results"], [])
        self.assertIn("相似度低于阈值", result["reason"])
        self.assertEqual(result["stats"]["bm25_candidates"], 0)

    def test_composite_refusal_records_zone_in_stats(self):
        """步骤 17：判据区必须进 stats，否则排障时看不出落在哪个区。"""
        miss = np.zeros(DIM, dtype="float32")
        miss[100] = 1.0
        result = self.searcher(embedder=FakeEmbedder(query_vector=miss)).search(
            "完全不相关的问题"
        )
        signals = result["stats"]["refusal_signals"]
        self.assertEqual(signals["zone"], "low")
        self.assertTrue(signals["refuse"])
        self.assertEqual(signals["judge"], "composite")
        self.assertIn("low_similarity", signals)
        self.assertEqual(result["refusal_signals"]["zone"], "low")

    def test_composite_pass_records_high_zone(self):
        result = self.searcher().search("压力性损伤 评分阈值")
        signals = result["stats"]["refusal_signals"]
        self.assertEqual(signals["zone"], "high")
        self.assertFalse(signals["refuse"])
        self.assertIn("bm25_hits", signals)

    def test_threshold_is_read_from_config(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["llm"]["similarity_threshold"] = 1.5
        result = self.searcher(config=cfg).search("压力性损伤")
        self.assertTrue(result["refused"])
        self.assertEqual(result["threshold"], 1.5)

    def test_no_visible_results_refuses(self):
        searcher = self.searcher()
        original = [c["visible_roles"] for c in self.chunks]
        try:
            for chunk in self.chunks:
                chunk["visible_roles"] = "护理部主任"
            result = searcher.search("压力性损伤", role="临床护士")
            self.assertTrue(result["refused"])
            self.assertIn("过滤后没有可见结果", result["reason"])
        finally:
            for chunk, value in zip(self.chunks, original):
                chunk["visible_roles"] = value

    def test_query_instruction_applied_to_query_only(self):
        hit = np.zeros(DIM, dtype="float32")
        hit[0] = 1.0
        embedder = FakeEmbedder(query_vector=hit)
        self.searcher(embedder=embedder).search("压力性损伤")
        instruction = self.cfg["embedding"]["query_instruction"]
        self.assertTrue(embedder.calls[-1][0].startswith(instruction))
        self.assertFalse(
            any(c["text"].startswith(instruction) for c in self.chunks)
        )

    def test_result_fields_complete(self):
        result = self.searcher().search("压力性损伤 评分阈值")
        self.assertGreater(len(result["results"]), 0)
        first = result["results"][0]
        for key in (
            "chunk_id", "rrf_score", "vector_score", "bm25_score",
            "doc_id", "family_id", "title", "version_label", "status",
            "source", "visible_roles", "source_refs", "text",
        ):
            self.assertIn(key, first)
        self.assertTrue(first["source_refs"])
        self.assertTrue(first["text"])

    def test_top_k_limits_results(self):
        result = self.searcher().search("压力性损伤", top_k=1)
        self.assertEqual(len(result["results"]), 1)

    def test_empty_query_raises(self):
        with self.assertRaisesRegex(ValueError, "查询不能为空"):
            self.searcher().search("   ")

    def test_missing_index_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                HybridSearcher(
                    index_dir=Path(tmp),
                    chunks=self.chunks,
                    embedder=self.query_embedder,
                    config=self.cfg,
                )

    def test_chunk_id_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "index"
            build_all_index(
                chunks=self.chunks, embedder=FakeEmbedder(), output_dir=source
            )
            path = source / "chunk_ids.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            data[0] = "TAMPERED"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "chunk_id 不一致"):
                HybridSearcher(
                    index_dir=source,
                    chunks=self.chunks,
                    embedder=self.query_embedder,
                    config=self.cfg,
                )


if __name__ == "__main__":
    unittest.main()
