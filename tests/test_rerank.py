"""步骤 9 验收测试：Rerank 重排序与边界约束。

全部注入假 scorer，不下载 0.57GB 模型、不产生任何 API 费用。
运行：.venv/Scripts/python.exe -m unittest tests.test_rerank -v
"""

import copy
import unittest

from src.config_loader import load_config
from src.retrieval.rerank import RERANK_VERSION, rerank_results


class FakeScorer:
    """返回预设分数，并记录调用参数供断言。"""

    def __init__(self, scores):
        self.scores = list(scores)
        self.calls = []

    def score(self, query, documents):
        self.calls.append((query, list(documents)))
        return self.scores


def _item(cid, rrf, status="现行", source="本院") -> dict:
    doc_id = cid.rsplit("-", 1)[0]
    return {
        "chunk_id": cid,
        "rrf_score": rrf,
        "vector_score": 0.7,
        "bm25_score": 1.0,
        "doc_id": doc_id,
        "family_id": "FAM-0001",
        "title": "压疮预防与护理制度",
        "version_label": "2025版",
        "status": status,
        "source": source,
        "visible_roles": "全部",
        "source_refs": [f"{doc_id}#p0"],
        "text": f"条款内容 {cid}，压力性损伤风险评估",
    }


def _search_result(items, refused=False) -> dict:
    return {
        "query": "压力性损伤评分阈值",
        "refused": refused,
        "reason": "相似度低于阈值，资料库中未找到相关规定" if refused else None,
        "max_similarity": 0.39 if refused else 0.72,
        "threshold": 0.5,
        "filters": {
            "role": None,
            "include_history": False,
            "include_external": False,
        },
        "results": items,
        "stats": {
            "vector_candidates": 10,
            "bm25_candidates": 5,
            "merged": 8,
            "after_filter": len(items),
            "after_dedupe": len(items),
        },
    }


class TestRerankBoundaries(unittest.TestCase):
    """边界：拒答不进 Rerank、过滤不可逆、异常显式报错。"""

    def test_refused_result_bypasses_rerank(self):
        scorer = FakeScorer([9.9])
        result = rerank_results(_search_result([], refused=True), scorer=scorer)
        self.assertTrue(result["refused"])
        self.assertFalse(result["reranked"])
        self.assertEqual(result["rerank_version"], RERANK_VERSION)
        self.assertEqual(scorer.calls, [])
        self.assertEqual(result["reason"], "相似度低于阈值，资料库中未找到相关规定")

    def test_empty_results_without_refusal_raises(self):
        with self.assertRaisesRegex(ValueError, "禁止静默通过"):
            rerank_results(_search_result([]), scorer=FakeScorer([]))

    def test_filtered_items_cannot_come_back(self):
        items = [
            _item("D-0001-C001", 0.03),
            _item("D-0002-C002", 0.02),
        ]
        result = rerank_results(
            _search_result(items), scorer=FakeScorer([0.5, 0.9])
        )
        ids = {r["chunk_id"] for r in result["results"]}
        self.assertEqual(ids, {"D-0001-C001", "D-0002-C002"})
        self.assertTrue(all(r["status"] == "现行" for r in result["results"]))
        self.assertTrue(all(r["source"] == "本院" for r in result["results"]))

    def test_score_count_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, "分数数量"):
            rerank_results(
                _search_result([_item("D-0001-C001", 0.03)]),
                scorer=FakeScorer([0.1, 0.2]),
            )


class TestRerankBehavior(unittest.TestCase):
    """行为：重排、双分数、截断、候选数、稳定排序。"""

    def test_rerank_orders_by_score(self):
        items = [
            _item("D-0001-C001", 0.031),
            _item("D-0002-C002", 0.029),
            _item("D-0003-C003", 0.014),
        ]
        scorer = FakeScorer([0.1, 0.9, 0.5])
        result = rerank_results(_search_result(items), scorer=scorer)
        self.assertEqual(
            [r["chunk_id"] for r in result["results"]],
            ["D-0002-C002", "D-0003-C003", "D-0001-C001"],
        )
        self.assertEqual(
            [r["rerank_rank"] for r in result["results"]], [1, 2, 3]
        )

    def test_dual_scores_and_original_fields_preserved(self):
        item = _item("D-0001-C001", 0.031)
        result = rerank_results(
            _search_result([item]), scorer=FakeScorer([2.75])
        )
        first = result["results"][0]
        self.assertEqual(first["rrf_score"], 0.031)
        self.assertEqual(first["rerank_score"], 2.75)
        self.assertEqual(first["source_refs"], ["D-0001#p0"])
        self.assertEqual(first["text"], item["text"])
        self.assertEqual(first["chunk_id"], "D-0001-C001")

    def test_top_k_truncates(self):
        items = [_item(f"D-000{i}-C001", 0.03 - i * 0.001) for i in range(1, 7)]
        result = rerank_results(
            _search_result(items),
            scorer=FakeScorer([6, 5, 4, 3, 2, 1]),
            top_k=2,
        )
        self.assertEqual(len(result["results"]), 2)
        self.assertEqual(result["stats"]["rerank_returned"], 2)

    def test_rerank_top_n_limits_candidates(self):
        cfg = copy.deepcopy(load_config())
        cfg["retrieval"]["rerank_top_n"] = 2
        items = [_item(f"D-000{i}-C001", 0.03) for i in range(1, 7)]
        scorer = FakeScorer([0.9, 0.1])
        result = rerank_results(
            _search_result(items), scorer=scorer, config=cfg
        )
        self.assertEqual(len(scorer.calls[0][1]), 2)
        self.assertEqual(result["stats"]["rerank_candidates"], 2)

    def test_query_passed_unchanged_to_scorer(self):
        scorer = FakeScorer([0.5])
        rerank_results(
            _search_result([_item("D-0001-C001", 0.03)]), scorer=scorer
        )
        self.assertEqual(scorer.calls[0][0], "压力性损伤评分阈值")

    def test_stats_preserved_and_extended(self):
        result = rerank_results(
            _search_result([_item("D-0001-C001", 0.03)]),
            scorer=FakeScorer([0.5]),
        )
        self.assertEqual(result["stats"]["vector_candidates"], 10)
        self.assertEqual(result["stats"]["bm25_candidates"], 5)
        self.assertEqual(result["stats"]["rerank_candidates"], 1)
        self.assertEqual(result["stats"]["rerank_returned"], 1)

    def test_equal_scores_sort_stably_by_chunk_id(self):
        items = [
            _item("D-0003-C001", 0.03),
            _item("D-0001-C001", 0.03),
            _item("D-0002-C001", 0.03),
        ]
        result = rerank_results(
            _search_result(items), scorer=FakeScorer([0.5, 0.5, 0.5])
        )
        self.assertEqual(
            [r["chunk_id"] for r in result["results"]],
            ["D-0001-C001", "D-0002-C001", "D-0003-C001"],
        )

    def test_metadata_of_search_result_kept(self):
        result = rerank_results(
            _search_result([_item("D-0001-C001", 0.03)]),
            scorer=FakeScorer([0.5]),
        )
        self.assertEqual(result["max_similarity"], 0.72)
        self.assertEqual(result["threshold"], 0.5)
        self.assertEqual(result["filters"]["role"], None)
        self.assertEqual(result["rerank_model"], "injected-scorer")

    def test_config_points_to_local_chinese_reranker(self):
        cfg = load_config()["rerank"]
        self.assertEqual(cfg["model"], "BAAI/bge-reranker-v2-m3-int8")
        self.assertEqual(cfg["cache_dir"], "data/models")


class TestRerankSecondaryRefusal(unittest.TestCase):
    """步骤 18：Rerank 后二次拒答（真实语料标定的结构性改进）。"""

    def _cfg(self, enabled=True, min_score=-1.7):
        return {
            "retrieval": {"top_k": 5, "rerank_top_n": 10},
            "rerank": {
                "model": "BAAI/bge-reranker-v2-m3-int8",
                "refusal": {"enabled": enabled, "min_score": min_score},
            },
        }

    def test_low_score_becomes_refusal(self):
        result = rerank_results(
            _search_result([_item("D-0001-C001", 0.03)]),
            scorer=FakeScorer([-3.0]),
            config=self._cfg(),
        )
        self.assertTrue(result["refused"])
        self.assertEqual(result["results"], [])
        self.assertIn("-3.0", result["reason"])
        self.assertTrue(result["reranked"])

    def test_high_score_passes(self):
        result = rerank_results(
            _search_result([_item("D-0001-C001", 0.03)]),
            scorer=FakeScorer([1.8]),
            config=self._cfg(),
        )
        self.assertFalse(result["refused"])
        self.assertEqual(len(result["results"]), 1)
        self.assertEqual(result["results"][0]["rerank_score"], 1.8)

    def test_threshold_boundary_equal_passes(self):
        result = rerank_results(
            _search_result([_item("D-0001-C001", 0.03)]),
            scorer=FakeScorer([-1.7]),
            config=self._cfg(),
        )
        self.assertFalse(result["refused"])

    def test_disabled_cfg_keeps_legacy_behavior(self):
        result = rerank_results(
            _search_result([_item("D-0001-C001", 0.03)]),
            scorer=FakeScorer([-9.0]),
            config=self._cfg(enabled=False),
        )
        self.assertFalse(result["refused"])
        self.assertEqual(len(result["results"]), 1)

    def test_already_refused_skips_secondary(self):
        result = rerank_results(
            _search_result([], refused=True),
            scorer=FakeScorer([]),
            config=self._cfg(),
        )
        self.assertTrue(result["refused"])
        self.assertFalse(result["reranked"])
        self.assertNotIn("rerank_refusal", result["stats"])

    def test_stats_record_refusal_signal(self):
        result = rerank_results(
            _search_result([_item("D-0001-C001", 0.03)]),
            scorer=FakeScorer([-5.0]),
            config=self._cfg(),
        )
        sig = result["stats"]["rerank_refusal"]
        self.assertEqual(sig["judge"], "rerank_secondary")
        self.assertEqual(sig["best_score"], -5.0)
        self.assertEqual(sig["min_score"], -1.7)

    def test_real_config_has_calibrated_threshold(self):
        """批次2重标定后跨批阈值由 -1.7 调整为 -1.0：
        批次2最优 0.2 会误拒批次1「复核时间」题(-0.708)，-1.0 兼顾两批。"""
        rr = load_config()["rerank"]["refusal"]
        self.assertTrue(rr["enabled"])
        self.assertEqual(rr["min_score"], -1.0)


if __name__ == "__main__":
    unittest.main()
