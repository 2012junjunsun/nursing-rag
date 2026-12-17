"""步骤 17 验收测试：检索编排（召回 → 重排 → 截断）。

注入假 searcher、假 scorer，并替换重排函数；不加载索引、不下载模型、不联网。
"""

import unittest
from unittest.mock import patch

from src.retrieval.pipeline import default_scorer, resolve_k, run_retrieval


def _config(**overrides):
    rcfg = {"top_k": 5, "recall_k": 10}
    rcfg.update(overrides)
    return {"retrieval": rcfg}


class FakeSearcher:
    def __init__(self, refused=False, count=10):
        self.calls = []
        self.refused = refused
        self.count = count

    def search(self, query, **kwargs):
        self.calls.append((query, kwargs))
        if self.refused:
            return {
                "query": query, "refused": True,
                "reason": "证据不足", "results": [],
            }
        return {
            "query": query,
            "refused": False,
            "results": [
                {"chunk_id": f"C{i:03d}", "text": f"片段{i}"}
                for i in range(self.count)
            ],
        }


def _fake_rerank(result, **kwargs):
    return {**result, "reranked": True, "_rerank_kwargs": kwargs}


class TestResolveK(unittest.TestCase):
    def test_defaults_without_recall_k(self):
        self.assertEqual(resolve_k({"retrieval": {"top_k": 5}}), (5, 5))

    def test_recall_is_wider_than_final(self):
        self.assertEqual(resolve_k(_config()), (5, 10))

    def test_no_rerank_keeps_candidate_equal_to_final(self):
        self.assertEqual(resolve_k(_config(), use_rerank=False), (5, 5))

    def test_explicit_top_k_is_respected(self):
        self.assertEqual(resolve_k(_config(), top_k=8), (8, 10))

    def test_top_k_above_recall_wins(self):
        self.assertEqual(resolve_k(_config(), top_k=12), (12, 12))


class TestRunRetrieval(unittest.TestCase):
    def _run(self, **kwargs):
        searcher = FakeSearcher(**kwargs.pop("searcher_options", {}))
        seen = {}

        def rerank(result, **kw):
            seen.update(kw)
            return _fake_rerank(result, **kw)

        with patch("src.retrieval.pipeline.rerank_results", side_effect=rerank):
            result = run_retrieval(
                "测试查询", searcher=searcher, config=_config(),
                role="护理部主任", scorer=object(),
                **kwargs,
            )
        return result, searcher, seen

    def test_searcher_receives_recall_k_and_rerank_receives_final_k(self):
        result, searcher, seen = self._run()
        self.assertEqual(searcher.calls[0][1]["top_k"], 10)
        self.assertEqual(seen["top_k"], 5)

    def test_pipeline_k_reports_numbers(self):
        result, _, _ = self._run()
        self.assertEqual(
            result["pipeline_k"],
            {"final_k": 5, "candidate_k": 10, "rerank_applied": True},
        )

    def test_without_rerank_uses_final_k_and_skips_rerank(self):
        result, searcher, seen = self._run(use_rerank=False)
        self.assertEqual(searcher.calls[0][1]["top_k"], 5)
        self.assertEqual(seen, {})
        self.assertFalse(result["pipeline_k"]["rerank_applied"])

    def test_refused_result_short_circuits_rerank(self):
        result, _, seen = self._run(searcher_options={"refused": True})
        self.assertTrue(result["refused"])
        self.assertEqual(seen, {})
        self.assertFalse(result["pipeline_k"]["rerank_applied"])

    def test_filters_and_role_are_forwarded(self):
        _, searcher, _ = self._run(
            include_history=True, include_external=True
        )
        kwargs = searcher.calls[0][1]
        self.assertEqual(kwargs["role"], "护理部主任")
        self.assertTrue(kwargs["include_history"])
        self.assertTrue(kwargs["include_external"])

    def test_injected_scorer_is_passed_through(self):
        sentinel = object()
        searcher = FakeSearcher()
        seen = {}

        def rerank(result, **kw):
            seen.update(kw)
            return _fake_rerank(result, **kw)

        with patch("src.retrieval.pipeline.rerank_results", side_effect=rerank):
            run_retrieval(
                "测试查询", searcher=searcher, config=_config(),
                role="护理部主任", scorer=sentinel,
            )
        self.assertIs(seen["scorer"], sentinel)


class TestScorerCache(unittest.TestCase):
    def test_scorer_is_constructed_only_once(self):
        sentinel = object()
        with patch("src.retrieval.pipeline._SCORER", None):
            with patch(
                "src.retrieval.pipeline.LocalCrossEncoder",
                return_value=sentinel,
            ) as constructor:
                first = default_scorer()
                second = default_scorer()
        self.assertIs(first, sentinel)
        self.assertIs(second, first)
        self.assertEqual(constructor.call_count, 1)


if __name__ == "__main__":
    unittest.main()
