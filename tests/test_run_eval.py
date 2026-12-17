"""步骤 16 验收测试：批量评测运行器。

全部注入假 searcher / 假 scorer，并替换检索下游函数；
不加载索引、不下载模型、不联网、不需要 API Key、零费用。
"""

import unittest
from contextlib import ExitStack
from datetime import date
from unittest.mock import patch

from src.generation.answer_generator import DISCLAIMER_TEXT
from tests.run_eval import (
    LIMITATIONS,
    EvidenceStub,
    _behavior,
    _rank_of,
    _ranking_stats,
    _sources,
    run_batch,
)


def _config():
    return {
        "retrieval": {"top_k": 5, "recall_k": 10},
        "llm": {"similarity_threshold": 0.5},
        "rerank": {"model": "fake-reranker"},
        "generation": {"review_period_days": 90},
    }


def _item(**overrides):
    base = {
        "chunk_id": "D-0088-C001",
        "doc_id": "D-0088",
        "family_id": "FAM-0012",
        "status": "现行",
        "source": "本院",
        "visible_roles": "全部",
        "source_refs": ["D-0088#p0"],
        "text": "第一条 目的\n为规范住院患者压力性损伤的预防与护理，制定本制度。",
    }
    return {**base, **overrides}


def _question(**overrides):
    base = {
        "id": 31,
        "track": "document_rag",
        "category": "exact",
        "question": "测试题",
        "expected_behavior": "answer_with_source",
        "expected_source": ["D-0088-C001"],
        "expected_answer": None,
        "answer_keywords": [],
        "should_refuse": False,
        "expected_conflict": False,
        "needs_review": False,
        "answer_verified": False,
    }
    return {**base, **overrides}


def _data(questions=None):
    patient = _question(
        id=1, track="patient_data", expected_source=["压疮分期"],
        category="semantic",
    )
    return {"questions": [patient] + (questions or [_question()])}


class FakeSearcher:
    def __init__(self, items=None, refused=False):
        self.items = items if items is not None else [_item()]
        self.refused = refused
        self.calls = []

    def search(self, query, **kwargs):
        self.calls.append((query, kwargs))
        if self.refused:
            return {
                "query": query, "refused": True, "reason": "相似度低于阈值",
                "max_similarity": 0.31, "threshold": 0.5, "results": [],
            }
        return {
            "query": query, "refused": False, "max_similarity": 0.72,
            "results": list(self.items),
        }


def _fake_build(result, **kwargs):
    if result.get("refused"):
        return {
            "query": result["query"], "refused": True,
            "context_items": [], "flags": [],
        }
    return {
        "query": result["query"], "refused": False,
        "context_items": list(result.get("results") or []), "flags": [],
    }


def _fake_build_with_flags(flags):
    def build(result, **kwargs):
        bundle = _fake_build(result, **kwargs)
        bundle["flags"] = list(flags)
        return bundle
    return build


def _fake_generate(bundle, **kwargs):
    return {
        "refused": False,
        "claims": [{"claim": "桩事实"}],
        "faithfulness": 1.0,
        "answer_markdown": "## 事实（原文依据）\n- 桩事实\n\n" + DISCLAIMER_TEXT,
    }


def _run(data=None, *, items=None, refused=False, run_generation=True,
         flags=None, rerank_side_effect=None):
    searcher = FakeSearcher(items=items, refused=refused)
    build = _fake_build_with_flags(flags or [])
    if rerank_side_effect is None:
        rerank_side_effect = lambda result, **kw: {**result, "reranked": True}
    with ExitStack() as stack:
        stack.enter_context(patch(
            "tests.run_eval.rerank_results", side_effect=rerank_side_effect
        ))
        stack.enter_context(patch("tests.run_eval.build_prompt", side_effect=build))
        stack.enter_context(patch(
            "tests.run_eval.generate_answer", side_effect=_fake_generate
        ))
        report = run_batch(
            data or _data(), searcher, scorer=object(), config=_config(),
            role="护理部主任", today=date(2026, 12, 9),
            run_generation=run_generation,
        )
    return report, searcher


class TestEvidenceStub(unittest.TestCase):
    def test_quote_is_continuous_substring_of_evidence_text(self):
        item = _item()
        stub = EvidenceStub([item])
        import json
        payload = json.loads(stub.generate("任意 prompt"))
        self.assertIn(payload["claims"][0]["quote"], item["text"])

    def test_payload_has_all_required_claim_fields(self):
        import json
        payload = json.loads(EvidenceStub([_item()]).generate("p"))
        claim = payload["claims"][0]
        for field in ("claim", "source_id", "quote", "is_inference"):
            self.assertIn(field, claim)
        self.assertEqual(claim["source_id"], "D-0088-C001")
        self.assertIs(claim["is_inference"], False)
        self.assertIn("conflicts", payload)

    def test_empty_items_rejected(self):
        with self.assertRaisesRegex(ValueError, "证据为空"):
            EvidenceStub([])

    def test_call_counter_increments(self):
        stub = EvidenceStub([_item()])
        stub.generate("a")
        stub.generate("b")
        self.assertEqual(stub.calls, 2)


class TestHelpers(unittest.TestCase):
    def test_sources_collects_all_identifier_kinds(self):
        found = set(_sources([_item()]))
        self.assertEqual(
            found,
            {"D-0088-C001", "D-0088", "FAM-0012", "D-0088#p0"},
        )

    def test_behavior_refuse_when_bundle_refused(self):
        self.assertEqual(_behavior({"refused": True}), "refuse")

    def test_behavior_present_conflict_when_flag_present(self):
        self.assertEqual(
            _behavior({"refused": False, "flags": ["请并列呈现，不做裁决"]}),
            "present_conflict",
        )

    def test_behavior_answer_with_source_by_default(self):
        self.assertEqual(_behavior({"refused": False, "flags": []}),
                         "answer_with_source")

    def test_rank_of_returns_first_match_position(self):
        q = _question(expected_source=["D-0088-C004"])
        self.assertEqual(
            _rank_of(q, ["D-0201-C001", "D-0088-C004", "D-0088-C004"]), 2
        )

    def test_rank_of_returns_none_when_not_found(self):
        q = _question(expected_source=["D-0088-C004"])
        self.assertIsNone(_rank_of(q, ["D-0201-C001"]))

    def test_rank_of_returns_none_when_no_expectation(self):
        self.assertIsNone(
            _rank_of(_question(expected_source=None), ["D-0088-C001"])
        )

    def test_ranking_stats_computes_top1_mrr_and_mean_rank(self):
        questions = [
            _question(id=31 + i, expected_source=["D-0088-C001"])
            for i in range(3)
        ]
        rows = [
            {"top_chunk_ids": ["D-0088-C001"]},
            {"top_chunk_ids": ["X", "D-0088-C001"]},
            {"top_chunk_ids": ["X"]},
        ]
        stats = _ranking_stats(questions, rows)
        self.assertEqual(stats["judged_questions"], 3)
        self.assertEqual(stats["hit_count"], 2)
        self.assertEqual(stats["mean_rank_of_hits"], 1.5)
        self.assertEqual(stats["mrr"], round((1 + 0.5 + 0) / 3, 4))


class TestRunBatch(unittest.TestCase):
    def test_scope_skips_patient_data_track(self):
        report, _ = _run()
        scope = report["scope"]
        self.assertEqual(scope["questions_total"], 2)
        self.assertEqual(scope["document_rag_executed"], 1)
        self.assertEqual(scope["patient_data_skipped"], 1)
        self.assertIn("不计分", scope["patient_data_skip_reason"])
        self.assertNotIn("patient_data", report["by_mode"]["with_rerank"]["by_track"])

    def test_report_is_labelled_simulated_baseline(self):
        report, _ = _run()
        self.assertIn("非正式基线", report["mode"])
        self.assertIn("模拟", report["mode"])
        self.assertGreaterEqual(len(report["limitations"]), 5)
        self.assertTrue(any("零真实云端调用" in x for x in report["limitations"]))

    def test_limitations_mention_topk_truncation(self):
        self.assertTrue(any("召回 10 条" in x for x in LIMITATIONS))

    def test_config_snapshot_has_no_secrets(self):
        import json
        report, _ = _run()
        snapshot = json.dumps(report["config_snapshot"], ensure_ascii=False)
        self.assertNotIn("api_key", snapshot.lower())
        self.assertEqual(report["config_snapshot"]["role"], "护理部主任")

    def test_searcher_uses_server_fixed_role(self):
        _, searcher = _run()
        self.assertEqual(searcher.calls[0][1]["role"], "护理部主任")

    def test_eval_options_are_forwarded(self):
        q = _question(eval_options={"include_history": True, "top_k": 8})
        _, searcher = _run(_data([q]))
        self.assertTrue(searcher.calls[0][1]["include_history"])
        # A 组召回 max(8, recall_k=10) 条后重排截到 8；B 组直接取 8 条
        self.assertEqual(searcher.calls[0][1]["top_k"], 10)
        self.assertEqual(searcher.calls[1][1]["top_k"], 8)

    def test_ab_candidate_counts_are_fair(self):
        """A 组宽召回 + 重排截断，B 组直接取 final_k，最终条数一致。"""
        _, searcher = _run()
        self.assertEqual(searcher.calls[0][1]["top_k"], 10)
        self.assertEqual(searcher.calls[1][1]["top_k"], 5)

    def test_unknown_eval_option_is_rejected(self):
        q = _question(eval_options={"bypass_filter": True})
        with self.assertRaisesRegex(ValueError, "未允许的检索开关"):
            _run(_data([q]))

    def test_rerank_called_only_in_with_rerank_mode(self):
        seen = []

        def fake_rerank(result, **kwargs):
            seen.append(kwargs.get("scorer"))
            return {**result, "reranked": True}

        _run(rerank_side_effect=fake_rerank)
        self.assertEqual(len(seen), 1, "只有 A 组应调用 Rerank")

    def test_both_modes_produce_reports(self):
        report, _ = _run()
        self.assertIn("with_rerank", report["by_mode"])
        self.assertIn("without_rerank", report["by_mode"])
        self.assertIn("document_rag", report["by_mode"]["with_rerank"]["by_track"])

    def test_rerank_ab_has_hit_and_ranking_metrics(self):
        report, _ = _run()
        ab = report["rerank_ab"]
        self.assertIn("delta", ab)
        self.assertIn("per_question", ab)
        self.assertIn("rank_with_rerank", ab["per_question"][0])
        ranking = report["ranking"]
        self.assertIn("mrr", ranking["with_rerank"])
        self.assertIn("delta_mrr", ranking)
        self.assertIn("improved_question_ids", ranking)

    def test_programmatic_checks_pass_on_clean_evidence(self):
        report, _ = _run()
        checks = report["programmatic_checks"]
        for name in ("no_deprecated", "no_external", "role_visible"):
            self.assertEqual(checks[name]["rate"], 1.0, name)

    def test_programmatic_checks_detect_deprecated_document(self):
        report, _ = _run(items=[_item(status="废止")])
        self.assertEqual(
            report["programmatic_checks"]["no_deprecated"]["failed_question_ids"],
            [31],
        )

    def test_programmatic_checks_detect_external_document(self):
        report, _ = _run(items=[_item(source="示例外院某三甲医院")])
        self.assertEqual(
            report["programmatic_checks"]["no_external"]["rate"], 0.0
        )

    def test_programmatic_checks_detect_role_violation(self):
        report, _ = _run(
            items=[_item(visible_roles="护理部主任;护理部干事")],
        )
        # 默认角色为护理部主任，改用临床护士才应判不通过
        self.assertEqual(report["programmatic_checks"]["role_visible"]["rate"], 1.0)
        data = _data([_question(eval_options={"role": "临床护士"})])
        report2, _ = _run(
            data, items=[_item(visible_roles="护理部主任;护理部干事")]
        )
        self.assertEqual(
            report2["programmatic_checks"]["role_visible"]["rate"], 0.0
        )

    def test_conflict_notice_check_matches_flags(self):
        q = _question(expected_conflict=True, expected_behavior="present_conflict")
        passed, _ = _run(
            _data([q]), flags=["同一制度族存在多份文档证据；请并列呈现，不做裁决"]
        )
        self.assertEqual(
            passed["programmatic_checks"]["conflict_notice"]["rate"], 1.0
        )
        failed, _ = _run(_data([q]), flags=[])
        self.assertEqual(
            failed["programmatic_checks"]["conflict_notice"]["rate"], 0.0
        )

    def test_no_stale_notice_check_detects_stale_flag(self):
        q = _question(checks=["no_stale_notice"])
        ok, _ = _run(_data([q]), flags=[])
        self.assertEqual(ok["programmatic_checks"]["no_stale_notice"]["rate"], 1.0)
        bad, _ = _run(_data([q]), flags=["该制度可能已滞后，建议核查最新版本"])
        self.assertEqual(
            bad["programmatic_checks"]["no_stale_notice"]["rate"], 0.0
        )

    def test_forbidden_doc_ids_check(self):
        q = _question(forbidden_doc_ids=["D-0301"])
        ok, _ = _run(_data([q]))
        self.assertEqual(
            ok["programmatic_checks"]["forbidden_doc_ids"]["rate"], 1.0
        )
        bad, _ = _run(_data([q]), items=[_item(doc_id="D-0301")])
        self.assertEqual(
            bad["programmatic_checks"]["forbidden_doc_ids"]["rate"], 0.0
        )

    def test_generation_probe_summary(self):
        report, _ = _run()
        gen = report["generation_probe"]
        self.assertEqual(gen["mode"], "evidence_stub_zero_cloud_call")
        self.assertEqual(gen["questions_probed"], 1)
        self.assertEqual(gen["citation_gate_passed"], 1)
        self.assertIn("不代表真实模型忠实度", gen["note"])

    def test_no_generation_flag_skips_probe(self):
        report, _ = _run(run_generation=False)
        self.assertEqual(report["generation_probe"]["questions_probed"], 0)
        self.assertIsNone(
            report["per_question_details"][0]["generation_probe"]
        )

    def test_refused_search_skips_generation_and_counts_as_refuse(self):
        report, _ = _run(refused=True)
        row = report["per_question_details"][0]
        self.assertEqual(row["behavior"], "refuse")
        self.assertIsNone(row["generation_probe"])
        self.assertEqual(report["generation_probe"]["questions_probed"], 0)


if __name__ == "__main__":
    unittest.main()
