"""步骤 3 验收测试：验证题目契约与评测统计逻辑。"""

import unittest

from src.config_loader import PROJECT_ROOT
from tests.eval import (
    build_stub_results,
    evaluate,
    load_questions,
    validate_questions,
)


class TestQuestionContract(unittest.TestCase):
    def setUp(self):
        self.data = load_questions()

    def test_contract_valid(self):
        self.assertEqual(validate_questions(self.data), [])

    def test_question_count(self):
        """批次2追加19题净增（+20 - 删除失效的旧45题）：50 → 69。"""
        self.assertEqual(len(self.data["questions"]), 69)

    def test_ids_are_1_to_69(self):
        ids = sorted(q["id"] for q in self.data["questions"])
        self.assertEqual(ids, list(range(1, 70)))

    def test_tracks_are_split_30_and_39(self):
        """30 题通路 A + 39 题通路 B（31-49 DVT + 50-69 批次2）。"""
        counts = {}
        for q in self.data["questions"]:
            counts[q["track"]] = counts.get(q["track"], 0) + 1
        self.assertEqual(counts, {"patient_data": 30, "document_rag": 39})
        doc = self.data["tracks"]["document_rag"]
        self.assertEqual(doc["status"], "active")

    def test_document_rag_questions_have_ids_31_to_69(self):
        ids = sorted(
            q["id"] for q in self.data["questions"]
            if q["track"] == "document_rag"
        )
        self.assertEqual(ids, list(range(31, 70)))

    def test_document_rag_quota_matches_plan(self):
        """配额按两批分别核对：31-49 为 DVT 首批（原库外绩效题已删），50-69 为批次2。"""
        dvt = {}
        batch2 = {}
        for q in self.data["questions"]:
            if q["track"] != "document_rag":
                continue
            target = dvt if q["id"] <= 49 else batch2
            target[q["category"]] = target.get(q["category"], 0) + 1
        self.assertEqual(
            dvt,
            {"semantic": 6, "exact": 5, "conflict": 3, "no_answer": 3, "outdated": 2},
        )
        self.assertEqual(batch2, {"semantic": 12, "exact": 3, "no_answer": 5})

    def test_document_rag_questions_marked_as_real_dvt(self):
        """制度题已基于真实文档重写，答案逐条核对原文。
        仍禁止伪造标准答案——精确题的答案必须能在 chunk 原文中找到。"""
        self.assertIn("真实", self.data["meta"]["description"])
        for q in self.data["questions"]:
            if q["track"] != "document_rag":
                continue
            self.assertTrue(q["answer_verified"])
            # 语义型/冲突型/无答案型不给固定答案；精确型才给
            if q["category"] in ("semantic", "conflict", "no_answer", "outdated"):
                # 批次1（<=49）的这些题型不给固定答案；批次2语义型用关键词自动判分
                if q["id"] <= 49:
                    self.assertIsNone(q["expected_answer"])
                    self.assertEqual(q["answer_keywords"], [])

    def test_document_rag_eval_options_are_well_formed(self):
        """检索开关只允许白名单键，避免题目配置悄悄绕过安全边界。"""
        allowed = {"include_history", "include_external", "role", "top_k"}
        for q in self.data["questions"]:
            opts = q.get("eval_options") or {}
            self.assertTrue(set(opts).issubset(allowed))
            for key in ("include_history", "include_external"):
                if key in opts:
                    self.assertIsInstance(opts[key], bool)

    def test_antihallucination_fields_present(self):
        """反幻觉字段必须在每题存在且为布尔。"""
        for q in self.data["questions"]:
            self.assertIsInstance(q["should_refuse"], bool)
            self.assertIsInstance(q["expected_conflict"], bool)

    def test_refusal_questions_count(self):
        refusing = [q for q in self.data["questions"] if q["should_refuse"]]
        self.assertGreaterEqual(len(refusing), 6)

    def test_q10_revised_to_unique_answer(self):
        """题干已限定事件编号，标准答案恢复唯一且可自动判分。"""
        q10 = next(q for q in self.data["questions"] if q["id"] == 10)
        self.assertIn("17747", q10["question"])
        self.assertEqual(q10["expected_answer"], "2 期")
        self.assertEqual(q10["flags"], [])
        self.assertFalse(q10["needs_review"])

    def test_q5_q6_reclassified_as_data_quality(self):
        for qid in (5, 6):
            q = next(x for x in self.data["questions"] if x["id"] == qid)
            self.assertEqual(q["category"], "data_quality")
            self.assertEqual(q["expected_behavior"], "report_missing")
            self.assertEqual(q["flags"], [])
            self.assertFalse(q["needs_review"])

    def test_category_counts(self):
        """分类计数按轨统计；制度轨另有配额测试，不混入通路 A 的计数。"""
        counts = {}
        for q in self.data["questions"]:
            if q["track"] != "patient_data":
                continue
            counts[q["category"]] = counts.get(q["category"], 0) + 1
        self.assertEqual(counts["semantic"], 6)
        self.assertEqual(counts["exact"], 10)
        self.assertEqual(counts["no_answer"], 6)
        self.assertEqual(counts["data_quality"], 8)

    def test_four_review_questions_verified(self):
        """11/13/18/26 题答案已用真实数据只读核对补全。"""
        for qid in (11, 13, 18, 26):
            q = next(x for x in self.data["questions"] if x["id"] == qid)
            self.assertTrue(q["answer_verified"], f"题 {qid} 未标记已核对")
            self.assertNotIn("需核对", q["expected_answer"])


class TestEvaluationLogic(unittest.TestCase):
    def setUp(self):
        self.data = load_questions()

    def test_stub_perfect_score(self):
        """桩数据构造完美回答 → 所有指标应为 1.0，证明算分逻辑无误。"""
        stub = build_stub_results(self.data)
        report = evaluate(self.data, stub)
        a = report["by_track"]["patient_data"]
        for key in (
            "retrieval_hit_rate", "refusal_accuracy",
            "correct_non_refusal_rate", "missing_detection_rate",
            "answer_keyword_coverage",
        ):
            self.assertEqual(a[key], 1.0, f"{key} 应为 1.0")

    def test_no_document_rag_results_noted(self):
        """只提供通路 A 结果时，通路 B 应缺席并给出说明。"""
        stub = [
            r for r in build_stub_results(self.data)
            if r["question_id"] <= 30
        ]
        report = evaluate(self.data, stub)
        self.assertNotIn("document_rag", report["by_track"])
        self.assertTrue(any("document_rag" in n for n in report["notes"]))

    def test_both_tracks_scored_separately(self):
        """桩完美回答下两轨都应得 1.0，且互不污染分母。"""
        report = evaluate(self.data, build_stub_results(self.data))
        self.assertIn("patient_data", report["by_track"])
        self.assertIn("document_rag", report["by_track"])
        for track in ("patient_data", "document_rag"):
            self.assertEqual(
                report["by_track"][track]["correct_non_refusal_rate"], 1.0
            )

    def test_all_wrong_refusal_drops_to_zero(self):
        """把所有应拒答题改成 answered → 无答案识别率应降到 0。"""
        stub = build_stub_results(self.data)
        for r in stub:
            if r["behavior"] == "refuse":
                r["behavior"] = "answer_with_source"
        report = evaluate(self.data, stub)
        self.assertEqual(report["by_track"]["patient_data"]["refusal_accuracy"], 0.0)

    def test_over_refusal_detected(self):
        """所有不该拒答的题都拒答 → 正确非拒答率应降到 0。"""
        stub = build_stub_results(self.data)
        for r in stub:
            q = next(x for x in self.data["questions"] if x["id"] == r["question_id"])
            if not q["should_refuse"]:
                r["behavior"] = "refuse"
        report = evaluate(self.data, stub)
        self.assertEqual(report["by_track"]["patient_data"]["correct_non_refusal_rate"], 0.0)

    def test_missing_result_skips_question(self):
        """结果缺题时统计分母应相应减少，不报错、不补 0 分。"""
        stub = build_stub_results(self.data)[:10]
        report = evaluate(self.data, stub)
        counts = report["by_track"]["patient_data"]["sample_counts"]
        self.assertLess(counts["retrieval_hit"], 30)

    def test_empty_group_returns_none_not_zero(self):
        """无样本的指标返回 None，避免把'没测'误读成'得 0 分'。"""
        stub = build_stub_results(self.data)
        report = evaluate(self.data, stub)
        self.assertIsNone(
            report["by_track"]["patient_data"]["conflict_presentation_rate"]
        )


class TestContractValidation(unittest.TestCase):
    def test_detects_duplicate_id(self):
        data = load_questions()
        data["questions"].append(dict(data["questions"][0]))
        self.assertTrue(any("重复" in e for e in validate_questions(data)))

    def test_detects_bad_behavior(self):
        data = load_questions()
        data["questions"][0]["expected_behavior"] = "invalid"
        self.assertTrue(any("behavior 非法" in e for e in validate_questions(data)))

    def test_detects_refusal_inconsistency(self):
        data = load_questions()
        data["questions"][0]["should_refuse"] = True
        self.assertTrue(any("should_refuse" in e for e in validate_questions(data)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
