"""步骤 17 验收测试：复合拒答判据（纯函数，零索引、零模型、零联网）。"""

import unittest

from src.config_loader import load_config
from src.generation.prompt_builder import build_prompt
from src.retrieval.refusal import DEFAULT_REFUSAL_CONFIG, evaluate_refusal

CFG = {
    "enabled": True,
    "high_similarity": 0.59,
    "low_similarity": 0.35,
    "bm25_min_score": 3.0,
    "bm25_min_hits": 4,
}


def _hits(count: int, top_score: float):
    return [(f"C{i:03d}", top_score - i * 0.01, i + 1) for i in range(count)]


class TestCompositeRefusal(unittest.TestCase):
    def test_high_similarity_zone_passes_without_keyword_evidence(self):
        result = evaluate_refusal(0.75, 0.5, [], CFG)
        self.assertFalse(result["refuse"])
        self.assertEqual(result["zone"], "high")

    def test_exactly_at_high_boundary_passes(self):
        self.assertFalse(
            evaluate_refusal(0.59, 0.5, [], CFG)["refuse"]
        )

    def test_low_zone_refuses_without_touching_bm25(self):
        result = evaluate_refusal(0.257, 0.5, _hits(10, 9.0), CFG)
        self.assertTrue(result["refuse"])
        self.assertEqual(result["zone"], "low")
        self.assertIn("相似度低于阈值", result["reason"])

    def test_exactly_at_low_boundary_enters_middle_zone(self):
        # 0.35 不小于 low，进入中间带；此处给出强证据应放行
        result = evaluate_refusal(0.35, 0.5, _hits(6, 5.0), CFG)
        self.assertFalse(result["refuse"])
        self.assertEqual(result["zone"], "keyword_rescue")

    def test_middle_zone_refuses_when_keyword_evidence_weak(self):
        result = evaluate_refusal(0.5102, 0.5, _hits(4, 2.513), CFG)
        self.assertTrue(result["refuse"])
        self.assertEqual(result["zone"], "weak")
        self.assertFalse(result["signals"]["keyword_evidence_strong"])

    def test_middle_zone_rescued_by_strong_bm25_evidence(self):
        result = evaluate_refusal(0.4683, 0.5, _hits(10, 4.5), CFG)
        self.assertFalse(result["refuse"])
        self.assertEqual(result["zone"], "keyword_rescue")

    def test_bm25_hit_count_below_minimum_is_not_strong(self):
        result = evaluate_refusal(0.55, 0.5, _hits(3, 9.0), CFG)
        self.assertTrue(result["refuse"])
        self.assertFalse(result["signals"]["keyword_evidence_strong"])

    def test_bm25_top_score_below_minimum_is_not_strong(self):
        result = evaluate_refusal(0.55, 0.5, _hits(10, 2.9), CFG)
        self.assertTrue(result["refuse"])

    def test_empty_bm25_hits_refuses_middle_zone(self):
        result = evaluate_refusal(0.55, 0.5, [], CFG)
        self.assertTrue(result["refuse"])
        self.assertEqual(result["signals"]["bm25_max"], 0.0)
        self.assertEqual(result["signals"]["bm25_hits"], 0)

    def test_explicit_higher_scalar_threshold_falls_back_to_scalar(self):
        """配置方显式把阈值调到 1.5 时，不给关键词申诉机会。"""
        result = evaluate_refusal(0.95, 1.5, _hits(10, 9.0), CFG)
        self.assertTrue(result["refuse"])
        self.assertEqual(result["zone"], "scalar_explicit")
        self.assertEqual(result["signals"]["judge"], "scalar_explicit")
        passed = evaluate_refusal(1.8, 1.5, [], CFG)
        self.assertFalse(passed["refuse"])

    def test_signals_are_complete_and_auditable(self):
        signals = evaluate_refusal(0.55, 0.5, _hits(5, 4.0), CFG)["signals"]
        for key in (
            "max_similarity", "scalar_threshold", "high_similarity",
            "low_similarity", "bm25_max", "bm25_hits",
            "bm25_min_score", "bm25_min_hits",
            "keyword_evidence_strong", "judge",
        ):
            self.assertIn(key, signals)

    def test_reason_present_only_when_refusing(self):
        self.assertIsNotNone(evaluate_refusal(0.4, 0.5, [], CFG)["reason"])
        self.assertIsNone(evaluate_refusal(0.8, 0.5, [], CFG)["reason"])

    def test_real_config_bm25_threshold_calibrated_on_dvt(self):
        """步骤 18：真实 DVT 语料重标定后的 BM25 门槛，防止回退到过松的旧值。"""
        refusal = load_config()["retrieval"]["refusal"]
        self.assertEqual(refusal["bm25_min_score"], 7.0)
        self.assertEqual(refusal["bm25_min_hits"], 10)

    def test_default_config_keeps_composite_opt_in(self):
        """默认关闭，未显式启用的部署仍走步骤 8 的纯阈值逻辑。"""
        self.assertFalse(DEFAULT_REFUSAL_CONFIG["enabled"])

    def test_measured_distribution_from_step17_probe(self):
        """回放步骤 17 实测分布：合法查询放行、库外查询拒答。"""
        measured = [
            # (max_sim, bm25_max, bm25_hits, 是否应拒答, 说明)
            (0.6092, 1.769, 10, False, "病人刚住院多久要做压疮风险评估"),
            (0.7178, 7.897, 8, False, "Braden ≤ 12 分危险等级"),
            (0.7671, 6.052, 4, False, "院内压力性损伤几期以上上报"),
            (0.5102, 2.513, 4, True, "护理部绩效奖金怎么计算"),
            (0.5828, 2.917, 10, True, "静脉血栓的预防制度"),
            (0.5476, 2.599, 10, True, "化疗药物外渗的护理制度"),
            (0.4360, 1.199, 8, True, "护士的夜班排班表"),
            (0.4827, 1.199, 8, True, "医院停车场收费标准"),
            (0.2570, 0.0, 0, True, "今天食堂有什么菜"),
            (0.3345, 0.0, 0, True, "如何申请年假"),
        ]
        for sim, top, count, should_refuse, label in measured:
            hits = _hits(count, top) if count else []
            result = evaluate_refusal(sim, 0.5, hits, CFG)
            self.assertEqual(result["refuse"], should_refuse, label)


class TestRefusalWording(unittest.TestCase):
    """拒答文案不得输出数值上不成立的判断（复合判据下的真实缺陷）。"""

    @staticmethod
    def _bundle(max_sim: float, threshold: float, reason: str) -> dict:
        return build_prompt(
            {
                "query": "护理部绩效奖金怎么计算",
                "refused": True,
                "reason": reason,
                "max_similarity": max_sim,
                "threshold": threshold,
                "results": [],
                "stats": {},
            },
            enrich=False,
        )

    def test_middle_zone_refusal_does_not_claim_below_threshold(self):
        # 实测：max_sim 0.5086 > 阈值 0.5，旧文案却写「0.5086 低于阈值 0.5」
        bundle = self._bundle(
            0.5086,
            0.5,
            "相似度处于中间带且关键词命中偏弱，资料库中未找到相关规定",
        )
        text = bundle["refusal_text"]
        self.assertNotIn("低于阈值", text)
        self.assertIn("0.5086", text)
        self.assertIn("0.5", text)
        self.assertIn("非医嘱", text)
        self.assertFalse(bundle["should_call_llm"])
        self.assertIsNone(bundle["prompt"])

    def test_low_zone_refusal_wording_is_still_factual(self):
        bundle = self._bundle(0.257, 0.5, "相似度低于阈值且证据显著不足")
        self.assertIn("0.257", bundle["refusal_text"])
        self.assertNotIn("低于阈值 0.5", bundle["refusal_text"])


if __name__ == "__main__":
    unittest.main()
