"""步骤 10 验收测试：Prompt 工程与数据出口硬校验。

全部使用桩数据（stub），不加载 FAISS 索引、不加载任何模型、
不发起网络请求、不产生任何 API 费用。
"""

import tempfile
import unittest
from datetime import date
from pathlib import Path

from src.config_loader import load_config
from src.generation.prompt_builder import (
    DEFAULT_FORBIDDEN_PATTERNS,
    DISCLAIMER_TEXT,
    OUTPUT_SCHEMA,
    PROMPT_VERSION,
    _demo_result,
    build_context,
    build_prompt,
    check_outbound,
    enrich_results,
    load_ledger_review_dates,
    render_prompt,
)

TODAY = date(2026, 12, 9)
KNOWN = {"D-0088-C001", "D-0088-C002"}


def _item(**overrides):
    base = {
        "chunk_id": "D-0088-C001",
        "doc_id": "D-0088",
        "family_id": "FAM-0012",
        "title": "压疮预防与护理制度",
        "version_label": "2025修订版",
        "status": "现行",
        "source": "本院",
        "doc_type": "制度",
        "issue_date": "2025-06-15",
        "review_date": "2026-11-01",
        "source_refs": ["D-0088#p3"],
        "text": "第三条 评估要求：Braden 评分 ≤ 12 分列为高危，每班复评并记录。",
        "rrf_score": 0.0328,
    }
    base.update(overrides)
    return base


def _cfg(**overrides):
    gen = {
        "prompt_file": "config/prompts/answer_v1.txt",
        "max_context_chars": 6000,
        "review_period_days": 90,
        "require_known_chunks": True,
        "allowed_statuses": ["现行", "废止", "外院参考", "试行"],
        "forbidden_patterns": list(DEFAULT_FORBIDDEN_PATTERNS),
    }
    gen.update(overrides)
    return {"generation": gen}


def _search(items=None, **overrides):
    result = {
        "query": "高危患者的评分阈值",
        "refused": False,
        "reranked": True,
        "max_similarity": 0.72,
        "threshold": 0.5,
        "filters": {},
        "stats": {"after_dedupe": 2},
        "results": items if items is not None else [_item()],
    }
    result.update(overrides)
    return result


class TestContract(unittest.TestCase):
    def test_output_schema_requires_core_fields(self):
        self.assertIn("answer_markdown", OUTPUT_SCHEMA["required"])
        self.assertIn("claims", OUTPUT_SCHEMA["required"])
        self.assertIn("disclaimer", OUTPUT_SCHEMA["required"])
        claim = OUTPUT_SCHEMA["properties"]["claims"]["items"]
        for field in ("claim", "source_id", "quote", "is_inference"):
            self.assertIn(field, claim["required"])

    def test_quote_and_source_id_are_described_for_program_check(self):
        props = OUTPUT_SCHEMA["properties"]["claims"]["items"]["properties"]
        self.assertIn("chunk_id", props["source_id"]["description"])
        self.assertIn("连续子串", props["quote"]["description"])

    def test_prompt_template_is_external_file(self):
        path = Path(__file__).resolve().parents[1] / "config/prompts/answer_v1.txt"
        self.assertTrue(path.is_file())
        text = path.read_text(encoding="utf-8")
        for key in ("{{QUERY}}", "{{CONTEXT}}", "{{OUTPUT_SCHEMA}}", "{{EXTRA_NOTES}}"):
            self.assertIn(key, text)
        self.assertIn(DISCLAIMER_TEXT, text)

    def test_template_states_all_hard_rules(self):
        path = Path(__file__).resolve().parents[1] / "config/prompts/answer_v1.txt"
        text = path.read_text(encoding="utf-8")
        for phrase in ("禁止使用你自己的通用医学知识", "并列呈现", "非原文直接表述",
                       "资料库中未找到相关规定", "非医嘱"):
            self.assertIn(phrase, text)

    def test_real_config_points_to_external_template(self):
        cfg = load_config()
        gen = cfg["generation"]
        self.assertTrue(gen["prompt_file"].startswith("config/prompts/"))
        self.assertEqual(gen["prompt_version"], PROMPT_VERSION)
        self.assertTrue(gen["require_known_chunks"])
        self.assertEqual(gen["review_period_days"], 90)


class TestOutbound(unittest.TestCase):
    def test_clean_items_pass(self):
        outcome = check_outbound(
            "高危患者的评分阈值", [_item()], config=_cfg(), known_chunk_ids=KNOWN
        )
        self.assertEqual(outcome["checked_items"], 1)
        self.assertEqual(outcome["checked_patterns"], len(DEFAULT_FORBIDDEN_PATTERNS))

    def test_float_scores_are_not_mistaken_for_id_card(self):
        scored = _item(
            rrf_score=1.0 / 60 + 1.0 / 61,
            vector_score=0.7071067690849304,
            rerank_score=-11.234567890123,
        )
        outcome = check_outbound(
            "高危患者的评分阈值", [scored], config=_cfg(), known_chunk_ids=KNOWN
        )
        self.assertEqual(outcome["checked_items"], 1)

    def test_id_card_in_chunk_text_is_still_blocked(self):
        bad = _item(text="记录人证件 110101199001011234，每班复评。")
        with self.assertRaisesRegex(ValueError, "已拦截上云"):
            check_outbound("问题", [bad], config=_cfg(), known_chunk_ids=KNOWN)

    def test_real_config_patterns_match_code_defaults(self):
        configured = load_config()["generation"]["forbidden_patterns"]
        self.assertEqual(configured, list(DEFAULT_FORBIDDEN_PATTERNS))

    def test_query_with_inpatient_no_is_blocked(self):
        with self.assertRaisesRegex(ValueError, "用户问题"):
            check_outbound(
                "住院号：12345678 的患者怎么评估",
                [_item()], config=_cfg(), known_chunk_ids=KNOWN,
            )

    def test_query_with_id_card_is_blocked(self):
        with self.assertRaises(ValueError):
            check_outbound(
                "身份证 110101199001011234 对应制度",
                [_item()], config=_cfg(), known_chunk_ids=KNOWN,
            )

    def test_chunk_with_patient_path_is_blocked(self):
        bad = _item(source="data/patient/压疮表.xlsx")
        with self.assertRaisesRegex(ValueError, "禁送模式"):
            check_outbound("问题", [bad], config=_cfg(), known_chunk_ids=KNOWN)

    def test_chunk_with_phone_is_blocked(self):
        bad = _item(text="联系人电话 13812345678，每班复评并记录。")
        with self.assertRaisesRegex(ValueError, "禁送模式"):
            check_outbound("问题", [bad], config=_cfg(), known_chunk_ids=KNOWN)

    def test_unknown_chunk_id_is_blocked(self):
        bad = _item(chunk_id="D-9999-C999")
        with self.assertRaisesRegex(ValueError, "凭空构造"):
            check_outbound("问题", [bad], config=_cfg(), known_chunk_ids=KNOWN)

    def test_bad_doc_id_is_blocked(self):
        bad = _item(doc_id="PATIENT-001")
        with self.assertRaisesRegex(ValueError, "不是制度文档编号"):
            check_outbound("问题", [bad], config=_cfg(), known_chunk_ids=KNOWN)

    def test_bad_status_is_blocked(self):
        bad = _item(status="已删除")
        with self.assertRaisesRegex(ValueError, "不在允许集合"):
            check_outbound("问题", [bad], config=_cfg(), known_chunk_ids=KNOWN)

    def test_missing_source_refs_is_blocked(self):
        bad = _item(source_refs=[])
        with self.assertRaisesRegex(ValueError, "L3 溯源"):
            check_outbound("问题", [bad], config=_cfg(), known_chunk_ids=KNOWN)

    def test_empty_text_is_blocked(self):
        bad = _item(text="   ")
        with self.assertRaisesRegex(ValueError, "正文为空"):
            check_outbound("问题", [bad], config=_cfg(), known_chunk_ids=KNOWN)

    def test_missing_field_is_blocked(self):
        bad = _item()
        del bad["issue_date"]
        with self.assertRaisesRegex(ValueError, "缺少字段"):
            check_outbound("问题", [bad], config=_cfg(), known_chunk_ids=KNOWN)

    def test_require_known_can_be_disabled(self):
        bad = _item(chunk_id="D-9999-C999")
        outcome = check_outbound(
            "问题", [bad],
            config=_cfg(require_known_chunks=False), known_chunk_ids=None,
        )
        self.assertFalse(outcome["known_chunks_required"])

    def test_custom_forbidden_pattern_takes_effect(self):
        outcome = check_outbound(
            "问题", [_item()],
            config=_cfg(forbidden_patterns=[r"绝不存在的词XYZ"]),
            known_chunk_ids=KNOWN,
        )
        self.assertEqual(outcome["checked_patterns"], 1)

    def test_empty_query_is_blocked(self):
        with self.assertRaisesRegex(ValueError, "查询不能为空"):
            check_outbound("  ", [_item()], config=_cfg(), known_chunk_ids=KNOWN)


class TestContext(unittest.TestCase):
    def test_numbering_and_metadata_fields(self):
        result = build_context(
            [_item(), _item(chunk_id="D-0088-C002")],
            config=_cfg(), today=TODAY,
        )
        self.assertEqual([i["index"] for i in result["items"]], [1, 2])
        first = result["items"][0]
        for field in ("chunk_id", "doc_id", "title", "version_label", "status",
                      "source", "issue_date", "review_date", "source_refs", "text"):
            self.assertIn(field, first)
        self.assertIn("[1] chunk_id=D-0088-C001", result["context_text"])
        self.assertIn("[2] chunk_id=D-0088-C002", result["context_text"])

    def test_l3_source_refs_preserved_in_context(self):
        result = build_context([_item()], config=_cfg(), today=TODAY)
        self.assertIn("D-0088#p3", result["context_text"])
        self.assertEqual(result["items"][0]["source_refs"], ["D-0088#p3"])

    def test_stale_when_review_date_old(self):
        result = build_context(
            [_item(review_date="2026-01-01")], config=_cfg(), today=TODAY
        )
        self.assertTrue(result["items"][0]["stale"])
        self.assertIn("可能已滞后", result["items"][0]["stale_notice"])
        self.assertEqual(result["stats"]["stale_items"], 1)

    def test_stale_when_review_date_missing(self):
        result = build_context(
            [_item(review_date="")], config=_cfg(), today=TODAY
        )
        self.assertTrue(result["items"][0]["stale"])
        self.assertIn("未登记", result["items"][0]["stale_notice"])

    def test_stale_when_review_date_unparsable(self):
        result = build_context(
            [_item(review_date="2026/13/01")], config=_cfg(), today=TODAY
        )
        self.assertTrue(result["items"][0]["stale"])

    def test_not_stale_when_fresh(self):
        result = build_context(
            [_item(review_date="2026-11-01")], config=_cfg(), today=TODAY
        )
        self.assertFalse(result["items"][0]["stale"])
        self.assertEqual(result["flags"], [])

    def test_future_review_date_is_flagged(self):
        result = build_context(
            [_item(review_date="2027-01-01")], config=_cfg(), today=TODAY
        )
        self.assertTrue(result["items"][0]["stale"])

    def test_budget_drops_whole_item_not_half_sentence(self):
        long_text = "甲" * 400
        result = build_context(
            [_item(), _item(chunk_id="D-0088-C002", text=long_text)],
            config=_cfg(max_context_chars=350), today=TODAY,
        )
        self.assertEqual(len(result["items"]), 1)
        self.assertEqual(result["stats"]["dropped_for_budget"], 1)
        self.assertNotIn("甲", result["context_text"])
        self.assertIn("[1]", result["context_text"])

    def test_empty_context_raises(self):
        with self.assertRaisesRegex(ValueError, "禁止生成空上下文"):
            build_context([_item()], config=_cfg(max_context_chars=10), today=TODAY)

    def test_multi_version_family_is_flagged(self):
        result = build_context(
            [_item(), _item(chunk_id="D-0088-C002", doc_id="D-0031",
                            status="废止", version_label="2023版")],
            config=_cfg(), today=TODAY,
        )
        self.assertEqual(result["stats"]["multi_version_families"], 1)
        self.assertTrue(any("并列呈现" in flag for flag in result["flags"]))


class TestRender(unittest.TestCase):
    def test_prompt_contains_query_schema_context_and_disclaimer(self):
        prompt = render_prompt(
            "高危患者的评分阈值", "[1] 测试上下文", config=_cfg(),
            extra_notes="无额外提示。",
        )
        self.assertIn("高危患者的评分阈值", prompt)
        self.assertIn("[1] 测试上下文", prompt)
        self.assertIn('"quote"', prompt)
        self.assertIn(DISCLAIMER_TEXT, prompt)
        self.assertIn("无额外提示。", prompt)

    def test_json_braces_do_not_break_rendering(self):
        prompt = render_prompt("问题", "上下文", config=_cfg())
        self.assertIn('"type": "object"', prompt)
        self.assertNotIn("{{QUERY}}", prompt)
        self.assertNotIn("{{OUTPUT_SCHEMA}}", prompt)

    def test_missing_placeholder_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.txt"
            path.write_text(
                DISCLAIMER_TEXT + "\n{{QUERY}}\n{{CONTEXT}}\n{{OUTPUT_SCHEMA}}",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "缺少占位符"):
                render_prompt("问题", "上下文", config=_cfg(prompt_file=str(path)))

    def test_template_without_disclaimer_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.txt"
            path.write_text(
                "{{QUERY}}\n{{CONTEXT}}\n{{OUTPUT_SCHEMA}}\n{{EXTRA_NOTES}}",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "免责声明"):
                render_prompt("问题", "上下文", config=_cfg(prompt_file=str(path)))

    def test_missing_template_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            render_prompt("问题", "上下文",
                          config=_cfg(prompt_file="config/prompts/not_exist.txt"))


class TestBuildPrompt(unittest.TestCase):
    def test_refusal_skips_llm_and_outbound(self):
        refused = _search(
            refused=True, reason="相似度低于阈值，资料库中未找到相关规定",
            results=[], max_similarity=0.39,
        )
        result = build_prompt(
            refused, config=_cfg(), known_chunk_ids=KNOWN, enrich=False
        )
        self.assertTrue(result["refused"])
        self.assertFalse(result["should_call_llm"])
        self.assertIsNone(result["prompt"])
        self.assertIn("资料库中未找到相关规定", result["refusal_text"])
        self.assertIn(DISCLAIMER_TEXT, result["refusal_text"])
        self.assertIn("0.39", result["refusal_text"])
        # reason 已含固定句，外层不得重复拼接（否则输出两遍）
        self.assertEqual(
            result["refusal_text"].count("资料库中未找到相关规定"), 1
        )

    def test_refusal_lists_closest_items(self):
        refused = _search(refused=True, reason="证据不足",
                          results=[_item()], max_similarity=0.4)
        result = build_prompt(
            refused, config=_cfg(), known_chunk_ids=KNOWN, enrich=False
        )
        self.assertIn("[1] D-0088-C001", result["refusal_text"])

    def test_normal_returns_prompt_and_context(self):
        result = build_prompt(
            _search(), config=_cfg(), known_chunk_ids=KNOWN,
            today=TODAY, enrich=False,
        )
        self.assertFalse(result["refused"])
        self.assertTrue(result["should_call_llm"])
        self.assertIn("高危患者的评分阈值", result["prompt"])
        self.assertEqual(result["prompt_version"], PROMPT_VERSION)
        self.assertEqual(len(result["context_items"]), 1)
        self.assertTrue(result["stats"]["reranked"])
        self.assertGreater(result["stats"]["prompt_chars"], 0)

    def test_empty_results_without_refusal_raises(self):
        with self.assertRaisesRegex(ValueError, "禁止静默通过"):
            build_prompt(
                _search(results=[]), config=_cfg(),
                known_chunk_ids=KNOWN, enrich=False,
            )

    def test_outbound_violation_blocks_prompt_build(self):
        bad = _item(text="患者住院号：12345678，每班复评。")
        with self.assertRaisesRegex(ValueError, "已拦截上云"):
            build_prompt(
                _search(items=[bad]), config=_cfg(),
                known_chunk_ids=KNOWN, enrich=False,
            )

    def test_demo_end_to_end_without_network(self):
        result = build_prompt(
            _demo_result(), config=_cfg(),
            known_chunk_ids={"D-0088-C007"}, enrich=False,
        )
        self.assertTrue(result["should_call_llm"])
        self.assertIn("≤ 12 分", result["prompt"])
        self.assertIn("D-0088#t0-r2", result["prompt"])
        self.assertEqual(result["stats"]["context_items"], 1)

    def test_missing_query_raises(self):
        with self.assertRaisesRegex(ValueError, "缺少 query"):
            build_prompt({"results": [_item()]}, config=_cfg(), enrich=False)


class TestEnrich(unittest.TestCase):
    """步骤 8/9 的 results 缺 issue_date / review_date，生成层负责收口补齐。"""

    def setUp(self):
        self.chunks = {
            "D-0088-C001": {
                "chunk_id": "D-0088-C001",
                "doc_id": "D-0088",
                "family_id": "FAM-0012",
                "title": "压疮预防与护理制度",
                "doc_no": "护理部发〔2025〕21号",
                "version_label": "2025修订版",
                "status": "现行",
                "source": "本院",
                "doc_type": "制度",
                "visible_roles": "全部",
                "issue_date": "2025-06-15",
                "source_refs": ["D-0088#p3"],
                "text": "第三条 评估要求：每班复评并记录。",
            }
        }
        self.ledger = {"D-0088": "2026-10-01"}

    def test_missing_issue_date_and_review_date_are_filled(self):
        raw = {"chunk_id": "D-0088-C001", "rrf_score": 0.03, "rerank_score": 2.1}
        item = enrich_results(
            [raw], chunks_by_id=self.chunks, ledger_by_doc=self.ledger
        )[0]
        self.assertEqual(item["issue_date"], "2025-06-15")
        self.assertEqual(item["review_date"], "2026-10-01")
        self.assertEqual(item["title"], "压疮预防与护理制度")
        self.assertEqual(item["source_refs"], ["D-0088#p3"])
        self.assertEqual(item["rrf_score"], 0.03)

    def test_existing_fields_are_not_overwritten(self):
        raw = _item(issue_date="1999-01-01", review_date="2026-12-01")
        item = enrich_results(
            [raw], chunks_by_id=self.chunks, ledger_by_doc=self.ledger
        )[0]
        self.assertEqual(item["issue_date"], "1999-01-01")
        self.assertEqual(item["review_date"], "2026-12-01")

    def test_unknown_chunk_id_raises(self):
        with self.assertRaisesRegex(ValueError, "无法补全元数据"):
            enrich_results(
                [{"chunk_id": "D-9999-C999"}],
                chunks_by_id=self.chunks, ledger_by_doc=self.ledger,
            )

    def test_missing_ledger_entry_yields_empty_review_date(self):
        item = enrich_results(
            [{"chunk_id": "D-0088-C001", "doc_id": "D-9999"}],
            chunks_by_id=self.chunks, ledger_by_doc=self.ledger,
        )[0]
        self.assertEqual(item["review_date"], "")

    def test_real_ledger_is_readable_with_bom(self):
        """步骤 18：真实台账已换成 DVT 2 行。断言 BOM 可读且含当前登记文档。"""
        dates = load_ledger_review_dates()
        self.assertIn("D-0402", dates)
        self.assertEqual(dates["D-0402"], "2026-12-10")

    def test_build_prompt_enrich_true_uses_real_chunk_metadata(self):
        raw = {"chunk_id": "D-0088-C001", "rrf_score": 0.03}
        result = build_prompt(
            _search(items=[raw]), config=_cfg(),
            chunks_by_id=self.chunks, ledger_by_doc=self.ledger,
            today=TODAY,
        )
        self.assertTrue(result["should_call_llm"])
        self.assertIn("2025-06-15", result["prompt"])
        self.assertEqual(result["context_items"][0]["review_date"], "2026-10-01")
        self.assertFalse(result["context_items"][0]["stale"])


if __name__ == "__main__":
    unittest.main()
