"""步骤 14 验收测试：Word 导出与引用片段过滤。

全部在临时目录生成 .docx，不联网、不需要 API Key、不污染项目 output/。
"""

import json
import tempfile
import unittest
from pathlib import Path

from docx import Document

from src.config_loader import load_config
from src.generation.answer_generator import build_answer_markdown, validate_claims
from src.generation.llm_client import STUB_RESPONSE
from src.generation.prompt_builder import (
    DISCLAIMER_TEXT,
    _demo_result,
    build_prompt,
)
from src.generation.word_exporter import (
    EXPORT_VERSION,
    export_word,
    strip_citations,
)

KNOWN = {"D-0088-C007"}


def _sample_markdown(*, rejected=True, conflicts=None, extra=""):
    bundle = build_prompt(
        _demo_result(), known_chunk_ids=KNOWN, enrich=False
    )
    payload = json.loads(STUB_RESPONSE)
    kept, rejected_claims, _ = validate_claims(
        payload, bundle["context_items"]
    )
    text = build_answer_markdown(
        kept,
        conflicts or [],
        DISCLAIMER_TEXT,
        [{"reason": "疑似编造引用"}] if rejected else [],
        "测试问题",
    )
    return text + ("\n" + extra if extra else "")


class TestStripCitations(unittest.TestCase):
    def setUp(self):
        self.md = _sample_markdown()

    def test_removes_source_lines(self):
        clean, _ = strip_citations(self.md)
        self.assertNotIn("- 出处：", clean)
        self.assertNotIn("D-0088-C007", clean)

    def test_removes_basis_lines(self):
        clean, _ = strip_citations(self.md)
        self.assertNotIn("- 依据：", clean)

    def test_keeps_facts_and_inferences(self):
        clean, _ = strip_citations(self.md)
        self.assertIn("## 事实（原文依据）", clean)
        self.assertIn("## 归纳提示", clean)
        self.assertIn("Braden 评分 ≤ 12 分列为高危", clean)
        self.assertIn("重点核查环节", clean)

    def test_keeps_disclaimer(self):
        clean, _ = strip_citations(self.md)
        self.assertIn(DISCLAIMER_TEXT, clean)

    def test_removes_rejected_section(self):
        clean, _ = strip_citations(self.md)
        self.assertNotIn("## 未通过引用核验（已剔除）", clean)
        self.assertNotIn("疑似编造引用", clean)

    def test_keeps_conflicts_section(self):
        md = _sample_markdown(
            conflicts=["版本 A 与版本 B 表述不同，并列呈现"]
        )
        clean, _ = strip_citations(md)
        self.assertIn("## 并列冲突（不做裁决）", clean)
        self.assertIn("版本 A 与版本 B 表述不同", clean)

    def test_preserves_manually_added_text(self):
        md = _sample_markdown(extra="人工补充：请护士长复核后执行。")
        clean, _ = strip_citations(md)
        self.assertIn("人工补充：请护士长复核后执行。", clean)

    def test_does_not_delete_ordinary_bullet_lines(self):
        md = "## 事实\n\n- 这是一条普通列表项\n- 出处：解释性文字不是引用片段\n"
        clean, removed = strip_citations(md)
        self.assertIn("这是一条普通列表项", clean)
        self.assertEqual(removed, 1)

    def test_reports_removed_line_count(self):
        _, removed = strip_citations(self.md)
        self.assertGreaterEqual(removed, 2)

    def test_is_idempotent(self):
        once, _ = strip_citations(self.md)
        twice, removed = strip_citations(once)
        self.assertEqual(once, twice)
        self.assertEqual(removed, 0)

    def test_rejects_non_string(self):
        with self.assertRaises(ValueError):
            strip_citations(None)


class TestExportWord(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "out"
        self.audit = Path(self.tmp.name) / "audit.jsonl"
        self.md = _sample_markdown()

    def tearDown(self):
        self.tmp.cleanup()

    def _export(self, **kwargs):
        options = {
            "confirmed": True,
            "query": "测试问题",
            "output_dir": self.out,
            "audit_path": self.audit,
        }
        options.update(kwargs)
        markdown = options.pop("markdown", self.md)
        return export_word(markdown, **options)

    def test_confirmed_false_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "人工确认"):
            self._export(confirmed=False)

    def test_empty_markdown_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "导出内容为空"):
            self._export(markdown="  ")

    def test_creates_docx_file(self):
        result = self._export()
        self.assertTrue(Path(result["path"]).is_file())
        self.assertTrue(result["filename"].endswith(".docx"))
        self.assertGreater(result["bytes"], 0)

    def test_filename_has_prefix_timestamp_and_hash(self):
        result = self._export()
        stem = result["filename"].replace(".docx", "")
        parts = stem.split("_")
        self.assertEqual(parts[0], "护理部查询")
        self.assertEqual(len(parts[1]), 8)
        self.assertEqual(len(parts[2]), 6)
        self.assertEqual(len(parts[3]), 8)

    def test_document_contains_facts_not_citations(self):
        result = self._export()
        doc = Document(result["path"])
        text = "\n".join(p.text for p in doc.paragraphs)
        self.assertIn("Braden 评分 ≤ 12 分列为高危", text)
        self.assertIn(DISCLAIMER_TEXT, text)
        self.assertNotIn("出处：", text)
        self.assertNotIn("D-0088-C007", text)
        self.assertNotIn("疑似编造引用", text)

    def test_document_has_explicit_aigc_footer(self):
        result = self._export()
        doc = Document(result["path"])
        footer = doc.sections[0].footer.paragraphs[0].text
        self.assertIn("AI 辅助生成", footer)
        self.assertIn("经人工核对", footer)

    def test_document_has_implicit_aigc_metadata(self):
        result = self._export()
        doc = Document(result["path"])
        self.assertIn("AI 辅助生成", doc.core_properties.comments)
        self.assertEqual(doc.core_properties.author, "护理部查询 RAG 系统")

    def test_audit_contains_only_metadata(self):
        self._export()
        content = self.audit.read_text(encoding="utf-8")
        record = json.loads(content.strip().splitlines()[0])
        self.assertIn("query_sha256_12", record)
        self.assertTrue(record["aigc_marked"])
        self.assertTrue(record["confirmed"])
        self.assertNotIn("Braden", content)
        self.assertNotIn("测试问题", content)
        self.assertNotIn(DISCLAIMER_TEXT, content)

    def test_audit_can_be_disabled(self):
        self._export(write_log=False)
        self.assertFalse(self.audit.exists())

    def test_uses_configured_output_dir(self):
        cfg = dict(load_config())
        cfg["paths"] = dict(cfg["paths"])
        cfg["paths"]["output"] = str(self.out)
        result = export_word(
            self.md, confirmed=True, config=cfg,
            audit_path=self.audit,
        )
        self.assertEqual(Path(result["path"]).parent, self.out)

    def test_returns_export_version(self):
        self.assertEqual(self._export()["export_version"], EXPORT_VERSION)


class TestExportConfig(unittest.TestCase):
    def test_real_config_has_export_section(self):
        cfg = load_config()
        export = cfg["export"]
        self.assertEqual(export["export_version"], EXPORT_VERSION)
        self.assertIn("AI 辅助生成", export["aigc_footer"])
        self.assertEqual(len(export["strip_markers"]), 2)

    def test_strip_sections_targets_rejected_claims(self):
        cfg = load_config()
        self.assertIn(
            "## 未通过引用核验（已剔除）", cfg["export"]["strip_sections"]
        )


if __name__ == "__main__":
    unittest.main()
