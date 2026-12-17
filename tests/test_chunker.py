"""步骤 6 验收测试：Chunk 切分。

覆盖五类风险：
  A. 条款边界识别（不能误把 1.1 分项或页码当标题）
  B. 按类型分别聚合（段落按条、表格整表、PDF 按字数）
  C. 不硬切句子 / 数值不改写 / 溯源与顺序完整
  D. 元数据透传（status / source / visible_roles 供步骤 8、15 使用）
  E. 不静默失败（解析器版本不匹配、缺字段、空块均显式报错）

运行：.venv/Scripts/python.exe -m unittest discover -s tests -v
"""

import json
import re
import tempfile
import unittest
from pathlib import Path

from src.config_loader import PROJECT_ROOT
from src.ingest.chunker import (
    CHUNKER_VERSION,
    DEFAULT_SECTION_PATTERNS,
    EXPECTED_PARSER_VERSION,
    build_all,
    build_chunks,
    is_section_start,
    load_chunk_config,
)


def _cfg(max_chars: int = 500) -> dict:
    return {
        "max_chars": max_chars,
        "section_patterns": [re.compile(p) for p in DEFAULT_SECTION_PATTERNS],
    }


def _block(text: str, index: int, kind: str = "paragraph", ref: str | None = None) -> dict:
    return {
        "text": text,
        "page": None,
        "para_index": index,
        "source_ref": ref or f"TEST-001#p{index}",
        "block_type": kind,
    }


def _make_parsed(blocks: list[dict], **overrides) -> dict:
    base = {
        "doc_id": "TEST-001",
        "family_id": "FAM-0001",
        "title": "压疮预防与护理制度",
        "doc_no": "护理部发〔2025〕1号",
        "issue_date": "2025-01-01",
        "version_label": "2025版",
        "status": "现行",
        "source": "本院",
        "doc_type": "制度",
        "visible_roles": "全部",
        "file_path": "data/documents/test.docx",
        "parser_version": EXPECTED_PARSER_VERSION,
        "blocks": blocks,
    }
    base.update(overrides)
    return base


# 步骤 18：测试自包含，端到端用例读临时目录的教学文档解析产物。
_ENV = None


def setUpModule():
    global _ENV
    from tests.fixtures.sample_env import SampleEnv

    _ENV = SampleEnv(with_chunks=False)


def tearDownModule():
    global _ENV
    if _ENV is not None:
        _ENV.dispose()
        _ENV = None


class TestChunkConfig(unittest.TestCase):
    """配置外置：参数来自 config.yaml，格式可扩展。"""

    def test_config_values_valid(self):
        cfg = load_chunk_config()
        self.assertIsInstance(cfg["max_chars"], int)
        self.assertGreater(cfg["max_chars"], 0)
        self.assertTrue(cfg["section_patterns"])
        self.assertTrue(all(hasattr(p, "match") for p in cfg["section_patterns"]))


class TestSectionDetection(unittest.TestCase):
    """A 类：条款标题识别。"""

    def test_chinese_section_headings(self):
        patterns = _cfg()["section_patterns"]
        for line in ("第一条 目的", "第四条 预防措施", "第 12 条 总则", "第三章 职责"):
            self.assertTrue(is_section_start(line, patterns), f"应识别为标题：{line}")

    def test_numbered_items_are_not_headings(self):
        # 1.1 / 4.1 是条款下的分项，切开会让条件与措施分离
        patterns = _cfg()["section_patterns"]
        for line in (
            "1.1 入院后 2 小时内完成 Braden 量表首次评估。",
            "4.1 高危患者每 2 小时变换体位一次",
            "第 1 页",
            "为规范住院患者压力性损伤的预防与护理，制定本制度。",
        ):
            self.assertFalse(is_section_start(line, patterns), f"误判为标题：{line}")


class TestBuildChunks(unittest.TestCase):
    """B/C/D 类：切分逻辑、溯源、元数据、不静默。"""

    def test_paragraphs_split_by_section(self):
        blocks = [
            _block("压疮预防与护理制度", 0),
            _block("【教学虚构文档】", 1),
            _block("第一条 目的", 2),
            _block("为规范住院患者压力性损伤的预防与护理，制定本制度。", 3),
            _block("第二条 适用范围", 4),
            _block("适用于全院各护理单元。", 5),
        ]
        chunks, warnings = build_chunks(_make_parsed(blocks), _cfg())
        self.assertEqual(len(chunks), 3)
        self.assertEqual(warnings, [])
        self.assertIn("第一条 目的", chunks[1]["text"])
        self.assertIn("为规范住院患者", chunks[1]["text"])
        self.assertNotIn("第一条 目的", chunks[2]["text"])

    def test_document_header_forms_its_own_chunk(self):
        blocks = [
            _block("压疮预防与护理制度", 0),
            _block("【教学虚构文档】", 1),
            _block("第一条 目的", 2),
            _block("为规范护理工作。", 3),
        ]
        chunks, _ = build_chunks(_make_parsed(blocks), _cfg())
        self.assertEqual(chunks[0]["text"], "压疮预防与护理制度\n【教学虚构文档】")
        self.assertEqual(chunks[0]["source_refs"], ["TEST-001#p0", "TEST-001#p1"])

    def test_table_rows_merged_with_all_source_refs(self):
        blocks = [
            _block("风险评估分级表", 27, "table_row", "TEST-001#t0-r0"),
            _block("评分｜分级：≤ 12 分｜高危", 27, "table_row", "TEST-001#t0-r2"),
            _block("评分｜分级：13–14 分｜中危", 27, "table_row", "TEST-001#t0-r3"),
            _block("评分｜分级：15–18 分｜低危", 27, "table_row", "TEST-001#t0-r4"),
        ]
        chunks, warnings = build_chunks(_make_parsed(blocks), _cfg())
        self.assertEqual(len(chunks), 1)
        self.assertEqual(warnings, [])
        self.assertEqual(chunks[0]["block_types"], ["table_row"])
        self.assertEqual(len(chunks[0]["source_refs"]), 4)
        self.assertIn("≤ 12 分", chunks[0]["text"])

    def test_pdf_lines_packed_by_chars(self):
        blocks = [_block(f"第{i}行文字内容示例", i, "pdf_line", f"TEST-001#pg1-l{i}") for i in range(6)]
        chunks, _ = build_chunks(_make_parsed(blocks), _cfg(max_chars=30))
        self.assertGreater(len(chunks), 1)
        self.assertEqual(sum(len(c["source_refs"]) for c in chunks), 6)
        self.assertTrue(all(c["block_types"] == ["pdf_line"] for c in chunks))

    def test_max_chars_splits_at_block_boundary_not_mid_sentence(self):
        blocks = [
            _block("第一条 目的", 0),
            _block("为规范住院患者压力性损伤预防工作，制定本制度。", 1),
            _block("本条要求全院各护理单元统一执行并记录。", 2),
            _block("逾期未落实者按护理质量考核办法处理。", 3),
        ]
        chunks, warnings = build_chunks(_make_parsed(blocks), _cfg(max_chars=40))
        self.assertEqual(warnings, [])
        joined = "\n".join(c["text"] for c in chunks)
        for block in blocks:
            self.assertIn(block["text"], joined)
        self.assertGreater(len(chunks), 1)

    def test_oversized_single_block_not_hard_cut(self):
        long_text = "评分 " * 30
        chunks, warnings = build_chunks(
            _make_parsed([_block(long_text, 0)]), _cfg(max_chars=20)
        )
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["text"], long_text)
        self.assertTrue(any("未硬切" in w for w in warnings))

    def test_metadata_passthrough(self):
        blocks = [_block("第一条 目的", 0)]
        parsed = _make_parsed(blocks, status="废止", source="示例外院某三甲医院", visible_roles="护士长;护理部干事")
        chunk = build_chunks(parsed, _cfg())[0][0]
        for key in ("doc_id", "family_id", "title", "doc_no", "issue_date", "version_label", "doc_type"):
            self.assertEqual(chunk[key], parsed[key])
        self.assertEqual(chunk["status"], "废止")
        self.assertEqual(chunk["source"], "示例外院某三甲医院")
        self.assertEqual(chunk["visible_roles"], "护士长;护理部干事")

    def test_chunk_id_format_and_uniqueness(self):
        blocks = [_block("第一条 目的", 0), _block("第二条 范围", 1)]
        chunks, _ = build_chunks(_make_parsed(blocks), _cfg())
        self.assertEqual([c["chunk_id"] for c in chunks], ["TEST-001-C001", "TEST-001-C002"])

    def test_source_refs_and_char_count_consistent(self):
        blocks = [_block("第一条 目的", 0), _block("适用范围说明。", 1)]
        chunks, _ = build_chunks(_make_parsed(blocks), _cfg())
        for chunk in chunks:
            self.assertTrue(chunk["source_refs"])
            self.assertTrue(chunk["text"].strip())
            self.assertEqual(chunk["char_count"], len(chunk["text"]))

    def test_original_order_preserved(self):
        blocks = [
            _block("文件标题", 0),
            _block("第一条 目的", 2),
            _block("具体措施一。", 3),
            _block("第二条 范围", 5),
            _block("具体措施二。", 6),
        ]
        chunks, _ = build_chunks(_make_parsed(blocks), _cfg())
        refs = [ref for c in chunks for ref in c["source_refs"]]
        indexes = [int(ref.split("#p")[1]) for ref in refs]
        self.assertEqual(indexes, sorted(indexes))

    def test_wrong_parser_version_raises(self):
        parsed = _make_parsed([_block("第一条 目的", 0)], parser_version="0.1.0")
        with self.assertRaisesRegex(ValueError, "全量重解析"):
            build_chunks(parsed, _cfg())

    def test_missing_meta_raises(self):
        parsed = _make_parsed([_block("第一条 目的", 0)])
        del parsed["status"]
        with self.assertRaisesRegex(ValueError, "缺少元数据字段"):
            build_chunks(parsed, _cfg())

    def test_empty_blocks_raises(self):
        with self.assertRaisesRegex(ValueError, "无文本块"):
            build_chunks(_make_parsed([]), _cfg())

    def test_unknown_block_type_warns(self):
        chunks, warnings = build_chunks(
            _make_parsed([_block("奇怪的块", 0, "mystery")]), _cfg()
        )
        self.assertEqual(len(chunks), 1)
        self.assertTrue(any("未知块类型" in w for w in warnings))


class TestBuildAll(unittest.TestCase):
    """端到端：5 份解析产物统一切分并落盘。"""

    def test_five_documents_all_have_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = build_all(parsed_dir=_ENV.parsed_dir, output_path=Path(tmp) / "chunks.json")
            self.assertEqual(result["document_count"], 5)
            self.assertEqual(result["chunker_version"], CHUNKER_VERSION)
            self.assertEqual(result["source_parser_version"], EXPECTED_PARSER_VERSION)
            self.assertEqual(result["chunk_count"], len(result["chunks"]))
            self.assertEqual(result["warnings"], [])
            doc_ids = {c["doc_id"] for c in result["chunks"]}
            self.assertEqual(doc_ids, {"D-0031", "D-0088", "D-0102", "D-0201", "D-0301"})

    def test_status_and_source_labels_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = build_all(parsed_dir=_ENV.parsed_dir, output_path=Path(tmp) / "chunks.json")
            by_doc = {}
            for chunk in result["chunks"]:
                by_doc.setdefault(chunk["doc_id"], chunk["status"])
            self.assertEqual(by_doc["D-0031"], "废止")
            self.assertEqual(by_doc["D-0088"], "现行")
            self.assertEqual(by_doc["D-0301"], "外院参考")

    def test_table_chunk_contains_exact_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = build_all(parsed_dir=_ENV.parsed_dir, output_path=Path(tmp) / "chunks.json")
            tables = [c for c in result["chunks"] if c["block_types"] == ["table_row"]]
            self.assertEqual(len(tables), 4)  # 4 份 Word 各 1 张表
            self.assertTrue(all("≤ 12 分" in c["text"] for c in tables))
            self.assertTrue(all(len(c["source_refs"]) == 4 for c in tables))

    def test_chunk_ids_globally_unique(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = build_all(parsed_dir=_ENV.parsed_dir, output_path=Path(tmp) / "chunks.json")
            ids = [c["chunk_id"] for c in result["chunks"]]
            self.assertEqual(len(ids), len(set(ids)))

    def test_permission_field_present_on_every_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = build_all(parsed_dir=_ENV.parsed_dir, output_path=Path(tmp) / "chunks.json")
            self.assertTrue(all("visible_roles" in c for c in result["chunks"]))
            self.assertTrue(all(c["visible_roles"] for c in result["chunks"]))

    def test_output_json_written_and_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "chunks.json"
            build_all(parsed_dir=_ENV.parsed_dir, output_path=out)
            self.assertTrue(out.is_file())
            with open(out, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(loaded["chunk_count"], len(loaded["chunks"]))
            self.assertIn("压疮", out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
