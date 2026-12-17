"""步骤 5 验收测试：文档解析与清洗。

覆盖四类风险：
  A. 排版噪音清洗（全角空格 / 不换行空格 / 首尾空白 / 连续空白 / 页码）
  B. 正文不被改写（数值、单位、阈值、血压值一律保留）——反幻觉底线
  C. 解析全入库（废止版、外院参考、虚构标识都保留，不在解析层过滤）
  D. 不静默失败（扫描件、缺文件、非法格式、列数不齐均显式报错或警告）
  E. 步骤 5b 表格解析（表头前缀、合并单元格去重、数值不改、空位保留）

运行：.venv/Scripts/python.exe -m unittest discover -s tests -v
"""

import json
import tempfile
import unittest
from pathlib import Path

from docx import Document
from reportlab.pdfgen import canvas

from src.config_loader import PROJECT_ROOT
from src.ingest.document_parser import (
    PARSER_VERSION,
    clean_line,
    is_noise_line,
    parse_all,
    parse_document,
    read_docx,
    read_pdf,
)
from src.ingest.ledger import load_ledger
from tests.fixtures.sample_env import TEACHING_LEDGER, SampleEnv
from tests.make_sample_docs import DISCLAIMER

# 步骤 18：测试自包含，模块级临时环境，dispose 时清理。
_ENV = None


def setUpModule():
    global _ENV
    _ENV = SampleEnv(with_chunks=False)


def tearDownModule():
    global _ENV
    if _ENV is not None:
        _ENV.dispose()
        _ENV = None


class TestCleanLine(unittest.TestCase):
    """A 类：单行排版噪音清洗。"""

    def test_fullwidth_space_becomes_normal_space(self):
        self.assertEqual(clean_line("第一条　目的"), "第一条 目的")

    def test_non_breaking_space_is_removed(self):
        # PDF 中 &nbsp; 会被抽取成 \xa0
        self.assertEqual(clean_line("\xa0"), "")

    def test_leading_and_trailing_whitespace_stripped(self):
        self.assertEqual(clean_line("  第一条　目的  "), "第一条 目的")

    def test_repeated_inner_spaces_collapsed(self):
        self.assertEqual(clean_line("高危患者  每   2  小时  翻身"), "高危患者 每 2 小时 翻身")

    def test_empty_line_stays_empty(self):
        self.assertEqual(clean_line(""), "")


class TestNeverRewriteContent(unittest.TestCase):
    """B 类：清洗绝不改写正文数值——护理考核依赖精确阈值。"""

    def test_numeric_thresholds_preserved(self):
        cases = [
            "1.1　入院后 2 小时内完成 Braden 量表首次评估。",
            "1.2　评分 ≤ 12 分列为高危，每班复评并记录。",
            "1.3　评分 13–14 分列为中危，每日复评一次。",
            "发现 2 期及以上院内压力性损伤，24 小时内经不良事件系统上报护理部。",
        ]
        for raw in cases:
            cleaned = clean_line(raw)
            for token in ("2", "12", "13", "14", "24", "Braden"):
                if token in raw:
                    self.assertIn(token, cleaned, f"数值被改写：{raw}")

    def test_pressure_value_not_treated_as_page_number(self):
        # 回归测试：早期 "^\d+/\d+$" 页码规则会误删单独成行的血压值
        self.assertFalse(is_noise_line("120/80"))
        self.assertFalse(is_noise_line("13/14"))


class TestNoiseDetection(unittest.TestCase):
    """A 类：孤立页码识别，且不能误伤条款正文。"""

    def test_decorated_page_numbers(self):
        for line in ("- 1 -", "— 2 —", "– 3 –", "~ 4 ~"):
            self.assertTrue(is_noise_line(line), f"应识别为页码：{line}")

    def test_chinese_page_numbers(self):
        for line in ("第 3 页", "第 3 页 / 共 10 页", "第3页"):
            self.assertTrue(is_noise_line(line), f"应识别为页码：{line}")

    def test_empty_lines(self):
        self.assertTrue(is_noise_line(""))
        self.assertTrue(is_noise_line("   "))

    def test_clause_lines_are_not_noise(self):
        for line in (
            "第 1 条 本制度自发布之日起施行",
            "1.1 入院后 2 小时内完成评估",
            "4.1 高危患者每 2 小时变换体位一次",
            "9",  # 单独数值可能是评分，保守保留
        ):
            self.assertFalse(is_noise_line(line), f"误删正文：{line}")


class TestReadDocx(unittest.TestCase):
    """A/C 类：Word 解析、表格解析、溯源序号、虚构标识保留。"""

    @classmethod
    def setUpClass(cls):
        cls.path = _ENV.doc_path("压疮预防_最终版2.docx")

    def test_block_count_and_no_empty_blocks(self):
        blocks, warnings = read_docx(self.path, "D-0088")
        self.assertEqual(len(blocks), 22)  # 18 段落块 + 4 表格块
        self.assertEqual(warnings, [])
        self.assertTrue(all(b.text.strip() for b in blocks))

    def test_page_number_block_removed(self):
        blocks, _ = read_docx(self.path, "D-0088")
        self.assertNotIn("- 1 -", [b.text for b in blocks])

    def test_original_para_index_not_renumbered(self):
        # 清洗丢弃噪音块后，序号必须保持原文位置，才能对回原文
        blocks, _ = read_docx(self.path, "D-0088")
        indexes = [b.para_index for b in blocks]
        self.assertEqual(indexes[0], 0)
        self.assertEqual(indexes[-1], 27)  # 表格位于正文流末尾
        self.assertIn(26, indexes)         # 最后一个段落块仍在
        self.assertNotIn(16, indexes)      # 16 是被删的 "- 1 -"
        self.assertEqual(indexes, sorted(indexes))

    def test_source_ref_and_block_type(self):
        blocks, _ = read_docx(self.path, "D-0088")
        self.assertEqual(blocks[0].source_ref, "D-0088#p0")
        self.assertTrue(all(b.page is None for b in blocks))
        paragraphs = [b for b in blocks if b.block_type == "paragraph"]
        self.assertEqual(len(paragraphs), 18)
        self.assertTrue(all(b.source_ref.startswith("D-0088#p") for b in paragraphs))

    def test_disclaimer_is_kept(self):
        # 虚构标识必须进入解析结果，防止后续被误当成真实本院制度
        blocks, _ = read_docx(self.path, "D-0088")
        self.assertIn(DISCLAIMER, [b.text for b in blocks])

    def test_key_clause_survives_cleaning(self):
        blocks, _ = read_docx(self.path, "D-0088")
        texts = [b.text for b in blocks]
        self.assertIn("4.1 高危患者每 2 小时变换体位一次，使用减压敷料。", texts)

    # ---- 步骤 5b：表格解析 ----

    def test_table_rows_are_indexed(self):
        blocks, warnings = read_docx(self.path, "D-0088")
        table_blocks = [b for b in blocks if b.block_type == "table_row"]
        self.assertEqual(len(table_blocks), 4)  # 1 合并标题 + 3 数据行
        self.assertEqual(warnings, [])

    def test_table_header_prefixed_to_each_data_row(self):
        blocks, _ = read_docx(self.path, "D-0088")
        data = [b.text for b in blocks if b.block_type == "table_row"][1:]
        for text in data:
            self.assertTrue(text.startswith("Braden 评分｜危险等级｜复评频次："))
        self.assertIn(
            "Braden 评分｜危险等级｜复评频次：≤ 12 分｜高危｜每班复评并记录", data
        )

    def test_merged_title_row_deduped(self):
        # 横向合并 3 列时 row.cells 返回 3 次同一单元格，标题不能重复 3 遍
        blocks, _ = read_docx(self.path, "D-0088")
        titles = [b.text for b in blocks if b.block_type == "table_row"][:1]
        self.assertEqual(titles, ["风险评估分级表（教学示例）"])

    def test_table_source_ref_format(self):
        blocks, _ = read_docx(self.path, "D-0088")
        refs = [b.source_ref for b in blocks if b.block_type == "table_row"]
        self.assertEqual(
            refs,
            ["D-0088#t0-r0", "D-0088#t0-r2", "D-0088#t0-r3", "D-0088#t0-r4"],
        )

    def test_empty_cell_placeholder_preserved(self):
        # 空单元格保留占位，后续才能识别「数据缺失」而不是以为该列不存在
        blocks, _ = read_docx(self.path, "D-0088")
        texts = [b.text for b in blocks if b.block_type == "table_row"]
        self.assertTrue(texts[-1].endswith("15–18 分｜低危｜"))

    def test_table_numeric_thresholds_not_rewritten(self):
        blocks, _ = read_docx(self.path, "D-0088")
        joined = " ".join(b.text for b in blocks if b.block_type == "table_row")
        for token in ("≤ 12 分", "13–14 分", "15–18 分", "每班复评"):
            self.assertIn(token, joined)


class TestTableEdgeCases(unittest.TestCase):
    """5b 边界：相邻同值不去重、列数不齐告警、只有表头不丢信息。"""

    def test_adjacent_equal_text_cells_not_deduped(self):
        # 两个「高危」是合法重复值，不是合并单元格，绝不能按文字去重
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dup.docx"
            doc = Document()
            doc.add_paragraph("第一条 分级")
            table = doc.add_table(rows=2, cols=2)
            table.cell(0, 0).text = "等级"
            table.cell(0, 1).text = "处置"
            table.cell(1, 0).text = "高危"
            table.cell(1, 1).text = "高危"
            doc.save(path)
            blocks, warnings = read_docx(path, "TEST-DUP")
            rows = [b.text for b in blocks if b.block_type == "table_row"]
            self.assertEqual(rows, ["等级｜处置：高危｜高危"])
            self.assertEqual(warnings, [])

    def test_column_mismatch_produces_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mismatch.docx"
            doc = Document()
            table = doc.add_table(rows=2, cols=3)
            for c, value in enumerate(("评分", "分级", "频次")):
                table.cell(0, c).text = value
            table.cell(1, 0).text = "≤ 12 分"
            table.cell(1, 1).merge(table.cell(1, 2))
            table.cell(1, 1).text = "高危"
            doc.save(path)
            blocks, warnings = read_docx(path, "TEST-MISMATCH")
            self.assertEqual(len(warnings), 1)
            self.assertIn("已按空值补齐", warnings[0])
            rows = [b.text for b in blocks if b.block_type == "table_row"]
            self.assertEqual(rows, ["评分｜分级｜频次：≤ 12 分｜高危｜"])

    def test_header_only_table_keeps_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "header_only.docx"
            doc = Document()
            doc.add_paragraph("第一条")
            table = doc.add_table(rows=1, cols=2)
            table.cell(0, 0).text = "评分"
            table.cell(0, 1).text = "分级"
            doc.save(path)
            blocks, _ = read_docx(path, "TEST-HEADER")
            rows = [b.text for b in blocks if b.block_type == "table_row"]
            self.assertEqual(rows, ["评分｜分级"])


class TestReadPdf(unittest.TestCase):
    """A/C 类：PDF 文字层抽取、页码溯源、扫描件拒答。"""

    @classmethod
    def setUpClass(cls):
        cls.path = _ENV.doc_path("某院压力性损伤预防规范.pdf")

    def test_chinese_text_extracted(self):
        blocks, warnings = read_pdf(self.path, "D-0301")
        self.assertGreaterEqual(len(blocks), 7)
        self.assertEqual(warnings, [])
        self.assertTrue(any("外院参考资料" in b.text for b in blocks))

    def test_non_breaking_space_cleaned(self):
        blocks, _ = read_pdf(self.path, "D-0301")
        for block in blocks:
            self.assertNotIn("\xa0", block.text)
            self.assertNotIn("\u3000", block.text)
            self.assertEqual(block.text, block.text.strip())

    def test_page_and_source_ref(self):
        blocks, _ = read_pdf(self.path, "D-0301")
        self.assertTrue(all(b.page == 1 for b in blocks))
        self.assertTrue(all(b.source_ref.startswith("D-0301#pg1-l") for b in blocks))
        self.assertTrue(all(b.block_type == "pdf_line" for b in blocks))

    def test_disclaimer_is_kept(self):
        blocks, _ = read_pdf(self.path, "D-0301")
        self.assertIn(DISCLAIMER, [b.text for b in blocks])

    def test_scanned_pdf_raises_instead_of_silent_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scanned.pdf"
            c = canvas.Canvas(str(path))
            c.rect(50, 50, 100, 100)  # 只有图形，没有任何文字层
            c.showPage()
            c.save()
            with self.assertRaisesRegex(ValueError, "扫描件"):
                read_pdf(path, "TEST-SCAN")


class TestParseDocument(unittest.TestCase):
    """C 类：元数据完整性、解析全入库、显式报错。"""

    @classmethod
    def setUpClass(cls):
        # 用 fixture 台账，且把 file_path 改写为临时目录绝对路径，
        # 确保 parse_document 只读写临时文档，绝不再碰真实 data/documents/。
        rows = load_ledger(TEACHING_LEDGER)
        for row in rows:
            row["file_path"] = str(_ENV.root / row["file_path"])
        cls.rows = {r["doc_id"]: r for r in rows}

    def test_metadata_complete(self):
        parsed = parse_document(self.rows["D-0088"])
        for key in (
            "doc_id", "family_id", "title", "doc_no", "issue_date",
            "version_label", "status", "source", "doc_type", "visible_roles",
            "file_path", "checksum", "parser_version", "parsed_at",
            "block_count", "warnings", "blocks",
        ):
            self.assertIn(key, parsed)
        self.assertEqual(parsed["status"], "现行")
        self.assertEqual(parsed["family_id"], "FAM-0012")
        self.assertEqual(parsed["parser_version"], PARSER_VERSION)

    def test_parser_version_upgraded_for_table_support(self):
        # 输出契约变了，必须能识别旧产物，避免新旧格式混进同一索引
        self.assertEqual(PARSER_VERSION, "0.2.0")
        self.assertEqual(
            parse_document(self.rows["D-0088"])["parser_version"], "0.2.0"
        )

    def test_checksum_is_stable_sha256(self):
        first = parse_document(self.rows["D-0088"])["checksum"]
        second = parse_document(self.rows["D-0088"])["checksum"]
        self.assertEqual(first, second)
        self.assertEqual(len(first), 64)
        self.assertTrue(all(c in "0123456789abcdef" for c in first))

    def test_block_count_matches_blocks(self):
        parsed = parse_document(self.rows["D-0088"])
        self.assertEqual(parsed["block_count"], len(parsed["blocks"]))

    def test_deprecated_version_is_parsed_not_filtered(self):
        # 「解析全入库、检索时过滤」：废止版必须带着 status 一起入库
        parsed = parse_document(self.rows["D-0031"])
        self.assertEqual(parsed["status"], "废止")
        self.assertGreater(parsed["block_count"], 0)

    def test_external_reference_is_parsed_not_filtered(self):
        parsed = parse_document(self.rows["D-0301"])
        self.assertEqual(parsed["status"], "外院参考")
        self.assertEqual(parsed["source"], "示例外院某三甲医院")
        self.assertGreater(parsed["block_count"], 0)

    def test_missing_file_raises(self):
        row = dict(self.rows["D-0088"], file_path="data/documents/不存在的文件.docx")
        with self.assertRaises(FileNotFoundError):
            parse_document(row)

    def test_unsupported_extension_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "note.txt"
            path.write_text("第一条 测试", encoding="utf-8")
            row = dict(self.rows["D-0088"], file_path=str(path))
            with self.assertRaisesRegex(ValueError, "不支持的文档格式"):
                parse_document(row)


class TestParseAll(unittest.TestCase):
    """端到端：按台账解析全部 5 份并落盘为可复用的 JSON。"""

    def test_five_json_files_written_and_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            written = parse_all(
                rows=_ENV.rows, output_dir=Path(tmp), project_root=_ENV.root
            )
            self.assertEqual(len(written), 5)
            for path in written:
                self.assertTrue(path.is_file())
                with open(path, "r", encoding="utf-8") as f:
                    parsed = json.load(f)
                self.assertEqual(parsed["block_count"], len(parsed["blocks"]))
                self.assertTrue(all(b["text"] for b in parsed["blocks"]))
                self.assertTrue(all(b["source_ref"] for b in parsed["blocks"]))
            ids = {p.stem for p in written}
            self.assertEqual(ids, {"D-0031", "D-0088", "D-0102", "D-0201", "D-0301"})

    def test_json_keeps_chinese_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            written = parse_all(
                rows=_ENV.rows, output_dir=Path(tmp), project_root=_ENV.root
            )
            raw = written[0].read_text(encoding="utf-8")
            self.assertNotIn("\\u538b", raw)  # 未被转义成 \uXXXX
            self.assertIn("压疮", raw)


if __name__ == "__main__":
    unittest.main()
