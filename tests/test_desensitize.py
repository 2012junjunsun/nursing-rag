"""步骤 2 验收测试：用构造的模拟数据验证脱敏逻辑，不碰任何真实患者数据。

运行方式（项目根目录）：
    .venv/Scripts/python.exe -m unittest tests.test_desensitize -v
"""

import unittest
from pathlib import Path

import pandas as pd

from src.config_loader import PROJECT_ROOT
from src.desensitize import (
    desensitize_dataframe,
    desensitize_excel,
    load_rules,
    make_anon_id,
    mask_text,
    to_relative_day,
)

TEST_SALT = "unit-test-only-salt-do-not-use-in-production"


def build_sample_df() -> pd.DataFrame:
    """构造两行模拟数据，字段与真实压疮文件列名对齐。"""
    return pd.DataFrame([
        {
            "事件编号": "T001",
            "填写人姓名": "模拟护士甲",
            "工号": "EMP001",
            "住院号": "80163996",
            "患者姓名": "模拟患者甲",
            "事件发生科室": "南院神经外一科",
            "上报科室": "南院神经外一科",
            "病人入院时间": "2026-10-01",
            "压疮发生时间": "2026-10-05",
            "患者年龄": "74",
            "末期Braden评分": "12",
            "压疮发生时患者一般状况": "白蛋白31.6g/L，患者模拟患者甲营养差",
            "压疮伤口描述": "住院号80163996，骶尾部1期压疮",
            "诊断": "脑梗死",
        },
        {
            "事件编号": "T002",
            "填写人姓名": "模拟护士乙",
            "工号": "EMP002",
            "住院号": "80163997",
            "患者姓名": "模拟患者乙",
            "事件发生科室": "南院急诊一科",
            "上报科室": "南院急诊一科",
            "病人入院时间": "2026-10-03",
            "压疮发生时间": "",          # 模拟全空列的情形
            "患者年龄": "85",
            "末期Braden评分": "9",
            "压疮发生时患者一般状况": "血糖8.3mmol/L",
            "压疮伤口描述": "足跟2期压疮",
            "诊断": "",
        },
    ])


class TestAnonId(unittest.TestCase):
    def test_same_id_is_stable(self):
        """同一住院号 + 同一盐，永远得到同一匿名 ID。"""
        a = make_anon_id("80163996", TEST_SALT)
        b = make_anon_id("80163996", TEST_SALT)
        self.assertEqual(a, b)
        self.assertTrue(a.startswith("P"))
        self.assertEqual(len(a), 13)  # P + 12 位十六进制

    def test_different_id_differs(self):
        self.assertNotEqual(
            make_anon_id("80163996", TEST_SALT),
            make_anon_id("80163997", TEST_SALT),
        )

    def test_different_salt_differs(self):
        """盐变了，匿名 ID 必须变——证明暴力枚举防护依赖盐。"""
        self.assertNotEqual(
            make_anon_id("80163996", TEST_SALT),
            make_anon_id("80163996", "another-salt"),
        )

    def test_empty_returns_empty(self):
        self.assertEqual(make_anon_id("", TEST_SALT), "")


class TestRelativeDay(unittest.TestCase):
    def test_normal_case(self):
        self.assertEqual(
            to_relative_day("2026-10-05", "2026-10-01"), "入院第 4 天"
        )

    def test_missing_returns_marker(self):
        """真实文件这两列全空，工具必须报缺失而不是编造。"""
        self.assertEqual(to_relative_day("", "2026-10-01"), "数据缺失")
        self.assertEqual(to_relative_day("2026-10-05", ""), "数据缺失")

    def test_slash_format(self):
        self.assertEqual(
            to_relative_day("2026/10/10", "2026/10/03"), "入院第 7 天"
        )


class TestMaskText(unittest.TestCase):
    def test_replaces_name_and_id(self):
        text = "住院号80163996，患者模拟患者甲，白蛋白31.6g/L"
        result = mask_text(text, ["模拟患者甲", "80163996"], "[已脱敏]")
        self.assertNotIn("80163996", result)
        self.assertNotIn("模拟患者甲", result)
        self.assertIn("白蛋白31.6g/L", result)  # 检验值必须保留

    def test_long_token_first(self):
        """长关键词先替换，避免短词截断长词。"""
        result = mask_text("患者甲乙", ["甲", "患者甲乙"], "[已脱敏]")
        self.assertEqual(result, "[已脱敏]")


class TestFullPipeline(unittest.TestCase):
    def setUp(self):
        self.rules = load_rules()
        self.df = build_sample_df()
        self.out, self.stats = desensitize_dataframe(self.df, self.rules, TEST_SALT)

    def test_direct_identifiers_removed(self):
        for col in ("填写人姓名", "工号", "住院号", "患者姓名"):
            self.assertNotIn(col, self.out.columns)

    def test_precision_fields_kept(self):
        """考核刚需：精确科室、入院日期、检验值、年龄必须原样保留。"""
        self.assertIn("事件发生科室", self.out.columns)
        self.assertEqual(self.out["事件发生科室"].iloc[0], "南院神经外一科")
        self.assertEqual(self.out["病人入院时间"].iloc[0], "2026-10-01")
        self.assertEqual(self.out["患者年龄"].iloc[0], "74")
        self.assertIn("白蛋白31.6g/L", self.out["压疮发生时患者一般状况"].iloc[0])

    def test_text_residue_masked(self):
        all_text = " ".join(
            str(self.out[c].iloc[0]) for c in self.out.columns
        )
        self.assertNotIn("80163996", all_text)
        self.assertNotIn("模拟患者甲", all_text)

    def test_relative_day_and_missing(self):
        self.assertIn("压疮发生_入院第N天", self.out.columns)
        self.assertEqual(self.out["压疮发生_入院第N天"].iloc[0], "入院第 4 天")
        self.assertEqual(self.out["压疮发生_入院第N天"].iloc[1], "数据缺失")
        self.assertNotIn("压疮发生时间", self.out.columns)

    def test_anon_ids_distinct(self):
        self.assertNotEqual(
            self.out["匿名ID_住院号"].iloc[0], self.out["匿名ID_住院号"].iloc[1]
        )

    def test_row_count_unchanged(self):
        self.assertEqual(self.stats["input_rows"], self.stats["output_rows"])

    def test_stats_recorded(self):
        self.assertGreater(len(self.stats["dropped_columns"]), 0)
        self.assertGreater(self.stats["masked_cells"], 0)
        # 构造数据里只有"压疮发生时间"一列存在，且仅第 2 行为空 → 1 处缺失
        self.assertEqual(self.stats["missing_relative_day"], 1)

    def test_anchor_all_empty_preserves_original_column(self):
        """基准入院日期全空时：跳过转换、保留有值的原时间列，不丢数据。"""
        df = build_sample_df()
        df["病人入院时间"] = ""            # 模拟真实文件：入院时间整列全空
        df["上报时间"] = "2026-10-05"     # 有值的时间列
        out, stats = desensitize_dataframe(df, self.rules, TEST_SALT)
        self.assertIn("上报时间", out.columns)
        self.assertEqual(out["上报时间"].iloc[0], "2026-10-05")
        self.assertNotIn("上报_入院第N天", out.columns)
        self.assertTrue(
            any("全空" in reason for reason in stats["skipped_relative_day_rules"])
        )


class TestExcelPipeline(unittest.TestCase):
    """端到端：构造 Excel（表头在第 1 行）→ 脱敏 → 写出 → 批次日志。"""

    def test_header_autodetect_and_full_output(self):
        src = PROJECT_ROOT / "data" / "processed" / "_test_input.xlsx"
        dst = PROJECT_ROOT / "data" / "processed" / "_test_output.xlsx"
        src.parent.mkdir(parents=True, exist_ok=True)
        build_sample_df().to_excel(src, index=False, sheet_name="sheet1")
        try:
            out, stats, log = desensitize_excel(src, dst)
            self.assertEqual(stats["detected_header_row"], 1)
            self.assertIn("匿名ID_住院号", out.columns)
            self.assertNotIn("患者姓名", out.columns)
            self.assertTrue(dst.exists())
            self.assertTrue(log.exists())
            self.assertIn("批次号", log.read_text(encoding="utf-8"))
            log.unlink()
        finally:
            src.unlink(missing_ok=True)
            dst.unlink(missing_ok=True)

    def test_header_on_second_row(self):
        """模拟真实压疮文件：第 1 行空标题，第 2 行才是表头。"""
        src = PROJECT_ROOT / "data" / "processed" / "_test_input2.xlsx"
        dst = PROJECT_ROOT / "data" / "processed" / "_test_output2.xlsx"
        with pd.ExcelWriter(src, engine="openpyxl") as writer:
            pd.DataFrame([[""] * 4]).to_excel(
                writer, index=False, header=False, startrow=0
            )
            pd.DataFrame([["住院号", "患者姓名", "病人入院时间", "压疮发生时间"]]).to_excel(
                writer, index=False, header=False, startrow=1
            )
            pd.DataFrame([["80163996", "模拟患者甲", "2026-10-01", "2026-10-05"]]).to_excel(
                writer, index=False, header=False, startrow=2
            )
        try:
            out, stats, log = desensitize_excel(src, dst)
            self.assertEqual(stats["detected_header_row"], 2)
            self.assertIn("匿名ID_住院号", out.columns)
            self.assertEqual(out["压疮发生_入院第N天"].iloc[0], "入院第 4 天")
            log.unlink()
        finally:
            src.unlink(missing_ok=True)
            dst.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
