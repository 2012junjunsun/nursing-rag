"""步骤 4 验收测试：台账读取与硬校验规则。"""

import copy
import unittest
from pathlib import Path

from src.config_loader import PROJECT_ROOT
from src.ingest.ledger import (
    find_by_family,
    list_active,
    list_external_refs,
    load_ledger,
    validate,
)

# 步骤 18：测试必须自包含。原台账是 5 行教学虚构文档，导入真实文档后
# 真实台账已换成 DVT 2 行；本测试验证的是步骤 4 的校验规则基线，
# 因此固定读取测试 fixture，不依赖真实台账内容。
FIXTURE = PROJECT_ROOT / "tests" / "fixtures" / "teaching_ledger.csv"


def _load_fixture():
    return load_ledger(FIXTURE)


class TestLedgerLoading(unittest.TestCase):
    def setUp(self):
        self.rows = _load_fixture()

    def test_load_five_rows(self):
        self.assertEqual(len(self.rows), 5)

    def test_fourteen_columns(self):
        self.assertEqual(len(self.rows[0]), 14)

    def test_valid_template(self):
        self.assertEqual(validate(self.rows), [])

    def test_active_count(self):
        """5 行示例中 2 份现行（FAM-0012 与 FAM-0003 各 1）。"""
        self.assertEqual(len(list_active(self.rows)), 2)

    def test_external_ref_count(self):
        refs = list_external_refs(self.rows)
        self.assertEqual(len(refs), 1)
        self.assertNotEqual(refs[0]["source"], "本院")

    def test_family_history_sorted_by_date(self):
        versions = find_by_family(self.rows, "FAM-0012")
        self.assertEqual(len(versions), 3)
        dates = [v["issue_date"] for v in versions]
        self.assertEqual(dates, sorted(dates))
        self.assertEqual([v["status"] for v in versions].count("现行"), 1)


class TestValidationRules(unittest.TestCase):
    def setUp(self):
        self.rows = _load_fixture()

    def test_duplicate_doc_id_detected(self):
        rows = copy.deepcopy(self.rows)
        rows.append(copy.deepcopy(rows[0]))
        self.assertTrue(any("doc_id 重复" in e for e in validate(rows)))

    def test_two_active_in_same_family_detected(self):
        """硬约束：同一制度族出现 2 份现行必须拦截。"""
        rows = copy.deepcopy(self.rows)
        rows[0]["status"] = "现行"
        self.assertTrue(any("现行版" in e for e in validate(rows)))

    def test_bad_status_detected(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["status"] = "草稿"
        self.assertTrue(any("status 非法" in e for e in validate(rows)))

    def test_bad_doc_type_detected(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["doc_type"] = "随手记"
        self.assertTrue(any("doc_type 非法" in e for e in validate(rows)))

    def test_external_ref_without_source_detected(self):
        rows = copy.deepcopy(self.rows)
        ext = next(r for r in rows if r["status"] == "外院参考")
        ext["source"] = "本院"
        self.assertTrue(any("外院参考必须" in e for e in validate(rows)))

    def test_bad_role_detected(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["visible_roles"] = "实习生"
        self.assertTrue(any("visible_roles" in e for e in validate(rows)))

    def test_multi_role_parsing(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["visible_roles"] = "护理部主任;护士长"
        self.assertEqual(validate(rows), [])

    def test_bad_date_detected(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["issue_date"] = "去年春天"
        self.assertTrue(any("issue_date 无法解析" in e for e in validate(rows)))

    def test_missing_required_field_detected(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["title"] = ""
        self.assertTrue(any("缺必填字段 title" in e for e in validate(rows)))

    def test_missing_column_detected(self):
        rows = copy.deepcopy(self.rows)
        for r in rows:
            r.pop("family_id", None)
        self.assertTrue(any("缺少列" in e for e in validate(rows)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
