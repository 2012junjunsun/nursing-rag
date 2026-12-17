"""步骤 17 验收测试：真实文档入库前只读预检脚本。"""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS_DIR = (
    Path(__file__).resolve().parent.parent / "scripts"
)
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_ingest  # noqa: E402

from src.config_loader import PROJECT_ROOT  # noqa: E402


class TestCheckIngest(unittest.TestCase):
    def test_current_project_contract_is_readable(self):
        """步骤 18：真实文档导入后，断言脚本能正确读取当前项目，
        而不是假设某个固定的教学数据快照。"""
        result = check_ingest.inspect()
        self.assertEqual(len(result["required_columns"]), 14)
        self.assertGreaterEqual(len(result["rows"]), 2)
        self.assertGreaterEqual(len(result["files"]), 2)
        # 台账契约本身必须通过（未登记文件属于 errors，不是契约问题）
        self.assertFalse(
            any("台账契约" in e for e in result["errors"]), result["errors"]
        )

    def test_sha256_only_for_unfilled_checksums(self):
        """仅对 checksum 未回填的已登记文件计算 SHA-256 建议值。
        真实 DVT 已回填，故 sha256 为空是正确行为。"""
        result = check_ingest.inspect()
        self.assertTrue(
            all(len(digest) == 64 for digest in result["sha256"].values())
        )
        # 逐行核对：未回填行数 == warnings 数 == sha256 建议数
        self.assertEqual(len(result["warnings"]), len(result["sha256"]))

    def test_sha256_of_known_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.txt"
            path.write_bytes(b"abc")
            self.assertEqual(
                check_ingest.sha256_of(path),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )

    def test_validate_errors_are_surfaced(self):
        with patch(
            "check_ingest.validate", return_value=["制度族 FAM-X 有 2 份现行版"]
        ):
            result = check_ingest.inspect()
        self.assertTrue(any("台账契约" in e for e in result["errors"]))

    def test_missing_registered_file_is_an_error(self):
        bad_row = {
            "doc_id": "D-9999",
            "file_path": "data/documents/does_not_exist.docx",
            "checksum": "TBD",
        }
        with patch("check_ingest.load_ledger", return_value=[bad_row]):
            with patch("check_ingest.validate", return_value=[]):
                result = check_ingest.inspect()
        self.assertTrue(any("文件不存在" in e for e in result["errors"]))

    def test_unregistered_document_is_an_error(self):
        """磁盘上有 .docx 但台账没登记，必须拦住。"""
        with tempfile.TemporaryDirectory(
            dir=str(PROJECT_ROOT / "data" / "documents")
        ) as tmp:
            (Path(tmp) / "未登记文件.docx").write_bytes(b"dummy")
            with patch("check_ingest.DOCS_ROOT", Path(tmp)):
                result = check_ingest.inspect()
        self.assertTrue(
            any("未在台账登记" in e for e in result["errors"]),
            result["errors"],
        )

    def test_inspect_does_not_write_any_file(self):
        ledger = PROJECT_ROOT / "metadata" / "document_ledger.csv"
        before = ledger.read_bytes()
        check_ingest.inspect()
        self.assertEqual(ledger.read_bytes(), before)

    def test_json_cli_outputs_parseable_report(self):
        buffer = io.StringIO()
        with patch.object(sys, "argv", ["check_ingest.py", "--json"]):
            with contextlib.redirect_stdout(buffer):
                with self.assertRaises(SystemExit) as raised:
                    check_ingest.main()
        # 有未登记文档时退出码为 1（正确行为）；报告本身仍须可解析
        self.assertIn(raised.exception.code, (0, 1))
        payload = json.loads(buffer.getvalue())
        self.assertIn("errors", payload)
        self.assertIn("sha256", payload)


if __name__ == "__main__":
    unittest.main()
