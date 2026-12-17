"""源文件安全副本验收：白名单、目录约束、角色、格式、路径注入全覆盖。

全部使用临时目录构造台账与文件，不触碰真实制度文档、不联网。
"""

import csv
import tempfile
import unittest
from pathlib import Path

from src.api.source_copy import copy_source

LEDGER_FIELDS = [
    "doc_id", "family_id", "title", "original_filename", "doc_no",
    "issue_date", "version_label", "status", "source", "doc_type",
    "visible_roles", "file_path", "checksum", "review_date",
]


class TestSourceCopy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.root = root
        self.docs = root / "data" / "documents"
        self.docs.mkdir(parents=True)
        self.out = root / "output" / "source_copies"
        self.audit = root / "output" / "audit.jsonl"
        self.config = {
            "paths": {
                "data_documents": str(self.docs),
                "output": str(root / "output"),
            }
        }

        # 合法文档
        (self.docs / "制度A.docx").write_bytes(b"PK\x03\x04FAKE-DOCX-A")
        (self.docs / "制度B.pdf").write_bytes(b"%PDF-FAKE-B")
        # 隔离区"文件（放制度目录外，模拟被篡改的路径指向）
        self.outside = root / "secret.env"
        self.outside.write_text("DEEPSEEK_API_KEY=sk-SHOULD-NOT-LEAK")
        # 非法格式
        (self.docs / "脚本.py").write_text("print('no')")

        self.rows = [
            self._row("D-0401", "制度A.docx", "全部", "制度A"),
            self._row("D-0402", "制度B.pdf", "护理部主任", "制度B"),
            self._row("D-0403", "../secret.env", "全部", "路径穿越"),
            self._row("D-0404", "脚本.py", "全部", "非法格式"),
        ]
        self.ledger = root / "ledger.csv"
        self._write_ledger(self.rows)

    def tearDown(self):
        self.tmp.cleanup()

    def _row(self, doc_id, file_path, roles, title):
        return {
            "doc_id": doc_id, "family_id": "FAM-0001", "title": title,
            "original_filename": Path(file_path).name, "doc_no": "",
            "issue_date": "2026-01-01", "version_label": "v1", "status": "现行",
            "source": "本院", "doc_type": "制度", "visible_roles": roles,
            "file_path": file_path, "checksum": "x", "review_date": "2026-01-01",
        }

    def _write_ledger(self, rows):
        with open(self.ledger, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    def _copy(self, doc_id, role="护理部主任"):
        return copy_source(
            doc_id,
            role=role,
            config=self.config,
            project_root=self.root,
            documents_dir=self.docs,
            output_dir=self.out,
            ledger_path=self.ledger,
            audit_path=self.audit,
            write_log=True,
        )

    def test_project_root_relative_ledger_path(self):
        """真实台账的 file_path 是项目根相对路径(data/documents/xxx)，不能二次拼接。"""
        # 模拟真实台账：file_path 已含 data/documents/ 前缀
        (self.docs / "制度C.docx").write_bytes(b"PK\x03\x04FAKE-DOCX-C")
        rows = list(self.rows)
        rows.append(
            self._row("D-0405", "data/documents/制度C.docx", "全部", "制度C-真实路径形态")
        )
        self._write_ledger(rows)
        result = self._copy("D-0405")
        self.assertTrue(result["copied"])
        self.assertEqual(result["filename"], "D-0405.docx")
        self.assertTrue((self.out / "D-0405.docx").is_file())

    def test_happy_path_copies_docx(self):
        result = self._copy("D-0401")
        self.assertTrue(result["copied"])
        self.assertEqual(result["filename"], "D-0401.docx")
        self.assertTrue((self.out / "D-0401.docx").is_file())
        self.assertNotIn(str(self.docs), result["path"])
        self.assertNotIn(str(Path(self.tmp.name)), result["path"])

    def test_pdf_allowed(self):
        result = self._copy("D-0402", role="护理部主任")
        self.assertTrue(result["copied"])
        self.assertEqual(result["filename"], "D-0402.pdf")

    def test_illegal_doc_id_format_rejected(self):
        for bad in ("../../etc/passwd", "D-0401-C002", "D-999", "", "D-0401;rm"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self._copy(bad)

    def test_doc_id_not_in_ledger_rejected(self):
        with self.assertRaises(ValueError):
            self._copy("D-9999")

    def test_path_traversal_rejected(self):
        with self.assertRaises(ValueError):
            self._copy("D-0403")
        self.assertIn("SHOULD-NOT-LEAK", self.outside.read_text())

    def test_forbidden_suffix_rejected(self):
        with self.assertRaises(ValueError):
            self._copy("D-0404")

    def test_role_permission_enforced(self):
        with self.assertRaises(ValueError):
            self._copy("D-0402", role="临床护士")

    def test_audit_only_metadata_no_source_path(self):
        self._copy("D-0401")
        line = self.audit.read_text(encoding="utf-8").strip()
        self.assertNotIn(str(self.docs), line)
        self.assertNotIn("SHOULD-NOT-LEAK", line)
        self.assertIn("D-0401", line)

    def test_copy_is_isolated_from_source(self):
        result = self._copy("D-0401")
        target = self.out / result["filename"]
        target.write_bytes(b"MODIFIED")
        self.assertNotEqual(
            (self.docs / "制度A.docx").read_bytes(), target.read_bytes()
        )


if __name__ == "__main__":
    unittest.main()
