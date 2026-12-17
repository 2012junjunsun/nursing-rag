"""步骤 14 验收测试：POST /api/export 端点与人工确认双校验。"""

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.server import (
    EXPORT_RATE_LIMIT,
    EXPORT_RATE_WINDOW_SECONDS,
    _check_export_rate,
    create_app,
)
from src.config_loader import load_config
from src.generation.llm_client import StubLLM
from src.generation.prompt_builder import DISCLAIMER_TEXT

SAMPLE_MARKDOWN = (
    "## 查询\n\n测试问题\n\n"
    "## 事实（原文依据）\n\n"
    "- Braden 评分 ≤ 12 分列为高危，需每班复评并记录。\n"
    "  - 出处：`D-0088-C007`；原文：≤ 12 分｜高危｜每班复评并记录\n\n"
    "## 归纳提示（基于资料归纳，非原文直接表述）\n\n"
    "- 建议把每班复评列为重点核查环节。\n"
    "  - 依据：`D-0088-C007`；原文：每班复评\n\n"
    "---\n\n" + DISCLAIMER_TEXT
)


class TestExportEndpoint(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name) / "out"
        self.audit = Path(self.tmp.name) / "export_audit.jsonl"
        cfg = dict(load_config())
        cfg["paths"] = dict(cfg["paths"])
        cfg["paths"]["output"] = str(self.out)
        cfg["export"] = dict(cfg["export"])
        cfg["export"]["audit_log"] = str(self.audit)
        self.app = create_app(llm_client=StubLLM(), config=cfg)

    def tearDown(self):
        self.tmp.cleanup()

    def _post(self, payload):
        with TestClient(self.app) as client:
            return client.post("/api/export", json=payload)

    def test_confirmed_false_returns_422(self):
        response = self._post(
            {"markdown": SAMPLE_MARKDOWN, "confirmed": False}
        )
        self.assertEqual(response.status_code, 422)
        self.assertIn("人工确认", response.json()["detail"])

    def test_missing_confirmed_returns_422(self):
        response = self._post({"markdown": SAMPLE_MARKDOWN})
        self.assertEqual(response.status_code, 422)

    def test_empty_markdown_returns_422(self):
        response = self._post({"markdown": "", "confirmed": True})
        self.assertEqual(response.status_code, 422)

    def test_confirmed_true_saves_file_and_returns_metadata(self):
        response = self._post(
            {"markdown": SAMPLE_MARKDOWN, "confirmed": True, "query": "测试问题"}
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["saved"])
        self.assertTrue(body["path"].startswith("output/"))
        self.assertTrue(body["filename"].endswith(".docx"))
        self.assertGreater(body["bytes"], 0)
        self.assertTrue((self.out / body["filename"]).is_file())

    def test_stripped_line_count_is_reported(self):
        body = self._post(
            {"markdown": SAMPLE_MARKDOWN, "confirmed": True}
        ).json()
        self.assertGreaterEqual(body["stripped_lines"], 2)

    def test_response_is_json_not_file_stream(self):
        with TestClient(self.app) as client:
            response = client.post(
                "/api/export",
                json={"markdown": SAMPLE_MARKDOWN, "confirmed": True},
            )
        self.assertIn("application/json", response.headers["content-type"])
        self.assertNotIn("attachment", response.headers.get(
            "content-disposition", ""
        ))

    def test_response_does_not_expose_absolute_disk_path(self):
        body = self._post(
            {"markdown": SAMPLE_MARKDOWN, "confirmed": True}
        ).json()
        serialized = json.dumps(body, ensure_ascii=False)
        self.assertNotIn("D:\\", serialized)
        self.assertNotIn("D:/", serialized)
        self.assertNotIn(self.tmp.name, serialized)

    def test_audit_log_contains_only_metadata(self):
        self._post({"markdown": SAMPLE_MARKDOWN, "confirmed": True})
        content = self.audit.read_text(encoding="utf-8")
        record = json.loads(content.strip().splitlines()[0])
        self.assertIn("query_sha256_12", record)
        self.assertTrue(record["aigc_marked"])
        self.assertNotIn("Braden", content)

    def test_endpoint_is_in_openapi_schema(self):
        with TestClient(self.app) as client:
            paths = client.get("/openapi.json").json()["paths"]
        self.assertIn("/api/export", paths)

    def test_message_points_to_output_directory(self):
        body = self._post(
            {"markdown": SAMPLE_MARKDOWN, "confirmed": True}
        ).json()
        self.assertIn("output/", body["message"])

    def test_export_rate_limit_returns_429_after_limit(self):
        payload = {"markdown": SAMPLE_MARKDOWN, "confirmed": True}
        with TestClient(self.app) as client:
            for _ in range(EXPORT_RATE_LIMIT):
                self.assertEqual(
                    client.post("/api/export", json=payload).status_code, 200
                )
            limited = client.post("/api/export", json=payload)
        self.assertEqual(limited.status_code, 429)
        self.assertIn("导出过于频繁", limited.json()["detail"])

    def test_rate_limit_state_is_per_app_instance(self):
        """速率状态挂在 app.state，不同应用实例互不影响。"""
        state = {}
        _check_export_rate(state, "client-a", now=1000.0)
        self.assertEqual(len(state["client-a"]), 1)
        self.assertEqual(len(create_app(llm_client=StubLLM()).state.export_hits), 0)
        self.assertEqual(len(self.app.state.export_hits), 0)

    def test_rate_limit_window_expiry_resets_counter(self):
        """窗口外的记录会被裁剪，过期后可再次导出。"""
        state = {}
        for i in range(EXPORT_RATE_LIMIT):
            _check_export_rate(state, "client-a", now=1000.0 + i)
        with self.assertRaises(Exception) as ctx:
            _check_export_rate(state, "client-a", now=1000.0 + EXPORT_RATE_LIMIT)
        self.assertEqual(getattr(ctx.exception, "status_code", None), 429)
        last = 1000.0 + EXPORT_RATE_LIMIT - 1
        _check_export_rate(
            state, "client-a", now=last + EXPORT_RATE_WINDOW_SECONDS + 1
        )
        self.assertEqual(len(state["client-a"]), 1)


if __name__ == "__main__":
    unittest.main()
