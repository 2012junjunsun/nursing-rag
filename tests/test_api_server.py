"""步骤 12 验收测试：FastAPI 最小三端点。

全部注入桩 pipeline 与桩 llm_client，不加载索引/模型、不联网、不需要 Key。
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api.server import create_app, startup_check
from src.config_loader import load_config
from src.generation.llm_client import StubLLM
from src.generation.prompt_builder import _demo_result, build_prompt


def _demo_bundle(**overrides):
    bundle = build_prompt(
        _demo_result(), known_chunk_ids={"D-0088-C007"}, enrich=False
    )
    bundle.update(overrides)
    return bundle


def _pipeline(**overrides):
    def run(query, **kwargs):
        return _demo_bundle(query=query, **overrides)

    return run


class TestApiServer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = dict(load_config())
        self.cfg["answer"] = dict(self.cfg["answer"])
        self.cfg["answer"]["audit_log"] = str(
            Path(self.tmp.name) / "audit.jsonl"
        )
        self.audit_path = Path(self.tmp.name) / "audit.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def _app(self, *, pipeline=None, llm_client=None, strict=False):
        return create_app(
            llm_client=StubLLM() if llm_client is None else llm_client,
            pipeline=pipeline or _pipeline(),
            config=self.cfg,
            strict=strict,
        )

    def test_business_endpoints_match_expected_set(self):
        app = self._app()
        paths = {
            route.path
            for route in app.routes
            if getattr(route, "path", "").startswith("/api/")
        }
        self.assertEqual(
            paths,
            {
                "/api/health", "/api/meta", "/api/ask", "/api/export", "/api/source",
                "/api/login", "/api/me", "/api/data/status",
            },
        )

    def test_meta_returns_versions_without_secrets(self):
        with TestClient(self._app()) as client:
            response = client.get("/api/meta")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["prompt_version"], "0.1.0")
        self.assertEqual(body["answer_version"], "0.1.0")
        self.assertIn("llm_model", body)
        self.assertIn("output_schema_required", body)
        self.assertNotIn("your_api_key_here", json.dumps(body, ensure_ascii=False))
        self.assertNotIn("api_key", json.dumps(body, ensure_ascii=False).lower())

    def test_meta_reports_stub_mode(self):
        with TestClient(self._app()) as client:
            body = client.get("/api/meta").json()
        self.assertEqual(body["llm_mode"], "stub")

    def test_health_reports_checks_and_no_key_value(self):
        with TestClient(self._app()) as client:
            response = client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertIn("status", body)
        self.assertIn("checks", body)
        self.assertIn("llm_key_configured", body)
        self.assertNotIn(
            "your_api_key_here", json.dumps(body, ensure_ascii=False)
        )

    def test_ask_returns_full_answer_dict(self):
        with TestClient(self._app()) as client:
            response = client.post(
                "/api/ask", json={"query": "高危患者的评分阈值"}
            )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertFalse(body["refused"])
        self.assertEqual(body["faithfulness"], 1.0)
        self.assertEqual(len(body["claims"]), 2)
        self.assertIn("## 事实（原文依据）", body["answer_markdown"])
        self.assertIn("audit", body)

    def test_ask_refusal_returns_200_with_refused_true(self):
        app = self._app(
            pipeline=_pipeline(
                refused=True,
                should_call_llm=False,
                reason="相似度低于阈值",
                refusal_text="资料库中未找到相关规定。",
            )
        )
        with TestClient(app) as client:
            response = client.post("/api/ask", json={"query": "无关问题"})
        self.assertEqual(response.status_code, 200, "业务拒答不应是 4xx/5xx")
        self.assertTrue(response.json()["refused"])
        self.assertIn("未找到相关规定", response.json()["answer_markdown"])

    def test_ask_passes_retry_exhausted_decision_to_client(self):
        """重试耗尽的决策字段须经 API 原样透传，供前端展示按钮。"""

        class AlwaysFail:
            model = "fake"
            is_stub = False

            def __init__(self):
                self.calls = 0

            def generate(self, prompt: str) -> str:
                self.calls += 1
                return "not json"

        client_stub = AlwaysFail()
        self.cfg["answer"]["max_retries"] = 2
        app = create_app(
            llm_client=client_stub, pipeline=_pipeline(), config=self.cfg
        )
        with TestClient(app) as client:
            response = client.post("/api/ask", json={"query": "测试重试耗尽"})
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["refused"])
        self.assertTrue(body["retry_exhausted"])
        self.assertEqual(client_stub.calls, 3)
        self.assertTrue(body["decision"]["required"])
        self.assertIn("rephrase", body["decision"]["options"])

    def test_ask_passes_options_to_pipeline(self):
        seen = {}

        def pipeline(query, **kwargs):
            seen.update(kwargs)
            seen["query"] = query
            return _demo_bundle(query=query)

        app = self._app(pipeline=pipeline)
        with TestClient(app) as client:
            client.post(
                "/api/ask",
                json={
                    "query": "  压疮预防制度  ",
                    # 步骤 15 起客户端提交的 role 一律被忽略，保留它只为验证不可越权
                    "role": "临床护士",
                    "top_k": 3,
                    "include_history": True,
                    "include_external": True,
                },
            )
        self.assertEqual(seen["query"], "压疮预防制度")
        self.assertEqual(seen["role"], app.state.current_role)
        self.assertEqual(seen["top_k"], 3)
        self.assertTrue(seen["include_history"])
        self.assertTrue(seen["include_external"])

    def test_ask_blank_query_returns_400(self):
        with TestClient(self._app()) as client:
            response = client.post("/api/ask", json={"query": "   "})
        self.assertEqual(response.status_code, 400)

    def test_ask_missing_query_returns_422(self):
        with TestClient(self._app()) as client:
            response = client.post("/api/ask", json={})
        self.assertEqual(response.status_code, 422)

    def test_ask_invalid_top_k_returns_422(self):
        with TestClient(self._app()) as client:
            response = client.post(
                "/api/ask", json={"query": "测试", "top_k": 99}
            )
        self.assertEqual(response.status_code, 422)

    def test_ask_overlong_query_returns_422(self):
        with TestClient(self._app()) as client:
            response = client.post(
                "/api/ask", json={"query": "甲" * 501}
            )
        self.assertEqual(response.status_code, 422)

    def test_pipeline_failure_returns_500_without_stack(self):
        def broken(query, **kwargs):
            raise RuntimeError("内部敏感路径 D:/护理部rag/data/patient/x")

        with TestClient(self._app(pipeline=broken)) as client:
            response = client.post("/api/ask", json={"query": "测试"})
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("data/patient", json.dumps(response.json()))

    def test_gate_failure_returns_422(self):
        app = self._app(pipeline=_pipeline(should_call_llm=False))
        with TestClient(app) as client:
            response = client.post("/api/ask", json={"query": "测试"})
        self.assertEqual(response.status_code, 422)

    def test_missing_api_key_returns_503(self):
        app = create_app(
            llm_client=None, pipeline=_pipeline(), config=self.cfg
        )
        with patch(
            "src.generation.llm_client.load_secret",
            return_value="your_api_key_here",
        ):
            with TestClient(app) as client:
                response = client.post("/api/ask", json={"query": "测试"})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn(
            "your_api_key_here", json.dumps(response.json(), ensure_ascii=False)
        )

    def test_cors_not_enabled_by_default(self):
        with TestClient(self._app()) as client:
            response = client.get(
                "/api/meta", headers={"Origin": "http://example.invalid"}
            )
        self.assertNotIn("access-control-allow-origin", response.headers)

    def test_audit_log_written_to_configured_absolute_path(self):
        with TestClient(self._app()) as client:
            client.post("/api/ask", json={"query": "测试"})
        self.assertTrue(self.audit_path.is_file())
        record = json.loads(
            self.audit_path.read_text(encoding="utf-8").strip().splitlines()[0]
        )
        self.assertIn("faithfulness", record)

    def test_strict_startup_raises_when_files_missing(self):
        broken_health = {
            "ok": False,
            "checks": {},
            "errors": ["data/index/faiss.index"],
            "warnings": [],
            "llm_key_configured": False,
        }
        with patch("src.api.server.startup_check", return_value=broken_health):
            with self.assertRaisesRegex(RuntimeError, "启动自检未通过"):
                create_app(config=self.cfg, strict=True, llm_client=StubLLM())

    def test_startup_check_reports_missing_files(self):
        with patch("src.api.server.PROJECT_ROOT", Path(self.tmp.name)):
            result = startup_check(self.cfg)
        self.assertFalse(result["ok"])
        self.assertTrue(result["errors"])
        self.assertNotIn(
            "your_api_key_here", json.dumps(result, ensure_ascii=False)
        )

    def test_real_config_has_api_section(self):
        cfg = load_config()
        self.assertEqual(cfg["api"]["host"], "127.0.0.1")
        self.assertEqual(cfg["api"]["cors_origins"], [])
        self.assertTrue(cfg["api"]["strict_startup"])

    def test_openapi_schema_is_available(self):
        with TestClient(self._app()) as client:
            response = client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)
        self.assertIn("/api/ask", response.json()["paths"])

    def test_source_endpoint_rejects_illegal_doc_id(self):
        with TestClient(self._app()) as client:
            response = client.post("/api/source", json={"doc_id": "../../secret"})
        self.assertEqual(response.status_code, 422)

    def test_source_endpoint_uses_server_role_not_client(self):
        with patch("src.api.server.copy_source", return_value={
            "copied": True, "doc_id": "D-0406", "title": "x",
            "path": "output/source_copies/D-0406.docx", "filename": "D-0406.docx",
            "bytes": 1, "sha256_12": "abc", "message": "ok",
        }) as mocked:
            with TestClient(self._app()) as client:
                response = client.post(
                    "/api/source",
                    json={"doc_id": "D-0406", "role": "护理部主任"},
                )
        self.assertEqual(response.status_code, 200)
        _, kwargs = mocked.call_args
        self.assertEqual(kwargs["role"], "护理部主任")
        self.assertIn("path", response.json())
        self.assertNotIn("D:\\", response.json()["path"])


if __name__ == "__main__":
    unittest.main()
