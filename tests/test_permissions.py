"""步骤 15 验收测试：服务端固定角色与文档可见权限收口。

覆盖四层：

1. 角色解析：`.env` 优先、`config.yaml` 默认回退、非法/空角色一律抛错。
2. API：`/api/ask` 不再接受客户端角色，响应带 `role_used` 便于审计。
3. 前端：角色改为只读展示，请求体不再携带 `role`。
4. 边界：患者数据范围权限按决策留到通路 A，本步只做标记不搭空架子。

全部注入桩 pipeline / 桩客户端；不联网、不需要 Key、不加载云端模型。
"""

import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api.permissions import (
    DEFAULT_ALLOWED_ROLES,
    allowed_roles,
    resolve_role,
    validate_role,
)
from src.api.server import AskRequest, create_app, default_pipeline
from src.config_loader import PROJECT_ROOT, load_config
from src.generation.llm_client import StubLLM
from src.generation.prompt_builder import _demo_result, build_prompt

HTML_PATH = PROJECT_ROOT / "src" / "web" / "index.html"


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


class TestRoleResolution(unittest.TestCase):
    """角色解析纯函数：不涉及 HTTP，也不读真实 .env（用 patch 隔离）。"""

    def setUp(self):
        self.cfg = load_config()

    def test_real_config_declares_four_allowed_roles(self):
        self.assertEqual(
            set(allowed_roles(self.cfg)), set(DEFAULT_ALLOWED_ROLES)
        )
        self.assertEqual(len(allowed_roles(self.cfg)), 4)

    def test_real_config_default_role_is_permitted(self):
        default = self.cfg["permissions"]["default_role"]
        self.assertEqual(validate_role(default, self.cfg), default)

    def test_allowed_roles_reads_injected_config(self):
        cfg = {"permissions": {"allowed_roles": ["主任", "干事"]}}
        self.assertEqual(allowed_roles(cfg), ("主任", "干事"))

    def test_allowed_roles_falls_back_to_constant(self):
        self.assertEqual(allowed_roles({}), DEFAULT_ALLOWED_ROLES)
        self.assertEqual(
            allowed_roles({"permissions": {"allowed_roles": []}}),
            DEFAULT_ALLOWED_ROLES,
        )

    def test_validate_role_accepts_permitted_role(self):
        self.assertEqual(validate_role("护士长", self.cfg), "护士长")

    def test_validate_role_strips_whitespace(self):
        self.assertEqual(validate_role("  临床护士  ", self.cfg), "临床护士")

    def test_validate_role_rejects_empty_string(self):
        with self.assertRaises(ValueError):
            validate_role("", self.cfg)

    def test_validate_role_rejects_whitespace_only(self):
        with self.assertRaises(ValueError):
            validate_role("   ", self.cfg)

    def test_validate_role_rejects_none(self):
        with self.assertRaises(ValueError):
            validate_role(None, self.cfg)

    def test_validate_role_rejects_unlisted_role(self):
        with self.assertRaises(ValueError):
            validate_role("实习护士", self.cfg)

    def test_validate_role_error_mentions_no_empty_role_bypass(self):
        with self.assertRaisesRegex(ValueError, "禁止以空角色绕过权限过滤"):
            validate_role("", self.cfg)

    def test_resolve_role_uses_config_default_when_env_empty(self):
        with patch("src.api.permissions.load_secret", return_value=""):
            role, source = resolve_role(self.cfg)
        self.assertEqual(role, self.cfg["permissions"]["default_role"])
        self.assertEqual(source, "config_default")

    def test_resolve_role_prefers_env_over_config(self):
        with patch("src.api.permissions.load_secret", return_value="护士长"):
            role, source = resolve_role(self.cfg)
        self.assertEqual(role, "护士长")
        self.assertEqual(source, "env")

    def test_resolve_role_rejects_illegal_env_role(self):
        """非法 .env 角色必须抛错，绝不静默降级成「无角色」。"""
        with patch("src.api.permissions.load_secret", return_value="实习护士"):
            with self.assertRaisesRegex(ValueError, "不在允许集合"):
                resolve_role(self.cfg)

    def test_resolve_role_ignores_whitespace_only_env(self):
        with patch("src.api.permissions.load_secret", return_value="   "):
            role, source = resolve_role(self.cfg)
        self.assertEqual(source, "config_default")
        self.assertTrue(role)

    def test_resolve_role_rejects_illegal_config_default(self):
        cfg = dict(self.cfg)
        cfg["permissions"] = dict(
            self.cfg["permissions"], default_role="未登记角色"
        )
        with patch("src.api.permissions.load_secret", return_value=""):
            with self.assertRaisesRegex(ValueError, "不在允许集合"):
                resolve_role(cfg)

    def test_resolve_role_source_is_env_when_set(self):
        with patch("src.api.permissions.load_secret", return_value="  护理部干事 "):
            role, source = resolve_role(self.cfg)
        self.assertEqual((role, source), ("护理部干事", "env"))


class TestRoleInApi(unittest.TestCase):
    """API 层：客户端无法自选角色，服务端角色贯穿检索与响应。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = dict(load_config())
        self.cfg["answer"] = dict(self.cfg["answer"])
        self.cfg["answer"]["audit_log"] = str(
            Path(self.tmp.name) / "audit.jsonl"
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _app(self, *, pipeline=None, llm_client=None):
        return create_app(
            llm_client=StubLLM() if llm_client is None else llm_client,
            pipeline=pipeline or _pipeline(),
            config=self.cfg,
        )

    def test_health_reports_current_role_and_source(self):
        with TestClient(self._app()) as client:
            body = client.get("/api/health").json()
        self.assertEqual(body["current_role"], self.cfg["permissions"]["default_role"])
        self.assertIn(body["role_source"], ("env", "config_default"))

    def test_meta_reports_role_and_allowed_roles(self):
        with TestClient(self._app()) as client:
            body = client.get("/api/meta").json()
        self.assertEqual(body["current_role"], self.cfg["permissions"]["default_role"])
        self.assertEqual(set(body["allowed_roles"]), set(DEFAULT_ALLOWED_ROLES))
        self.assertIn("role_source", body)

    def test_meta_marks_patient_scope_deferred(self):
        with TestClient(self._app()) as client:
            body = client.get("/api/meta").json()
        self.assertEqual(
            body["patient_data_scope_control"], "deferred_to_track_a"
        )

    def test_ask_response_includes_role_used(self):
        with TestClient(self._app()) as client:
            body = client.post("/api/ask", json={"query": "评分阈值"}).json()
        self.assertEqual(body["role_used"], self.cfg["permissions"]["default_role"])

    def test_ask_ignores_client_supplied_role(self):
        seen = {}

        def pipeline(query, **kwargs):
            seen.update(kwargs)
            return _demo_bundle(query=query)

        app = self._app(pipeline=pipeline)
        with TestClient(app) as client:
            client.post(
                "/api/ask", json={"query": "评分阈值", "role": "临床护士"}
            )
        self.assertEqual(seen["role"], app.state.current_role)
        self.assertNotEqual(seen["role"], "临床护士")

    def test_ask_request_has_no_role_field(self):
        self.assertNotIn("role", AskRequest.model_fields)

    def test_ask_request_ignores_extra_role_field(self):
        request = AskRequest(query="评分阈值", role="临床护士")
        self.assertFalse(hasattr(request, "role"))

    def test_create_app_rejects_illegal_env_role(self):
        """非法服务端角色必须拒绝启动，而不是以空角色放行全部文档。"""
        with patch("src.api.permissions.load_secret", return_value="实习护士"):
            with self.assertRaisesRegex(ValueError, "不在允许集合"):
                create_app(config=self.cfg, llm_client=StubLLM())

    def test_create_app_uses_env_role_when_set(self):
        with patch("src.api.permissions.load_secret", return_value="护士长"):
            app = create_app(config=self.cfg, llm_client=StubLLM())
        self.assertEqual(app.state.current_role, "护士长")
        self.assertEqual(app.state.role_source, "env")

    def test_default_pipeline_never_passes_empty_role(self):
        """直接调用编排函数且未传 role 时，也要用服务端角色兜底。"""
        seen = {}

        class FakeSearcher:
            def search(self, query, **kwargs):
                seen.update(kwargs)
                return {"refused": True, "query": query}

        with ExitStack() as stack:
            stack.enter_context(
                patch("src.api.permissions.load_secret", return_value="")
            )
            stack.enter_context(
                patch("src.retrieval.hybrid_search.HybridSearcher", FakeSearcher)
            )
            stack.enter_context(
                patch(
                    "src.retrieval.rerank.rerank_results",
                    side_effect=lambda result, **kw: result,
                )
            )
            stack.enter_context(
                patch("src.api.server.build_prompt", side_effect=lambda r: {"ok": True})
            )
            result = default_pipeline("测试问题", role=None)

        self.assertEqual(result, {"ok": True})
        self.assertTrue(seen.get("role"), "绝不能把空角色传给 role_allowed()")
        self.assertIn(seen["role"], allowed_roles(self.cfg))

    def test_api_business_endpoints_unchanged(self):
        paths = {
            route.path
            for route in self._app().routes
            if getattr(route, "path", "").startswith("/api/")
        }
        self.assertEqual(
            paths,
            {
                "/api/health", "/api/meta", "/api/ask", "/api/export", "/api/source",
                "/api/login", "/api/me", "/api/data/status",
            },
        )

    def test_health_and_meta_never_leak_secret_values(self):
        """只禁止密钥「值」外泄；健康检查里的「DEEPSEEK_API_KEY 未配置」是名称提示。"""
        with TestClient(self._app()) as client:
            health = client.get("/api/health").json()
            meta = client.get("/api/meta").json()
        health_text = json.dumps(health, ensure_ascii=False)
        meta_text = json.dumps(meta, ensure_ascii=False).lower()
        self.assertNotIn("your_api_key_here", health_text)
        self.assertNotIn("your_api_key_here", meta_text)
        self.assertNotIn("api_key", meta_text)
        self.assertIsInstance(health["llm_key_configured"], bool)


class TestRoleInFrontend(unittest.TestCase):
    """前端：角色只读展示，不再提供下拉框，也不再提交 role 字段。"""

    @classmethod
    def setUpClass(cls):
        cls.html = HTML_PATH.read_text(encoding="utf-8")

    def test_no_role_selector_exists(self):
        self.assertNotIn('<select id="role"', self.html)
        self.assertNotIn('byId("role")', self.html)

    def test_readonly_role_element_exists(self):
        self.assertIn('id="current-role"', self.html)
        self.assertIn("服务端固定，不可修改", self.html)
        self.assertIn("role-readonly", self.html)

    def test_payload_never_contains_role(self):
        self.assertNotIn("payload.role", self.html)
        self.assertNotIn('"role":', self.html)

    def test_role_is_rendered_from_meta(self):
        self.assertIn("meta.current_role", self.html)
        self.assertIn("meta.role_source", self.html)
        self.assertIn('byId("current-role").textContent', self.html)


if __name__ == "__main__":
    unittest.main()
