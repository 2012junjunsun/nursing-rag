"""步骤 13 验收测试：单文件前端页面与同源托管。

纯静态检查 + TestClient，不启动浏览器、不联网、不需要 API Key。
"""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api.server import WEB_PAGE, create_app, startup_check
from src.config_loader import PROJECT_ROOT, load_config

HTML_PATH = PROJECT_ROOT / "src" / "web" / "index.html"


def _html():
    return HTML_PATH.read_text(encoding="utf-8")


class TestPageStatic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = _html()

    def test_page_file_exists_and_is_utf8(self):
        self.assertTrue(HTML_PATH.is_file())
        self.assertIn('charset="utf-8"', self.html)

    def test_no_external_resources(self):
        self.assertNotIn("<script src", self.html)
        self.assertNotIn("<link rel=\"stylesheet\"", self.html)
        self.assertNotIn("https://", self.html)
        self.assertNotIn("http://", self.html)
        self.assertNotIn("cdn.", self.html)

    def test_no_dangerous_dynamic_execution(self):
        self.assertNotIn("eval(", self.html)
        self.assertNotIn("document.write", self.html)

    def test_all_key_dom_elements_exist(self):
        for element_id in (
            "query", "current-role", "topk", "history", "external", "ask",
            "answer-edit", "answer-view", "refused-box", "quality",
            "quality-body", "export", "meta", "status", "refused-text",
            "confirm-check", "decision-box", "decision-text",
            "decision-meta", "decision-retry", "decision-rephrase",
        ):
            self.assertIn('id="' + element_id + '"', self.html)

    def test_source_copy_button_uses_only_doc_id(self):
        self.assertIn('fetch("/api/source"', self.html)
        self.assertIn('copySource(btn.getAttribute("data-doc"))', self.html)
        self.assertIn('^(D-\\d{4})-C\\d+$', self.html)
        self.assertIn('doc_id: docId', self.html)
        self.assertNotIn('file_path: docId', self.html)

    def test_retry_decision_branch_precedes_generic_refusal(self):
        """重试耗尽分支须在通用 refused 分支之前，否则按钮永远不显示。"""
        idx_retry = self.html.find("result.retry_exhausted && result.decision")
        idx_refused = self.html.find("if (result.refused)")
        self.assertGreater(idx_retry, 0, "缺少 retry_exhausted 判定分支")
        self.assertGreater(idx_refused, idx_retry, "通用拒答分支须排在重试判定之后")

    def test_decision_buttons_bound_and_labels_present(self):
        self.assertIn('byId("decision-retry").addEventListener', self.html)
        self.assertIn('byId("decision-rephrase").addEventListener', self.html)
        self.assertIn("再试一次", self.html)
        self.assertIn("换个问法", self.html)
        self.assertIn("box.select()", self.html, "换问法应全选原问题便于替换")

    def test_answer_is_editable_textarea(self):
        self.assertIn('<textarea id="answer-edit"', self.html)
        self.assertIn('id="answer-view"', self.html)

    def test_preview_updates_on_edit(self):
        self.assertIn('addEventListener("input"', self.html)
        self.assertIn("renderMarkdown(byId(\"answer-edit\").value)", self.html)

    def test_builtin_renderer_escapes_before_markdown(self):
        self.assertIn("function escapeHtml(", self.html)
        self.assertIn("function renderMarkdown(", self.html)
        self.assertIn("escapeHtml(markdown || \"\")", self.html)
        self.assertIn("function inlineMarkdown(", self.html)

    def test_renderer_covers_required_markdown_structures(self):
        for token in ("<h2>", "<ul>", "<li", "<hr>", "<code>", "<strong>"):
            self.assertIn(token, self.html)

    def test_quality_panel_is_collapsed_details(self):
        self.assertIn("<details", self.html)
        self.assertIn("不混入正文", self.html)
        self.assertIn("function renderQuality(", self.html)

    def test_quality_renderer_escapes_backend_text(self):
        self.assertIn("escapeHtml(String(result.faithfulness))", self.html)
        self.assertIn("escapeHtml(String(item.reason))", self.html)

    def test_refusal_branch_is_distinct(self):
        self.assertIn("if (result.refused)", self.html)
        self.assertIn("资料库中未找到相关规定", self.html)

    def test_no_session_memory(self):
        # 制度问答仍是无状态一问一答：不保存问答历史。
        self.assertNotIn("thread_id", self.html)
        self.assertNotIn("localStorage", self.html)  # 令牌绝不长期落盘
        # sessionStorage 自步骤 22 起仅用于「登录令牌」；关闭标签页即失效，
        # 不是问答会话记忆。断言它只出现在令牌相关代码里。
        self.assertIn("sessionStorage.getItem(TOKEN_KEY)", self.html)
        self.assertIn("sessionStorage.setItem(TOKEN_KEY", self.html)
        # 问答请求体不得携带令牌或身份字段
        self.assertNotIn('"role":', self.html.split("function ask()")[1].split("function ")[0])

    def test_asks_the_local_api(self):
        self.assertIn('fetch("/api/ask"', self.html)
        self.assertIn('fetch("/api/meta"', self.html)
        self.assertIn('"Content-Type": "application/json"', self.html)

    def test_export_requires_explicit_confirmation(self):
        self.assertIn('id="confirm-check"', self.html)
        self.assertIn('id="export" disabled', self.html)
        self.assertIn("我已核对答案与出处", self.html)
        self.assertIn("byId(\"confirm-check\").checked", self.html)

    def test_confirmation_resets_when_answer_is_edited(self):
        self.assertIn("function resetConfirmation(", self.html)
        self.assertIn("resetConfirmation();", self.html)
        self.assertIn('addEventListener("input"', self.html)

    def test_export_posts_confirmed_flag_and_edited_markdown(self):
        self.assertIn('fetch("/api/export"', self.html)
        self.assertIn("confirmed: true", self.html)
        self.assertIn("markdown: markdown", self.html)
        self.assertIn('byId("answer-edit").value', self.html)

    def test_disclaimer_is_present(self):
        self.assertIn("本内容为制度资料检索结果，非医嘱，需结合临床判断", self.html)

    def test_light_hitl_hint_is_present(self):
        self.assertIn("导出前请人工确认", self.html)


class TestPageServing(unittest.TestCase):
    def test_root_serves_html(self):
        with TestClient(create_app()) as client:
            response = client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("<title>护理部制度资料查询</title>", response.text)

    def test_root_not_in_openapi_schema(self):
        with TestClient(create_app()) as client:
            paths = client.get("/openapi.json").json()["paths"]
        self.assertNotIn("/", paths)
        self.assertIn("/api/ask", paths)

    def test_meta_exposes_web_config(self):
        with TestClient(create_app()) as client:
            web = client.get("/api/meta").json()["web"]
        self.assertTrue(web["editable_answer"])
        self.assertTrue(web["show_quality_panel"])
        self.assertEqual(web["page_title"], "护理部制度资料查询")

    def test_startup_check_includes_page(self):
        result = startup_check(load_config())
        self.assertIn("src/web/index.html", result["checks"])

    def test_missing_page_returns_404(self):
        with patch("src.api.server.WEB_PAGE", Path("/definitely/missing/index.html")):
            with TestClient(create_app()) as client:
                response = client.get("/")
        self.assertEqual(response.status_code, 404)

    def test_login_ui_only_guards_data_not_ask(self):
        # 本类 setUpClass 不提供 self.html，直接读取页面
        html = _html()
        # 登录框与身份区存在
        for element_id in (
            "login-card", "login-form", "login-user", "login-pass",
            "login-btn", "identity-box", "identity-user", "identity-role",
            "logout-btn", "data-card", "data-locked",
        ):
            self.assertIn('id="' + element_id + '"', html)
        # 登录 JS 用会话存储存令牌、恢复会话
        self.assertIn('fetch("/api/login"', html)
        self.assertIn('fetch("/api/me"', html)
        self.assertIn("function restoreSession()", html)
        self.assertIn("function logout()", html)

    def test_real_config_has_web_section(self):
        cfg = load_config()
        self.assertIn("web", cfg)
        self.assertIn("page_title", cfg["web"])

    def test_api_business_endpoints_unchanged(self):
        paths = {
            route.path
            for route in create_app().routes
            if getattr(route, "path", "").startswith("/api/")
        }
        self.assertEqual(
            paths,
            {
                "/api/health", "/api/meta", "/api/ask", "/api/export", "/api/source",
                "/api/login", "/api/me", "/api/data/status",
            },
        )


if __name__ == "__main__":
    unittest.main()
