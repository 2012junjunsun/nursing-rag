"""步骤 22 验收测试：登录认证与角色门禁。

全部用临时账号文件 + 注入密钥，不依赖真实 .env、不发网络请求、不碰患者数据。
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from src.api import auth
from src.api.server import create_app
from src.config_loader import load_config

SECRET = "unit-test-secret-do-not-use-in-prod"


def _make_accounts(path: Path, password: str = "Pass@1234") -> None:
    salt = bytes.fromhex("11" * 16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, 1000  # 测试用低迭代，加快速度
    ).hex()
    accounts = [
        {
            "username": "director",
            "display_name": "护理部主任",
            "role": "护理部主任",
            "salt": salt.hex(),
            "password_hash": digest,
            "iterations": 1000,
        },
        {
            "username": "nurse",
            "display_name": "临床护士",
            "role": "临床护士",
            "salt": salt.hex(),
            "password_hash": digest,
            "iterations": 1000,
        },
    ]
    path.write_text(
        json.dumps({"version": "1.0", "accounts": accounts}, ensure_ascii=False),
        encoding="utf-8",
    )


class TestAuthCore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.accounts = Path(self.tmp.name) / "accounts.json"
        _make_accounts(self.accounts)

    def tearDown(self):
        self.tmp.cleanup()

    def test_correct_password_issues_verifiable_token(self):
        token, role = auth.authenticate(
            "director", "Pass@1234", accounts_path=self.accounts, secret=SECRET
        )
        self.assertEqual(role, "护理部主任")
        payload = auth.verify_token(token, secret=SECRET)
        self.assertEqual(payload["sub"], "director")
        self.assertEqual(payload["role"], "护理部主任")
        self.assertGreater(payload["exp"], payload["iat"])

    def test_wrong_password_rejected(self):
        with self.assertRaises(auth.InvalidCredentialsError):
            auth.authenticate("director", "wrong", accounts_path=self.accounts, secret=SECRET)

    def test_unknown_user_same_error_as_wrong_password(self):
        """用户名不存在与密码错误返回同一异常，防账号枚举。"""
        with self.assertRaises(auth.InvalidCredentialsError):
            auth.authenticate("ghost", "Pass@1234", accounts_path=self.accounts, secret=SECRET)

    def test_tampered_token_rejected(self):
        token, _ = auth.authenticate(
            "director", "Pass@1234", accounts_path=self.accounts, secret=SECRET
        )
        body, sig = token.split(".")
        tampered_body = body[:-2] + ("aa" if not body.endswith("aa") else "bb")
        with self.assertRaises(auth.InvalidTokenError):
            auth.verify_token(f"{tampered_body}.{sig}", secret=SECRET)

    def test_token_signed_with_other_secret_rejected(self):
        token, _ = auth.authenticate(
            "director", "Pass@1234", accounts_path=self.accounts, secret=SECRET
        )
        with self.assertRaises(auth.InvalidTokenError):
            auth.verify_token(token, secret="another-secret")

    def test_expired_token_rejected(self):
        token = auth.issue_token(
            "director", "护理部主任", secret=SECRET, ttl_seconds=-1, now=1000
        )
        with self.assertRaises(auth.InvalidTokenError):
            auth.verify_token(token, secret=SECRET, now=2000)

    def test_malformed_token_rejected(self):
        for bad in ("", "abc", "a.b.c", "onlybody"):
            with self.subTest(bad=bad), self.assertRaises(auth.InvalidTokenError):
                auth.verify_token(bad, secret=SECRET)

    def test_missing_account_file_raises(self):
        with self.assertRaises(auth.AuthError):
            auth._load_accounts(Path(self.tmp.name) / "missing.json")

    def test_data_read_role_only_for_director_and_secretary(self):
        self.assertTrue(auth.can_read_data("护理部主任"))
        self.assertTrue(auth.can_read_data("护理部干事"))
        self.assertFalse(auth.can_read_data("护士长"))
        self.assertFalse(auth.can_read_data("临床护士"))
        self.assertFalse(auth.can_read_data(""))


class TestLoginApi(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.accounts = Path(self.tmp.name) / "accounts.json"
        _make_accounts(self.accounts)
        self.cfg = dict(load_config())

    def tearDown(self):
        self.tmp.cleanup()

    def _app(self):
        # 注入桩客户端与 pipeline，避免真实模型；认证模块用 patch 指向临时账号与密钥
        from src.generation.llm_client import StubLLM

        return create_app(
            llm_client=StubLLM(),
            pipeline=lambda q, **k: {},
            config=self.cfg,
        )

    def _login(self, client, username, password="Pass@1234"):
        # patch 账号路径与密钥来源，让真实 authenticate() 用测试数据，
        # 而不是 patch 函数本身（那会导致 side_effect 里递归调用自身）。
        with mock.patch.object(auth, "DEFAULT_ACCOUNTS_PATH", self.accounts), \
             mock.patch.object(auth, "_secret", return_value=SECRET):
            return client.post(
                "/api/login", json={"username": username, "password": password}
            )

    def test_login_success_returns_token_without_password(self):
        with TestClient(self._app()) as client:
            response = self._login(client, "director")
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertTrue(data["token"])
            self.assertEqual(data["role"], "护理部主任")
            self.assertTrue(data["can_read_data"])
            self.assertNotIn("password", json.dumps(data).lower())

    def test_login_wrong_password_returns_401(self):
        with TestClient(self._app()) as client:
            response = self._login(client, "director", password="wrong")
            self.assertEqual(response.status_code, 401)

    def test_director_can_access_data_status(self):
        with TestClient(self._app()) as client:
            token = self._login(client, "director").json()["token"]
            # patch 密钥来源，让真实 verify_token 用测试密钥校验（不 patch 函数本身）
            with mock.patch.object(auth, "_secret", return_value=SECRET):
                response = client.get(
                    "/api/data/status", headers={"Authorization": f"Bearer {token}"}
                )
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.json()["allowed"])

    def test_nurse_cannot_access_data_status(self):
        with TestClient(self._app()) as client:
            token = self._login(client, "nurse").json()["token"]
            with mock.patch.object(auth, "_secret", return_value=SECRET):
                response = client.get(
                    "/api/data/status", headers={"Authorization": f"Bearer {token}"}
                )
            self.assertEqual(response.status_code, 403)
            self.assertIn("无权", response.json()["detail"])

    def test_no_token_returns_401(self):
        with TestClient(self._app()) as client:
            response = client.get("/api/data/status")
            self.assertEqual(response.status_code, 401)

    def test_me_without_token_returns_logged_out(self):
        with TestClient(self._app()) as client:
            response = client.get("/api/me")
            self.assertEqual(response.status_code, 200)
            self.assertFalse(response.json()["logged_in"])


if __name__ == "__main__":
    unittest.main()
