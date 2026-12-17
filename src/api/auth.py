"""步骤 22：本地登录认证（通路 A 身份门禁的地基）。

安全设计（全部基于 Python 标准库，不新增依赖）：

1. 密码不明文存储：用 PBKDF2-HMAC-SHA256 加盐哈希，迭代 210000 次。
   即使账号文件泄露，攻击者也需对每个账号逐一暴力破解，成本极高。
2. 令牌不可伪造：登录后签发 HMAC-SHA256 签名的令牌，密钥来自 .env 的
   AUTH_SECRET（不进版本库）。篡改负载任何一字都会导致签名校验失败。
3. 令牌有过期时间：默认 8 小时，防止令牌被截获后长期滥用。
4. 角色来自服务端：令牌里的角色由服务端账号文件签发，前端无法自选。
   数据查询权限（data:read）只授予护理部主任与护理部干事。
5. 失败不降级：账号文件损坏、密钥缺失、令牌非法一律抛错或判为未登录，
   绝不静默放行。

本模块只做"认出谁在调用"，不碰任何患者数据，符合通路 A 本地处理红线。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path

from src.config_loader import PROJECT_ROOT, load_secret

# 数据查询白名单：只有这两个角色能查病人数据出表格
DATA_READ_ROLES = frozenset({"护理部主任", "护理部干事"})
TOKEN_TTL_SECONDS = 8 * 60 * 60  # 8 小时
PBKDF2_ITERATIONS = 210_000  # OWASP 2023 建议 SHA-256 至少 600000，本机自用取折中值

DEFAULT_ACCOUNTS_PATH = PROJECT_ROOT / "config" / "accounts.json"


class AuthError(Exception):
    """认证相关异常；对外只暴露通用文案，不泄露账号是否存在。"""


class InvalidCredentialsError(AuthError):
    """用户名或密码错误。"""


class InvalidTokenError(AuthError):
    """令牌缺失、过期、签名不符或格式错误。"""


def _load_accounts(accounts_path: Path | None = None) -> dict:
    """加载账号文件；文件缺失或格式损坏直接抛错，不返回空账号表。"""
    path = accounts_path or DEFAULT_ACCOUNTS_PATH
    if not path.is_file():
        raise AuthError("账号文件不存在，请先运行 scripts/init_accounts.py")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuthError("账号文件损坏，无法解析") from exc
    if not isinstance(data, dict) or not isinstance(data.get("accounts"), list):
        raise AuthError("账号文件结构非法")
    return data


def verify_password(password: str, account: dict) -> bool:
    """用常量时间比较校验密码，防止时序攻击推断哈希前缀。"""
    try:
        salt = bytes.fromhex(account["salt"])
        expected = account["password_hash"]
        iterations = int(account.get("iterations", PBKDF2_ITERATIONS))
    except (KeyError, TypeError, ValueError) as exc:
        raise AuthError("账号记录字段缺失或非法") from exc
    actual = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, iterations
    ).hex()
    return hmac.compare_digest(actual, expected)


def _secret(secret: str | None = None) -> str:
    """取签名密钥；未配置直接抛错，绝不退化成空密钥。"""
    value = secret if secret is not None else load_secret("AUTH_SECRET")
    if not value or not value.strip():
        raise AuthError("未配置 AUTH_SECRET，请检查 config/.env")
    return value.strip()


def _b64url(data: bytes) -> str:
    """URL 安全 base64，去掉末尾等号，便于放进 HTTP 头。"""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    """还原 base64url；补齐被去掉的等号。"""
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def issue_token(
    username: str,
    role: str,
    secret: str | None = None,
    ttl_seconds: int = TOKEN_TTL_SECONDS,
    now: float | None = None,
) -> str:
    """签发令牌：负载 base64url + 句点 + HMAC 签名。

    负载含 sub(用户名)、role(角色)、exp(过期时间戳)、iat(签发时间戳)。
    角色由服务端账号文件提供，前端无法篡改（改了签名对不上）。
    """
    issued = time.time() if now is None else now
    payload = {
        "sub": username,
        "role": role,
        "iat": int(issued),
        "exp": int(issued) + ttl_seconds,
    }
    body = _b64url(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )
    signature = _b64url(
        hmac.new(
            _secret(secret).encode("utf-8"), body.encode("ascii"), hashlib.sha256
        ).digest()
    )
    return f"{body}.{signature}"


def verify_token(
    token: str,
    secret: str | None = None,
    now: float | None = None,
) -> dict:
    """校验令牌；成功返回负载字典，任何异常都抛 InvalidTokenError。"""
    if not token or not isinstance(token, str) or token.count(".") != 1:
        raise InvalidTokenError("令牌格式错误")
    body, signature = token.split(".")
    expected = _b64url(
        hmac.new(
            _secret(secret).encode("utf-8"), body.encode("ascii"), hashlib.sha256
        ).digest()
    )
    # 常量时间比较签名，避免时序攻击
    if not hmac.compare_digest(signature, expected):
        raise InvalidTokenError("令牌签名校验失败")
    try:
        payload = json.loads(_b64url_decode(body).decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise InvalidTokenError("令牌负载无法解析") from exc
    if not isinstance(payload, dict):
        raise InvalidTokenError("令牌负载结构非法")
    current = time.time() if now is None else now
    if int(payload.get("exp", 0)) <= current:
        raise InvalidTokenError("令牌已过期")
    if not payload.get("sub") or not payload.get("role"):
        raise InvalidTokenError("令牌缺少身份字段")
    return payload


def authenticate(
    username: str,
    password: str,
    accounts_path: Path | None = None,
    secret: str | None = None,
) -> tuple[str, str]:
    """校验账号密码，成功返回 (令牌, 角色)。

    用户名不存在与密码错误返回同一异常，避免暴露账号枚举信息。
    """
    data = _load_accounts(accounts_path)
    matched = None
    for account in data["accounts"]:
        if isinstance(account, dict) and account.get("username") == username:
            matched = account
            break
    # 即使用户名不存在也算一次哈希，抹平时序差异
    if matched is None:
        dummy_salt = secrets.token_bytes(16)
        hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), dummy_salt, PBKDF2_ITERATIONS
        )
        raise InvalidCredentialsError("用户名或密码错误")
    if not verify_password(password, matched):
        raise InvalidCredentialsError("用户名或密码错误")
    role = str(matched.get("role", "")).strip()
    if not role:
        raise AuthError("账号记录缺少角色")
    return issue_token(username, role, secret=secret), role


def can_read_data(role: str) -> bool:
    """数据查询权限判定：只有主任与干事为 True。"""
    return role in DATA_READ_ROLES
