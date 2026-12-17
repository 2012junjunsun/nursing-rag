"""生成 4 个预置登录账号与认证密钥（仅在首次上线运行一次）。

用法：
    .venv/Scripts/python.exe scripts/init_accounts.py

行为：
- 生成 config/accounts.json：4 个账号，密码 PBKDF2 加盐哈希，绝不存明文。
- 若 config/.env 无 AUTH_SECRET，追加一行随机密钥。
- 初始密码只在终端显示一次，请在生成后立即分发并妥善保存。
- 重复运行会覆盖账号文件并重置所有密码（有二次确认）。
"""

from __future__ import annotations

import hashlib
import json
import secrets
import string
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api.auth import PBKDF2_ITERATIONS  # noqa: E402
from src.config_loader import PROJECT_ROOT  # noqa: E402

ACCOUNTS_PATH = PROJECT_ROOT / "config" / "accounts.json"
ENV_PATH = PROJECT_ROOT / "config" / ".env"

# 4 个预置账号：用户名固定，角色取自权限白名单
PRESET = [
    {"username": "director", "display_name": "护理部主任", "role": "护理部主任"},
    {"username": "secretary", "display_name": "护理部干事", "role": "护理部干事"},
    {"username": "headnurse", "display_name": "护士长", "role": "护士长"},
    {"username": "nurse", "display_name": "临床护士", "role": "临床护士"},
]


def random_password(length: int = 14) -> str:
    """生成强随机密码：大小写字母 + 数字 + 符号，保证各类至少一个。"""
    alphabet = string.ascii_letters + string.digits + "!@#$%^&*"
    chars = [
        secrets.choice(string.ascii_lowercase),
        secrets.choice(string.ascii_uppercase),
        secrets.choice(string.digits),
        secrets.choice("!@#$%^&*"),
    ]
    chars += [secrets.choice(alphabet) for _ in range(length - 4)]
    secrets.SystemRandom().shuffle(chars)
    return "".join(chars)


def hash_password(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    ).hex()


def ensure_auth_secret() -> bool:
    """确保 .env 有 AUTH_SECRET；返回是否新写入。"""
    lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
    if any(line.strip().startswith("AUTH_SECRET") for line in lines):
        return False
    secret = secrets.token_urlsafe(48)
    with ENV_PATH.open("a", encoding="utf-8") as handle:
        handle.write(f"\n# 登录令牌签名密钥（随机生成，勿泄露或删除）\nAUTH_SECRET = {secret}\n")
    return True


def main() -> None:
    if ACCOUNTS_PATH.exists():
        answer = input("accounts.json 已存在，重跑将重置全部密码。确认继续？输入 yes：")
        if answer.strip().lower() != "yes":
            print("已取消，未做任何改动。")
            return

    accounts = []
    print("=" * 68)
    print("初始密码（仅显示这一次，请立即保存并分发）")
    print("=" * 68)
    for preset in PRESET:
        password = random_password()
        salt = secrets.token_bytes(16)
        accounts.append({
            "username": preset["username"],
            "display_name": preset["display_name"],
            "role": preset["role"],
            "salt": salt.hex(),
            "password_hash": hash_password(password, salt),
            "iterations": PBKDF2_ITERATIONS,
        })
        print(f"  {preset['display_name']:<8} 用户名: {preset['username']:<10} 密码: {password}")

    ACCOUNTS_PATH.write_text(
        json.dumps({"version": "1.0", "accounts": accounts}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    added = ensure_auth_secret()
    print("=" * 68)
    print(f"账号文件已写入: {ACCOUNTS_PATH.relative_to(PROJECT_ROOT)}（4 个账号，密码已哈希）")
    print(f"AUTH_SECRET: {'已新增到 config/.env' if added else '已存在，未改动'}")
    print("提示：accounts.json 与 .env 均被 .gitignore 排除，不会进版本库。")


if __name__ == "__main__":
    main()
