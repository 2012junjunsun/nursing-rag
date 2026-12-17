"""配置加载模块：读取 config.yaml 和 .env，并对外提供统一访问入口。

设计要点：
1. 路径全部基于 PROJECT_ROOT 解析，换电脑只需整体复制文件夹，无需改代码。
2. 密钥只在 load_secret 时读取，且绝不打印，避免泄露到日志。
3. load_config 会把相对路径转成绝对路径，调用方拿到即可直接用。
"""

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

# __file__ 是当前文件路径；resolve() 转绝对路径；parent 两次回到项目根目录
# 例：D:/护理部rag/src/config_loader.py -> parent=src -> parent.parent=护理部rag
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: Path | None = None) -> dict:
    """加载 config.yaml，并把 paths 下的相对路径解析为绝对路径。"""
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 遍历 paths 字典：把 "data/patient" 这类相对路径拼成绝对路径
    for key, rel_path in config["paths"].items():
        config["paths"][key] = str(PROJECT_ROOT / rel_path)

    return config


def load_secret(key: str) -> str:
    """从 .env 读取密钥。密钥不打印、不写日志。"""
    env_path = PROJECT_ROOT / "config" / ".env"
    load_dotenv(env_path, override=False)
    value = os.getenv(key, "")
    return value


def is_placeholder(value: str) -> bool:
    """判断密钥是否仍是占位符（未填写真实值）。"""
    return (not value) or ("your_api_key_here" in value)
