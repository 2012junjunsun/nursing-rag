"""步骤 7：中文分词（BM25 关键词索引用）。

rank_bm25 本身不分词：若把整句中文直接喂给 BM25Okapi，一句话会被当成
一个「词」，关键词检索几乎失效。护理复合术语还需单独注册，否则
「器械相关压力性损伤」会被切成「器械/相关/压力/性/损伤」而漏召回。

运行测试：.venv/Scripts/python.exe -m unittest tests.test_tokenizer -v
"""

import re
from pathlib import Path

import jieba

from src.config_loader import PROJECT_ROOT

TERMS_PATH = PROJECT_ROOT / "config" / "nursing_terms.txt"
_PUNCT_ONLY = re.compile(r"^[\W_]+$", re.UNICODE)
# 数字 + 计量单位：强制两侧留空格，避免 jieba 把「分列为」「小时内」粘成
# 一个词，导致「≤ 12 分」「24 小时内」这类精确阈值查询漏掉单位 token。
# 长单位写在前面保证优先匹配；(?<=\d) 确保「部分」「分级」等普通词不受影响。
_NUM_UNIT = re.compile(
    r"(?<=\d)\s*(小时|分钟|次|例|期|级|岁|天|分|%|℃|g/l|mmhg)\s*",
    re.IGNORECASE,
)
_default_loaded = False


def load_terms(path: Path | None = None) -> list[str]:
    """读取术语表并注册进 jieba，返回词条列表。

    用 `jieba.add_word` 而非 `load_userdict`：可自行跳过以 # 开头的注释行，
    且能拿到词条列表供测试与日志核对。词频默认 50，保证自定义词优先。
    """
    target = path or TERMS_PATH
    if not target.is_file():
        raise FileNotFoundError(f"护理术语词典不存在：{target}")

    terms: list[str] = []
    with open(target, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            word = parts[0]
            freq = int(parts[1]) if len(parts) > 1 else 50
            tag = parts[2] if len(parts) > 2 else None
            jieba.add_word(word, freq=freq, tag=tag)
            terms.append(word)
    if not terms:
        raise ValueError(f"护理术语词典为空：{target}")
    return terms


def _ensure_default_terms() -> None:
    """惰性加载默认词典，重复调用不会重复注册。"""
    global _default_loaded
    if not _default_loaded:
        load_terms()
        _default_loaded = True


def tokenize(text: str) -> list[str]:
    """把一段文本切成 BM25 可用的词元列表。

    先规范化「数字+单位」，再过滤空白与纯标点；英文统一小写。
    因此「≤ 12 分」会留下 "12" 与 "分"，「24 小时内」会留下 "24" 与 "小时"，
    便于精确阈值查询命中。
    """
    _ensure_default_terms()
    normalized = _NUM_UNIT.sub(r" \1 ", text)
    tokens: list[str] = []
    for token in jieba.lcut(normalized):
        item = token.strip().lower()
        if not item or _PUNCT_ONLY.match(item):
            continue
        tokens.append(item)
    return tokens
