"""本地脱敏工具（通路 A）——患者数据只在本地处理，绝不上云。

处理链：
1. 读取原始 Excel（表头行由 deid_rules.yaml 指定）
2. 带盐 HMAC 生成匿名 ID（不落盘映射表，追溯时重算）
3. 删除直接标识符列
4. 自由文本列扫描残留标识符并替换
5. 后续事件时间换算为"入院第 N 天"
6. 写出脱敏结果 + 去标识化批次日志（SOP K2 强制项）

精确科室、入院日期、检验值、年龄按规划原样保留（考核刚需，仅本地使用）。
"""

import hashlib
import hmac
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

from src.config_loader import PROJECT_ROOT

RULES_PATH = PROJECT_ROOT / "config" / "deid_rules.yaml"
ENV_PATH = PROJECT_ROOT / "config" / ".env"


def load_rules(path: Path | None = None) -> dict:
    """加载字段规则配置。"""
    if path is None:
        path = RULES_PATH
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_salt() -> str:
    """从 .env 读取盐值。盐不打印、不写日志。

    盐是 HMAC 的密钥，等同于映射表的钥匙：丢失后无法重算匿名 ID，
    因此必须与数据分离保管，且绝不进入版本库。
    """
    load_dotenv(ENV_PATH, override=False)
    salt = os.getenv("DEID_SALT", "")
    if not salt:
        raise RuntimeError(
            "缺少 DEID_SALT：请在 config/.env 中生成盐值（见 README）。"
            "盐一旦变更，历史匿名 ID 将无法重算。"
        )
    return salt


def make_anon_id(raw_id: str, salt: str, prefix: str = "P", length: int = 12) -> str:
    """用带盐 HMAC-SHA256 把住院号转成不可逆匿名 ID。

    同一 (住院号, 盐) 永远得到同一 ID，可关联同一患者的多条记录；
    没有盐则无法暴力枚举反推原号。
    """
    if raw_id is None or str(raw_id).strip() == "":
        return ""
    digest = hmac.new(
        salt.encode("utf-8"),
        str(raw_id).strip().encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"{prefix}{digest[:length]}"


def _parse_date(value) -> datetime | None:
    """把文本型日期解析成 datetime；解析不了返回 None。

    真实文件 34 列全部为文本存储，没有原生日期类型，必须显式解析。
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if not text or text.lower() in ("nan", "nat", "none", ""):
        return None
    for fmt in (
        "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d",
        "%Y/%m/%d %H:%M:%S", "%Y/%m/%d", "%Y年%m月%d日",
    ):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def to_relative_day(target_value, anchor_value, missing_marker: str = "数据缺失"):
    """把"事件时间"换算为"入院第 N 天"。

    入院日期保留精确值（仅本地），后续事件不再暴露绝对日期。
    任一日期缺失时返回缺失标记，不猜测、不填充。
    """
    anchor = _parse_date(anchor_value)
    target = _parse_date(target_value)
    if anchor is None or target is None:
        return missing_marker
    delta_days = (target.date() - anchor.date()).days
    return f"入院第 {delta_days} 天"


def mask_text(value, identifiers: list[str], placeholder: str) -> str:
    """在单个文本单元格里替换残留的姓名/住院号。

    长的关键词先替换，避免短词把长词截断导致漏替换。
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value)
    text = text.replace("nan", "") if text.strip().lower() == "nan" else text
    for token in sorted(identifiers, key=len, reverse=True):
        if token and len(token) >= 2:
            text = text.replace(token, placeholder)
    return text


def desensitize_dataframe(df: pd.DataFrame, rules: dict | None = None,
                          salt: str | None = None):
    """核心脱敏函数：接收 DataFrame，返回 (脱敏后 DataFrame, 统计字典)。

    与文件读写解耦，便于用构造数据做验收测试。
    """
    if rules is None:
        rules = load_rules()
    if salt is None:
        salt = get_salt()

    out = df.copy()
    stats = {
        "input_rows": len(df),
        "dropped_columns": [],
        "hashed_columns": [],
        "relative_day_columns": [],
        "masked_cells": 0,
        "missing_relative_day": 0,
        "skipped_relative_day_rules": [],
    }

    # --- 步骤 1：收集每行原始标识符，供后续文本扫描使用 ---
    # 必须在删除列之前收集，否则关键词就丢了。
    drop_cols = [c for c in rules.get("drop", []) if c in out.columns]
    hash_cols = [c for c in rules.get("hash", []) if c in out.columns]
    per_row_identifiers: list[list[str]] = []
    for _, row in out.iterrows():
        tokens = []
        for col in drop_cols + hash_cols:
            val = row.get(col)
            if val is not None and str(val).strip() not in ("", "nan"):
                tokens.append(str(val).strip())
        per_row_identifiers.append(tokens)

    # --- 步骤 2：相对天数转换（先算，再删原时间列） ---
    placeholder = rules.get("mask_placeholder", "[已脱敏]")
    missing_marker = rules.get("missing_marker", "数据缺失")
    for rule in rules.get("relative_day", []):
        target, anchor, output = rule["target"], rule["anchor"], rule["output"]
        if target not in out.columns:
            continue

        # 基准列不存在或整列无有效日期时，跳过该规则并保留原时间列。
        # 原因：真实数据中"病人入院时间"可能全空，而"上报时间"有值；
        # 若硬做转换会删除有值的原列，造成不可逆的数据损失。
        if anchor not in out.columns:
            stats["skipped_relative_day_rules"].append(f"{target}(缺基准列 {anchor})")
            continue
        anchor_parsed = out[anchor].apply(_parse_date)
        if anchor_parsed.isna().all():
            stats["skipped_relative_day_rules"].append(f"{target}(基准列 {anchor} 全空)")
            continue

        results = []
        for i, target_val in enumerate(out[target]):
            r = to_relative_day(target_val, out[anchor].iloc[i], missing_marker)
            results.append(r)
            if r == missing_marker:
                stats["missing_relative_day"] += 1
        out[output] = results
        out = out.drop(columns=[target])
        stats["relative_day_columns"].append(output)

    # --- 步骤 3：生成匿名 ID，随后删除原始住院号列 ---
    prefix = rules.get("anon_id_prefix", "P")
    length = rules.get("anon_id_length", 12)
    for col in hash_cols:
        new_col = f"匿名ID_{col}"
        out[new_col] = out[col].apply(lambda v: make_anon_id(v, salt, prefix, length))
        stats["hashed_columns"].append(new_col)
    if hash_cols:
        out = out.drop(columns=hash_cols)

    # --- 步骤 4：自由文本残留标识符扫描 ---
    scan_cols = [c for c in rules.get("scan_text", []) if c in out.columns]
    for i, tokens in enumerate(per_row_identifiers):
        for col in scan_cols:
            row_label = out.index[i]
            before = out.at[row_label, col]
            after = mask_text(before, tokens, placeholder)
            before_text = "" if pd.isna(before) else str(before)
            if after != before_text:
                stats["masked_cells"] += 1
            out.at[row_label, col] = after

    # --- 步骤 5：删除直接标识符列 ---
    if drop_cols:
        out = out.drop(columns=drop_cols)
        stats["dropped_columns"] = drop_cols

    stats["output_rows"] = len(out)
    stats["output_columns"] = len(out.columns)
    return out, stats


def write_batch_log(stats: dict, source: str, output_file: str) -> Path:
    """按 SOP 模板写去标识化批次日志（K2 硬要求），仅存本地。"""
    log_dir = PROJECT_ROOT / "data" / "patient"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now()
    batch_id = f"DEID-{ts.strftime('%Y%m%d-%H%M%S')}"
    content = f"""批次号：{batch_id}
日期：{ts.strftime('%Y-%m-%d %H:%M:%S')}
操作人：___（请填写）
数据来源：{source}
去标识化方案：GB/T 37936 + 带盐 HMAC-SHA256（不落盘映射表）
输入行数：{stats['input_rows']}  输出行数：{stats['output_rows']}  输出列数：{stats['output_columns']}
识别表头行：第 {stats.get('detected_header_row', '?')} 行（自动探测）
移除字段：{', '.join(stats['dropped_columns']) or '无'}
哈希字段：{', '.join(stats['hashed_columns']) or '无'}
相对天数转换：{', '.join(stats['relative_day_columns']) or '无'}；缺失 {stats['missing_relative_day']} 处
跳过的转换规则（基准日期缺失，原时间列已保留）：{'; '.join(stats['skipped_relative_day_rules']) or '无'}
文本残留替换单元格数：{stats['masked_cells']}
保留精确值字段：科室、入院日期、检验值、年龄（考核刚需，仅本地使用）
密钥表保管位置：无映射表；盐值 DEID_SALT 存于 config/.env（不入版本库，须自行备份）
衍生数据定级：待机构数据合规责任人重新评估
异常：无
输出文件：{output_file}
"""
    path = log_dir / f"{batch_id}.md"
    path.write_text(content, encoding="utf-8")
    return path


def detect_header_row(path: Path, expected_columns: list[str], fallback: int = 2) -> int:
    """在前 3 行中探测表头行，返回 0-based 行号。

    真实压疮文件表头在第 2 行（第 1 行为空标题），但将来 HIS 导出的
    其他表可能在第 1 行，写死会读错列。以"包含已知字段名最多的行"为准。
    """
    probe = pd.read_excel(path, header=None, nrows=3, dtype=str)
    known = set(expected_columns)
    best_row, best_hits = fallback - 1, 0
    for i in range(min(len(probe), 3)):
        cells = {str(v).strip() for v in probe.iloc[i].tolist() if v is not None}
        hits = len(known & cells)
        if hits > best_hits:
            best_row, best_hits = i, hits
    return best_row


def desensitize_excel(input_path: Path, output_path: Path) -> tuple[pd.DataFrame, dict, Path]:
    """读取原始 Excel → 脱敏 → 写出结果 + 批次日志。"""
    rules = load_rules()
    known = []
    for key in ("drop", "hash", "keep_exact", "scan_text"):
        known.extend(rules.get(key, []))
    for rule in rules.get("relative_day", []):
        known.extend([rule["target"], rule["anchor"]])
    header_row = detect_header_row(input_path, known, rules.get("header_row", 2))

    df = pd.read_excel(input_path, header=header_row, dtype=str)
    out, stats = desensitize_dataframe(df, rules)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_excel(output_path, index=False)
    stats["detected_header_row"] = header_row + 1
    log_path = write_batch_log(stats, str(input_path), str(output_path))
    return out, stats, log_path
