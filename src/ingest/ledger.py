"""元数据台账读取与校验模块（步骤 4）。

台账是版本治理的唯一依据：检索层按 status 过滤，chunk 元数据挂靠 doc_id。
设计要点：
1. CSV 用 utf-8-sig 编码，兼容 Excel 打开中文不乱码，程序读取时自动去掉 BOM。
2. 校验不通过直接报错，不静默跳过——护理制度场景下，静默跳过会让废止版混进检索结果。
3. 同一 family_id 最多 1 份「现行」，这是防止「混合版答案」的硬约束。
"""

import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

from src.config_loader import PROJECT_ROOT

LEDGER_PATH = PROJECT_ROOT / "metadata" / "document_ledger.csv"

REQUIRED_COLUMNS = [
    "doc_id", "family_id", "title", "original_filename", "doc_no",
    "issue_date", "version_label", "status", "source", "doc_type",
    "visible_roles", "file_path", "checksum", "review_date",
]
VALID_STATUS = {"现行", "废止", "外院参考"}
VALID_DOC_TYPE = {"制度", "通知", "指南", "规范"}
VALID_ROLES = {"全部", "护理部主任", "护理部干事", "护士长", "临床护士"}


def load_ledger(path: Path | None = None) -> list[dict]:
    """读取台账 CSV，返回字典列表。utf-8-sig 会自动处理 BOM。"""
    if path is None:
        path = LEDGER_PATH
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return [dict(row) for row in reader]


def validate(rows: list[dict]) -> list[str]:
    """硬校验，返回错误列表；空列表表示通过。"""
    errors = []

    # 1. 列完整性
    if rows:
        missing_cols = set(REQUIRED_COLUMNS) - set(rows[0].keys())
        if missing_cols:
            errors.append(f"缺少列: {', '.join(sorted(missing_cols))}")

    # 2. doc_id 唯一性
    doc_ids = [r.get("doc_id", "").strip() for r in rows]
    for doc_id, count in Counter(doc_ids).items():
        if not doc_id:
            errors.append("存在空的 doc_id")
        elif count > 1:
            errors.append(f"doc_id 重复: {doc_id}（{count} 次）")

    # 3. 同一 family_id 最多 1 份现行
    active_by_family = Counter(
        r.get("family_id", "").strip()
        for r in rows
        if r.get("status", "").strip() == "现行"
    )
    for family_id, count in active_by_family.items():
        if count > 1:
            errors.append(f"制度族 {family_id} 有 {count} 份现行版，应仅 1 份")

    # 4. 逐行字段校验
    for i, r in enumerate(rows, start=2):
        label = r.get("doc_id", f"第{i}行")
        for field in ("doc_id", "family_id", "title", "status", "source", "doc_type", "issue_date"):
            if not (r.get(field) or "").strip():
                errors.append(f"{label} 缺必填字段 {field}")

        status = (r.get("status") or "").strip()
        if status and status not in VALID_STATUS:
            errors.append(f"{label} status 非法: {status}")

        doc_type = (r.get("doc_type") or "").strip()
        if doc_type and doc_type not in VALID_DOC_TYPE:
            errors.append(f"{label} doc_type 非法: {doc_type}")

        # 外院参考必须写明来源机构，防止与本院制度混淆
        if status == "外院参考" and (r.get("source") or "").strip() in ("", "本院"):
            errors.append(f"{label} 外院参考必须填写具体 source")

        # 可见角色预留给步骤 15，现在就校验取值，避免将来权限过滤读到脏数据
        roles_raw = (r.get("visible_roles") or "").strip()
        if roles_raw:
            roles = [x.strip() for x in roles_raw.split(";") if x.strip()]
            bad = set(roles) - VALID_ROLES
            if bad:
                errors.append(f"{label} visible_roles 含非法角色: {', '.join(sorted(bad))}")

        issue_date = (r.get("issue_date") or "").strip()
        if issue_date:
            try:
                datetime.strptime(issue_date, "%Y-%m-%d")
            except ValueError:
                errors.append(f"{label} issue_date 无法解析: {issue_date}")

    return errors


def list_active(rows: list[dict]) -> list[dict]:
    """只返回现行版（步骤 7 入库过滤用）。外院参考不算现行本院制度。"""
    return [r for r in rows if r.get("status", "").strip() == "现行"]


def find_by_family(rows: list[dict], family_id: str) -> list[dict]:
    """查同一制度族的所有版本，按生效日期升序（历史版本可查）。"""
    matched = [r for r in rows if r.get("family_id", "").strip() == family_id]
    return sorted(matched, key=lambda r: r.get("issue_date", ""))


def list_external_refs(rows: list[dict]) -> list[dict]:
    """外院参考单独列出，检索结果中须标注「外院参考，非本院制度」。"""
    return [r for r in rows if r.get("status", "").strip() == "外院参考"]


def main() -> None:
    rows = load_ledger()
    errors = validate(rows)
    if errors:
        print("台账校验失败:")
        for e in errors:
            print("  -", e)
        raise SystemExit(1)
    print(f"台账校验通过: {len(rows)} 行 / {len(rows[0])} 列")
    print(f"现行版: {len(list_active(rows))} 份")
    print(f"外院参考: {len(list_external_refs(rows))} 份")
    families = sorted({r["family_id"] for r in rows})
    print(f"制度族: {', '.join(families)}")
    for fam in families:
        versions = find_by_family(rows, fam)
        print(f"  {fam}: {len(versions)} 个版本 -> " +
              ", ".join(f"{v['version_label']}({v['status']})" for v in versions))


if __name__ == "__main__":
    main()
