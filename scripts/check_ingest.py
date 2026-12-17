"""真实制度文档入库前的只读预检（步骤 17）。

用途：把真实护理制度文档放进 `data/documents/` 并在
`metadata/document_ledger.csv` 登记后，先跑本脚本检查：

1. 台账 14 字段契约、doc_id 唯一、同一 family_id 最多 1 份现行版
2. 每个台账行指向的文件是否真实存在
3. 磁盘上的 .docx / .pdf 是否都已在台账登记（防止漏登记直接入库）
4. checksum 是否仍为 TBD，并打印 SHA-256 供回填
5. status / source / visible_roles 取值是否合法

严格只读：不写任何文件、不导入文档、不联网、不调用云端模型。
退出码 0 = 无阻断性错误；1 = 存在 ERROR，需先修正再重建索引。

运行：.venv\\Scripts\\python.exe scripts\\check_ingest.py
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config_loader import PROJECT_ROOT  # noqa: E402
from src.ingest.ledger import REQUIRED_COLUMNS, load_ledger, validate  # noqa: E402

SUPPORTED_SUFFIXES = {".docx", ".pdf"}
DOCS_ROOT = PROJECT_ROOT / "data" / "documents"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative_posix(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def inspect() -> dict:
    files = sorted(
        p for p in DOCS_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    file_keys = {relative_posix(p) for p in files}

    try:
        rows = load_ledger()
    except (FileNotFoundError, ValueError) as exc:
        return {
            "errors": [f"台账读取失败：{exc}"],
            "warnings": [], "files": [], "rows": [],
            "sha256": {}, "status_counts": {},
        }

    errors = [f"台账契约：{msg}" for msg in validate(rows)]
    warnings = []
    registered = set()
    sha_map = {}

    for row in rows:
        key = str(row.get("file_path") or "").strip().replace("\\", "/")
        if key:
            registered.add(key)
        target = PROJECT_ROOT / key if key else None
        if not target or not target.is_file():
            errors.append(f"台账 {row.get('doc_id', '?')} 指向的文件不存在：{key}")
            continue
        checksum = str(row.get("checksum") or "").strip()
        if not checksum or checksum.upper() == "TBD":
            warnings.append(f"{row.get('doc_id')} 的 checksum 未回填：{key}")
            sha_map[key] = sha256_of(target)

    for key in sorted(file_keys - registered):
        errors.append(f"文档文件未在台账登记：{key}")

    status_counts = Counter(str(r.get("status") or "").strip() for r in rows)
    return {
        "errors": errors,
        "warnings": warnings,
        "files": sorted(file_keys),
        "rows": [str(r.get("doc_id") or "") for r in rows],
        "sha256": sha_map,
        "status_counts": dict(status_counts),
        "required_columns": list(REQUIRED_COLUMNS),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="真实制度文档入库前只读预检（步骤 17）"
    )
    parser.add_argument("--json", action="store_true", help="以 JSON 输出检查结果")
    args = parser.parse_args()

    result = inspect()
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(1 if result["errors"] else 0)

    print("=== 真实制度文档入库前预检（只读）===")
    print(f"磁盘文档文件：{len(result['files'])} 份（.docx / .pdf）")
    print(f"台账登记行数：{len(result['rows'])} 行")
    print(f"台账必填字段：{len(result['required_columns'])} 列")
    print(f"状态分布：{result['status_counts'] or '无'}")

    if result["errors"]:
        print(f"\n[ERROR] {len(result['errors'])} 项阻断性问题：")
        for message in result["errors"]:
            print("  -", message)
    else:
        print("\n[OK] 台账契约与文件登记检查通过。")

    if result["warnings"]:
        print(f"\n[WARN] {len(result['warnings'])} 项待办：")
        for message in result["warnings"]:
            print("  -", message)
        print("\n建议回填的 SHA-256（复制到台账 checksum 列）：")
        for key, digest in result["sha256"].items():
            print(f"  {key}  {digest}")

    print(
        "\n全部通过后再按 README「真实制度文档接入流程」重建索引；"
        "本脚本不会写入任何文件。"
    )
    raise SystemExit(1 if result["errors"] else 0)


if __name__ == "__main__":
    main()
