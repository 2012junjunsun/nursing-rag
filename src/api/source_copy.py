"""源文件安全副本：按 doc_id 白名单复制台账登记的制度文件到 output/。

安全设计（缺一不可，任何一步失败都 fail-closed 抛错）：
1. 前端只能传 doc_id，绝不接受路径——从根上消除任意文件读取。
2. doc_id 必须匹配台账且格式合法，非法值直接拒绝。
3. file_path 从台账取出后，解析出的绝对路径必须落在 data/documents/ 内，
   防止台账被篡改后用 ../ 跳出目录。
4. 格式白名单仅 .docx / .pdf，其他一律拒绝。
5. 角色可见性复核：当前角色看不到该文档时拒绝。
6. 副本文件名由 doc_id 生成，不使用原始文件名，避免二次路径注入。
7. 只返回相对路径，不回显源文件的绝对磁盘路径。
"""

import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from src.config_loader import PROJECT_ROOT, load_config
from src.ingest.ledger import load_ledger

DOC_ID_RE = re.compile(r"^D-\d{4}$")
ALLOWED_SUFFIXES = {".docx", ".pdf"}
DEFAULT_DOCS_REL = "data/documents"
DEFAULT_COPY_REL = "output/source_copies"
DEFAULT_AUDIT_REL = "output/source_copy_audit.jsonl"


def _resolve_dir(value: str | Path | None, default_rel: str) -> Path:
    """把可能相对项目根的路径配置解析为绝对路径。"""
    candidate = Path(value) if value else PROJECT_ROOT / default_rel
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _role_can_see(visible_roles: str, role: str) -> bool:
    """复用检索层相同的可见性语义：全部放行，否则按分号分隔的角色集合。"""
    if not role or (visible_roles or "").strip() == "全部":
        return True
    allowed = {
        item.strip()
        for item in re.split(r"[;；,，]", visible_roles)
        if item.strip()
    }
    return role in allowed


def _write_audit(record: dict, audit_path: Path) -> None:
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with open(audit_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def copy_source(
    doc_id: str,
    *,
    role: str,
    config: dict | None = None,
    project_root: Path | None = None,
    documents_dir: Path | None = None,
    output_dir: Path | None = None,
    ledger_path: Path | None = None,
    audit_path: Path | None = None,
    write_log: bool = True,
) -> dict:
    """把台账登记的源文件复制到 output/source_copies/，返回相对路径元数据。"""
    # 1. doc_id 格式硬校验：只认台账的编号形态
    if not isinstance(doc_id, str) or not DOC_ID_RE.fullmatch(doc_id.strip()):
        raise ValueError("文档编号格式非法，仅接受形如 D-0406 的台账编号")
    wanted = doc_id.strip()

    cfg = config if config is not None else load_config()
    root = project_root or PROJECT_ROOT
    docs_root = _resolve_dir(
        documents_dir or cfg.get("paths", {}).get("data_documents"),
        DEFAULT_DOCS_REL,
    ).resolve()
    copies_root = _resolve_dir(
        output_dir or cfg.get("source_copy", {}).get("output_dir"),
        DEFAULT_COPY_REL,
    ).resolve()

    # 2. 白名单：只在台账里查，绝不接受前端传入的路径
    rows = load_ledger(ledger_path)
    matches = [row for row in rows if (row.get("doc_id") or "").strip() == wanted]
    if len(matches) != 1:
        raise ValueError("文档编号不在台账白名单内")
    row = matches[0]

    # 3. 角色可见性复核（与检索层同语义）
    if not _role_can_see((row.get("visible_roles") or "").strip(), role):
        raise ValueError("当前角色无权查看该文档")

    # 4. 路径约束：台账路径解析后必须仍在 documents 目录内
    #    真实台账 file_path 是"项目根相对路径"(data/documents/xxx.docx)，
    #    与 document_parser.parse_document 用 root/relative_path 的语义一致；
    #    测试注入的临时台账可能只写文件名。两种形态都支持，但最终一律
    #    以 relative_to(docs_root) 校验，防 ../ 穿越。
    relative = (row.get("file_path") or "").strip()
    if not relative:
        raise ValueError("台账未登记源文件路径")
    root_candidate = (root / relative).resolve()
    try:
        root_candidate.relative_to(docs_root)
        source = root_candidate
    except ValueError:
        source = (docs_root / relative).resolve()
    try:
        source.relative_to(docs_root)
    except ValueError as exc:
        raise ValueError("源文件路径越出制度文档目录") from exc
    if not source.is_file():
        raise ValueError("台账登记的源文件不存在")

    # 5. 格式白名单
    if source.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ValueError("源文件格式不在允许范围内（仅 .docx / .pdf）")

    # 6. 副本文件名只由 doc_id 生成，杜绝二次路径注入
    copies_root.mkdir(parents=True, exist_ok=True)
    filename = f"{wanted}{source.suffix.lower()}"
    target = copies_root / filename
    shutil.copyfile(source, target)

    # 7. 审计只写元数据，不写源路径、不写正文
    digest = hashlib.sha256(target.read_bytes()).hexdigest()[:12]
    audit = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "doc_id": wanted,
        "role": role,
        "suffix": source.suffix.lower(),
        "bytes": target.stat().st_size,
        "sha256_12": digest,
    }
    if write_log:
        audit_target = (
            Path(audit_path)
            if audit_path
            else _resolve_dir(
                cfg.get("source_copy", {}).get("audit_log"), DEFAULT_AUDIT_REL
            )
        )
        _write_audit(audit, audit_target)

    # 8. 只返回相对路径，绝不回显源文件的绝对磁盘路径
    return {
        "copied": True,
        "doc_id": wanted,
        "title": (row.get("title") or "").strip(),
        "path": f"output/source_copies/{filename}",
        "filename": filename,
        "bytes": audit["bytes"],
        "sha256_12": digest,
        "message": "已复制源文件副本到 output/source_copies/，请手动取用",
    }
