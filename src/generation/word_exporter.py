"""步骤 14：Word 导出（省略引用片段 + 人工确认 + AIGC 标识）。

按用户确认的三项决策：

1. **只删出处行**：按固定行标记删除「出处 / 依据」行与「未通过引用核验」节，
   事实、归纳提示、并列冲突、免责声明一律保留；不误删人工补写的内容。
2. **前后端双校验**：本模块的 `confirmed` 参数是后端二次校验，
   `False` 直接抛错，绕过页面直接调 API 也无法跳过确认。
3. **只保存到 output/**：不返回文件流，由调用方自行取用。

导出内容来自**前端编辑后的 Markdown**，不是后端原始 `answer_markdown`——
这是轻量人工审核（HITL）能真正生效的前提。
"""

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

from src.config_loader import PROJECT_ROOT, load_config

EXPORT_VERSION = "0.1.0"
DEFAULT_AIGC_FOOTER = "本内容由 AI 辅助生成，经人工核对；非医嘱，需结合临床判断"
DEFAULT_STRIP_MARKERS = (
    r"^\s*-\s*出处：",
    r"^\s*-\s*依据：",
)
DEFAULT_STRIP_SECTIONS = ("## 未通过引用核验（已剔除）",)


def _export_cfg(config: dict | None = None) -> dict:
    cfg = config if config is not None else load_config()
    return cfg.get("export", {}) or {}


def strip_citations(markdown: str, *, config: dict | None = None) -> tuple[str, int]:
    """按固定标记删除引用片段，返回 (清理后的 Markdown, 删除行数)。

    只认「行首缩进 + `- 出处：` / `- 依据：`」和明确的小节标题，
    其它任何文本（包括用户手工补写的段落）一律原样保留。
    """
    if not isinstance(markdown, str):
        raise ValueError("导出内容必须是字符串")
    ecfg = _export_cfg(config)
    markers = [
        re.compile(pattern)
        for pattern in (ecfg.get("strip_markers") or DEFAULT_STRIP_MARKERS)
    ]
    sections = set(ecfg.get("strip_sections") or DEFAULT_STRIP_SECTIONS)

    kept: list[str] = []
    skipping = False
    removed = 0
    for line in markdown.splitlines():
        stripped = line.strip()
        if skipping:
            # 遇到下一个标题或分割线就结束跳过，避免把免责声明一起删掉
            if stripped.startswith("## ") or stripped == "---":
                skipping = False
            else:
                removed += 1
                continue
        if stripped.startswith("## ") and stripped in sections:
            skipping = True
            removed += 1
            continue
        if any(pattern.search(line) for pattern in markers):
            removed += 1
            continue
        kept.append(line)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept))
    return text.strip() + "\n", removed


def _clean_inline(text: str) -> str:
    """Word 里不渲染 Markdown 行内标记，去掉反引号与粗体符号。"""
    return text.replace("`", "").replace("**", "")


def build_document(markdown: str, *, footer_text: str, title: str) -> Document:
    """把清理后的 Markdown 转成 Word，并写入 AIGC 显式/隐式标识。"""
    doc = Document()
    doc.core_properties.title = title
    doc.core_properties.author = "护理部查询 RAG 系统"
    doc.core_properties.comments = "AI 辅助生成，经人工核对；非医嘱，需结合临床判断"

    footer = doc.sections[0].footer.paragraphs[0]
    footer.text = footer_text
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in footer.runs:
        run.font.size = Pt(8)

    for line in markdown.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("## "):
            doc.add_heading(_clean_inline(stripped[3:].strip()), level=2)
        elif stripped == "---":
            doc.add_paragraph("─" * 28)
        elif stripped.startswith("- "):
            doc.add_paragraph(_clean_inline(stripped[2:].strip()), style="List Bullet")
        else:
            doc.add_paragraph(_clean_inline(stripped))
    return doc


def write_export_audit(
    record: dict, *, config: dict | None = None, path: Path | None = None
) -> Path:
    """追加式导出审计：只写元数据，绝不写导出的正文内容。"""
    rel = _export_cfg(config).get("audit_log", "output/export_audit.jsonl")
    if path is not None:
        target = Path(path)
    else:
        candidate = Path(rel)
        target = candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return target


def export_word(
    markdown: str,
    *,
    confirmed: bool,
    query: str = "",
    config: dict | None = None,
    output_dir: Path | None = None,
    audit_path: Path | None = None,
    write_log: bool = True,
) -> dict:
    """生成 .docx 保存到 output/，返回路径与统计（不返回文件流）。"""
    if not confirmed:
        raise ValueError("导出前必须完成人工确认（confirmed=true）")
    if not isinstance(markdown, str) or not markdown.strip():
        raise ValueError("导出内容为空")

    cfg = config if config is not None else load_config()
    ecfg = _export_cfg(cfg)
    clean, removed = strip_citations(markdown, config=cfg)
    doc = build_document(
        clean,
        footer_text=ecfg.get("aigc_footer", DEFAULT_AIGC_FOOTER),
        title=ecfg.get("page_title", "护理部制度资料查询结果"),
    )

    if output_dir is not None:
        target_dir = Path(output_dir)
    else:
        configured = cfg.get("paths", {}).get("output")
        target_dir = Path(configured) if configured else PROJECT_ROOT / "output"
    target_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    digest = hashlib.sha256((query + clean).encode("utf-8")).hexdigest()[:8]
    filename = (
        f"{ecfg.get('filename_prefix', '护理部查询')}_{stamp}_{digest}.docx"
    )
    target = target_dir / filename
    doc.save(str(target))

    audit = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "export_version": EXPORT_VERSION,
        "filename": filename,
        "bytes": target.stat().st_size,
        "content_chars": len(clean),
        "stripped_lines": removed,
        "query_sha256_12": hashlib.sha256(query.encode("utf-8")).hexdigest()[:12],
        "confirmed": True,
        "aigc_marked": True,
    }
    if write_log:
        write_export_audit(audit, config=cfg, path=audit_path)
    return {
        "path": str(target),
        "filename": filename,
        "bytes": audit["bytes"],
        "stripped_lines": removed,
        "confirmed": True,
        "export_version": EXPORT_VERSION,
        "audit": audit,
    }
