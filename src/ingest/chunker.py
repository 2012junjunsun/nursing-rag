"""步骤 6：Chunk 切分。

输入：data/processed/parsed/<doc_id>.json（步骤 5 / 5b 产物，parser_version 0.2.0）
输出：data/processed/chunks/chunks.json（该目录已被 .gitignore 排除）

策略（按块类型分别聚合，同时保持原文顺序）：

  paragraph  : 遇到「第X条 / 章 / 节」标题开新 chunk；条款下的所有行归入同一块；
               超过 max_chars 时按块边界再切，绝不硬切句子
  table_row  : 同一表格的连续行合并成一个 chunk，保留每一行的 source_ref
  pdf_line   : 按行顺序累积到 max_chars

每个 chunk 透传 doc_id / family_id / status / source / visible_roles 等标签，
供步骤 8 检索过滤与步骤 15 权限控制使用，避免后续重建索引结构。

运行：.venv/Scripts/python.exe -m src.ingest.chunker
"""

import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from src.config_loader import PROJECT_ROOT, load_config

CHUNKER_VERSION = "0.1.0"
EXPECTED_PARSER_VERSION = "0.2.0"

REQUIRED_META_KEYS = (
    "doc_id", "family_id", "title", "doc_no", "issue_date", "version_label",
    "status", "source", "doc_type", "visible_roles", "file_path",
)

# 「第」后、序号后都允许空格，兼容「第一条」「第 12 条」「第 12  条」等排版。
# 结尾只认条/章/节，不认「页」，因此「第 1 页」不会被误判为条款标题。
DEFAULT_SECTION_PATTERNS = [r"^第\s*[一二三四五六七八九十百零〇0-9]+\s*[条章节]"]


def load_chunk_config() -> dict:
    """从 config.yaml 读取分块参数；条款正则在此编译，换格式只改配置。"""
    chunking = load_config().get("chunking", {})
    patterns = chunking.get("section_patterns") or DEFAULT_SECTION_PATTERNS
    return {
        "max_chars": int(chunking.get("max_chars", 500)),
        "section_patterns": [re.compile(p) for p in patterns],
    }


def is_section_start(text: str, patterns) -> bool:
    """判断一行是否是条款标题（开新 chunk 的边界）。"""
    return any(pattern.match(text) for pattern in patterns)


def _segment_by_type(blocks: list[dict]) -> list[tuple[str, list[dict]]]:
    """把连续的同类型块合成一段，保持原文顺序。"""
    segments: list[tuple[str, list[dict]]] = []
    for block in blocks:
        kind = block.get("block_type", "unknown")
        if segments and segments[-1][0] == kind:
            segments[-1][1].append(block)
        else:
            segments.append((kind, [block]))
    return segments


def _pack_by_chars(blocks: list[dict], max_chars: int) -> list[list[dict]]:
    """按块边界累积到字数上限；绝不把单个块（句子/表格行）从中间切断。

    每块多算 1 个字符，对应拼接时的换行符。单个块本身就超限时，它会
    单独成一个 chunk 并由 build_chunks 记入 warnings，不做硬切。
    """
    packs: list[list[dict]] = []
    current: list[dict] = []
    length = 0
    for block in blocks:
        size = len(block["text"]) + 1
        if current and length + size > max_chars:
            packs.append(current)
            current = [block]
            length = size
        else:
            current.append(block)
            length += size
    if current:
        packs.append(current)
    return packs


def _split_paragraph_blocks(
    blocks: list[dict], max_chars: int, patterns
) -> list[list[dict]]:
    """先按条款标题分段，再对每段做字数上限兜底。"""
    sections: list[list[dict]] = []
    current: list[dict] = []
    for block in blocks:
        if is_section_start(block["text"], patterns) and current:
            sections.append(current)
            current = [block]
        else:
            current.append(block)
    if current:
        sections.append(current)

    groups: list[list[dict]] = []
    for section in sections:
        groups.extend(_pack_by_chars(section, max_chars))
    return groups


def build_chunks(parsed: dict, config: dict | None = None) -> tuple[list[dict], list[str]]:
    """把一份解析产物切成 chunk，返回（chunk 列表, 警告列表）。"""
    cfg = config or load_chunk_config()
    missing = [key for key in REQUIRED_META_KEYS if key not in parsed]
    if missing:
        raise ValueError(f"解析产物缺少元数据字段：{missing}")

    doc_id = parsed["doc_id"]
    version = parsed.get("parser_version")
    if version != EXPECTED_PARSER_VERSION:
        raise ValueError(
            f"{doc_id} 的 parser_version={version}，期望 {EXPECTED_PARSER_VERSION}；"
            "解析器升版后必须全量重解析，禁止新旧格式混进同一索引"
        )

    blocks = parsed.get("blocks") or []
    if not blocks:
        raise ValueError(f"{doc_id} 无文本块，禁止按空文档静默通过")

    warnings: list[str] = []
    groups: list[list[dict]] = []
    for kind, segment in _segment_by_type(blocks):
        if kind == "paragraph":
            groups.extend(
                _split_paragraph_blocks(segment, cfg["max_chars"], cfg["section_patterns"])
            )
        elif kind in ("table_row", "pdf_line"):
            groups.extend(_pack_by_chars(segment, cfg["max_chars"]))
        else:
            warnings.append(f"{doc_id} 出现未知块类型 {kind}，已按字数打包")
            groups.extend(_pack_by_chars(segment, cfg["max_chars"]))

    chunks: list[dict] = []
    for index, group in enumerate(groups, start=1):
        text = "\n".join(block["text"] for block in group)
        if len(text) > cfg["max_chars"]:
            warnings.append(
                f"{doc_id} 第 {index} 个 chunk 长度 {len(text)} 超过 "
                f"max_chars={cfg['max_chars']}（单个原文块过长，未硬切）"
            )
        chunks.append(
            {
                "chunk_id": f"{doc_id}-C{index:03d}",
                "doc_id": doc_id,
                "family_id": parsed["family_id"],
                "title": parsed["title"],
                "doc_no": parsed["doc_no"],
                "issue_date": parsed["issue_date"],
                "version_label": parsed["version_label"],
                "status": parsed["status"],
                "source": parsed["source"],
                "doc_type": parsed["doc_type"],
                "visible_roles": parsed["visible_roles"],
                "block_types": sorted({b["block_type"] for b in group}),
                "source_refs": [b["source_ref"] for b in group],
                "text": text,
                "char_count": len(text),
            }
        )
    return chunks, warnings


def load_parsed(parsed_dir: Path | None = None) -> list[dict]:
    """读取全部解析产物，按文件名排序保证输出确定性。"""
    directory = parsed_dir or (PROJECT_ROOT / "data" / "processed" / "parsed")
    files = sorted(directory.glob("*.json"))
    if not files:
        raise FileNotFoundError(
            f"未找到解析产物：{directory}；请先运行 -m src.ingest.document_parser"
        )
    parsed_list = []
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            parsed_list.append(json.load(f))
    return parsed_list


def build_all(
    parsed_dir: Path | None = None,
    output_path: Path | None = None,
    doc_ids: list[str] | None = None,
) -> dict:
    """切分全部文档并写出 chunks.json，返回完整结果字典。"""
    parsed_list = load_parsed(parsed_dir)
    if doc_ids:
        parsed_list = [p for p in parsed_list if p["doc_id"] in doc_ids]
        if not parsed_list:
            raise SystemExit(f"解析产物中找不到 doc_id：{doc_ids}")

    cfg = load_chunk_config()
    all_chunks: list[dict] = []
    warnings: list[str] = []
    for parsed in parsed_list:
        chunks, chunk_warnings = build_chunks(parsed, cfg)
        all_chunks.extend(chunks)
        warnings.extend(chunk_warnings)

    ids = [chunk["chunk_id"] for chunk in all_chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("chunk_id 重复，索引会互相覆盖")

    result = {
        "chunker_version": CHUNKER_VERSION,
        "source_parser_version": EXPECTED_PARSER_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "max_chars": cfg["max_chars"],
        "document_count": len(parsed_list),
        "chunk_count": len(all_chunks),
        "warnings": warnings,
        "chunks": all_chunks,
    }

    out = output_path or (PROJECT_ROOT / "data" / "processed" / "chunks" / "chunks.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="步骤 6：按块类型分别聚合成 chunk")
    parser.add_argument("--parsed-dir", help="自定义解析产物目录")
    parser.add_argument("--output", help="自定义 chunks.json 输出路径")
    parser.add_argument("--doc-id", help="只切分指定 doc_id；不填则切分全部")
    args = parser.parse_args()

    result = build_all(
        parsed_dir=Path(args.parsed_dir) if args.parsed_dir else None,
        output_path=Path(args.output) if args.output else None,
        doc_ids=[args.doc_id] if args.doc_id else None,
    )
    counts = Counter(chunk["doc_id"] for chunk in result["chunks"])
    for doc_id, count in sorted(counts.items()):
        print(f"[OK] {doc_id} | {count:>2} 个 chunk")
    for warning in result["warnings"]:
        print(f"     [WARN] {warning}")
    print(
        f"切分完成：{result['document_count']} 份文档 / "
        f"{result['chunk_count']} 个 chunk，max_chars={result['max_chars']}"
    )


if __name__ == "__main__":
    main()
