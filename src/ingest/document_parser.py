"""步骤 5：制度文档解析与清洗。

设计约束（护理场景，务必遵守）：

1. 解析全入库：废止版、外院参考同样解析，status/source 等标签随 JSON 一起
   保存。过滤发生在检索层（步骤 8），不在解析层删除，以便历史版本可查。
2. 只清洗排版噪音，绝不改写正文：数字、单位、阈值、日期、标点一概不动。
   护理考核依赖精确数值，例如「每 2 小时」「≤ 12 分」「24 小时内」。
3. 不静默：扫描件 PDF 无文字层、Word 含表格、台账登记的文件缺失，
   一律显式报错或写入 warnings，绝不假装解析成功。
4. 溯源：每个文本块保留原文位置（Word 正文流序号 / PDF 页码 + 行号），
   供后续 L3 句级引用使用。source_ref 形如 "D-0088#p5"。

步骤 5b 增量：Word 表格按「每行一块 + 拼接表头」入库，source_ref 形如
"D-0088#t0-r2"（第 0 张表、第 2 行）；合并单元格按底层单元格对象去重。
解析器输出契约已变化，版本升至 0.2.0，旧产物必须全量重新解析。

输入：metadata/document_ledger.csv + data/documents/ 下的原件
输出：data/processed/parsed/<doc_id>.json（该目录已被 .gitignore 排除）

运行：.venv/Scripts/python.exe -m src.ingest.document_parser
"""

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from src.config_loader import PROJECT_ROOT
from src.ingest.ledger import load_ledger

PARSER_VERSION = "0.2.0"

# 孤立页码行。刻意只收录带明确页码特征的两种写法：
#   - "- 1 -" / "— 2 —" 这类装饰线包裹的页码
#   - "第 3 页" / "第 3 页 / 共 10 页"
# 不收录「纯数字行」，也不收录 "1/10" 形式：后者会误伤单独成行的
# 血压值 "120/80"、比值型检验结果等护理关键数值。宁可多留一行噪音，
# 也绝不误删正文数据。
PAGE_MARKER_PATTERNS = [
    re.compile(r"^[-—–－~]\s*\d+\s*[-—–－~]$"),
    re.compile(r"^第\s*\d+\s*页(\s*/\s*共\s*\d+\s*页)?$"),
]


@dataclass
class Block:
    """一个清洗后的文本块。

    text        : 清洗后的正文，可直接送入步骤 6 分块
    page        : PDF 页码（从 1 开始）；Word 为 None
    para_index  : 原文中的位置序号（Word=段落下标，PDF=行下标），允许跳跃
                  ——跳跃是刻意的，清洗只丢弃噪音块，不重编号，才能对回原文
    source_ref  : 句级溯源标识，形如 "D-0088#p5" 或 "D-0301#pg1-l3"
    block_type  : "paragraph" / "pdf_line" / "table_row"，
                  便于后续按类型差异化分块（表格行建议合并成 chunk）
    """

    text: str
    page: int | None
    para_index: int
    source_ref: str
    block_type: str


def clean_line(line: str) -> str:
    """清洗单行排版噪音，不改写字词与数值。

    Word 常见全角空格 U+3000、PDF 常见不换行空格 U+00A0，先统一成半角空格；
    再把行内连续空格/制表符压成 1 个；最后去掉首尾空白。
    """
    text = line.replace("\u3000", " ").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def is_noise_line(line: str) -> bool:
    """判断是否应丢弃的行：空行或孤立页码。

    函数内部先做一次归一化，因此传原始行或清洗后的行都得到同样结果，
    调用方不必记得「先 clean_line 再判定」。clean_line 是幂等的
    （重复执行结果不变），多跑一次不会改变正文。
    """
    normalized = clean_line(line)
    if not normalized:
        return True
    return any(pattern.match(normalized) for pattern in PAGE_MARKER_PATTERNS)


def _sha256(path: Path) -> str:
    """计算原件字节的 SHA-256，用于检测文档被悄悄替换。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _row_values(row) -> list[str]:
    """取出一行中真正不同的单元格文本，跳过合并单元格的重复引用。

    Word 横向/纵向合并时，row.cells 会多次返回同一个底层 <w:tc> 元素。
    用 `cell._tc` 的对象身份去重，并持有引用避免对象被回收后 id 复用；
    绝不按文本内容去重——护理表格里相邻两格同为「高危」是合法数据。
    """
    values: list[str] = []
    seen_tc: list = []
    for cell in row.cells:
        if any(cell._tc is tc for tc in seen_tc):
            continue
        seen_tc.append(cell._tc)
        values.append(clean_line(cell.text))
    return values


def _table_blocks(
    table: Table, doc_id: str, table_index: int, para_index: int
) -> tuple[list[Block], list[str]]:
    """把一张 Word 表格转成「每行一块 + 表头前缀」的文本块。

    表头自动识别：前两行中第一个「非空单元格 >= 2」的行作为列名行；
    合并标题行（去重后只剩 1 格）会被跳过，并单独成一个块保留上下文。
    数据行统一带表头前缀，避免「9 分｜高危」离开表头后失去语义。
    """
    blocks: list[Block] = []
    warnings: list[str] = []
    rows = [_row_values(row) for row in table.rows]
    if not rows:
        return blocks, warnings

    header_index = 0
    for i, values in enumerate(rows[:2]):
        if sum(1 for v in values if v) >= 2:
            header_index = i
            break

    def make_block(text: str, row_index: int) -> Block:
        return Block(
            text=text,
            page=None,
            para_index=para_index,
            source_ref=f"{doc_id}#t{table_index}-r{row_index}",
            block_type="table_row",
        )

    for i in range(header_index):
        title = "｜".join(v for v in rows[i] if v)
        if title and not is_noise_line(title):
            blocks.append(make_block(title, i))

    header = rows[header_index]
    prefix = "｜".join(header) + "："
    data_count = 0
    for row_index in range(header_index + 1, len(rows)):
        values = list(rows[row_index])
        if not any(values):
            continue  # 全空行是排版噪音
        if len(values) < len(header):
            warnings.append(
                f"表格 {table_index} 第 {row_index} 行列数 {len(values)} "
                f"少于表头 {len(header)}，已按空值补齐"
            )
            values += [""] * (len(header) - len(values))
        text = prefix + "｜".join(values)
        if is_noise_line(text):
            continue
        blocks.append(make_block(text, row_index))
        data_count += 1

    if data_count == 0:
        # 只有表头没有数据时，表头本身也要入库，不能静默丢失
        header_text = "｜".join(v for v in header if v)
        if header_text:
            blocks.append(make_block(header_text, header_index))
    return blocks, warnings


def read_docx(path: Path, doc_id: str) -> tuple[list[Block], list[str]]:
    """按原文顺序读取 Word 段落与表格，返回（文本块列表, 警告列表）。

    iter_inner_content() 按文档真实顺序交替产出 Paragraph 与 Table；
    统一编号 para_index 表示正文流位置，表格的多个块共享同一个位置号，
    行级定位由 source_ref 中的 -rN 承担。
    """
    doc = Document(str(path))
    blocks: list[Block] = []
    warnings: list[str] = []
    table_index = 0

    for para_index, item in enumerate(doc.iter_inner_content()):
        if isinstance(item, Paragraph):
            text = clean_line(item.text)
            if is_noise_line(text):
                continue
            blocks.append(
                Block(
                    text=text,
                    page=None,
                    para_index=para_index,
                    source_ref=f"{doc_id}#p{para_index}",
                    block_type="paragraph",
                )
            )
        elif isinstance(item, Table):
            table_blocks, table_warnings = _table_blocks(
                item, doc_id, table_index, para_index
            )
            blocks.extend(table_blocks)
            warnings.extend(table_warnings)
            table_index += 1
        else:
            warnings.append(f"未处理的正文元素类型：{type(item).__name__}")

    return blocks, warnings


def read_pdf(path: Path, doc_id: str) -> tuple[list[Block], list[str]]:
    """读取文字版 PDF，返回（文本块列表, 警告列表）。

    pypdf 按页返回文本，换行可能是排版换行而非语义换行；这里按行切块，
    真正的语义合并留到步骤 6 分块时处理。
    扫描件（图片 PDF）没有文字层，extract_text 为空，必须显式报错。
    """
    reader = PdfReader(str(path))
    blocks: list[Block] = []
    warnings: list[str] = []

    for page_number, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        for line_index, raw_line in enumerate(raw_text.splitlines()):
            text = clean_line(raw_line)
            if is_noise_line(text):
                continue
            blocks.append(
                Block(
                    text=text,
                    page=page_number,
                    para_index=line_index,
                    source_ref=f"{doc_id}#pg{page_number}-l{line_index}",
                    block_type="pdf_line",
                )
            )

    if not blocks:
        raise ValueError(
            f"{path.name} 未抽取到任何文字，疑似扫描件/图片 PDF；"
            "需要 OCR 后才能入库，禁止按空文档静默处理"
        )
    return blocks, warnings


def parse_document(row: dict, project_root: Path | None = None) -> dict:
    """按台账一行解析一份文档，返回可落盘的字典（含元数据 + 文本块）。"""
    root = project_root or PROJECT_ROOT
    relative_path = row["file_path"].strip()
    path = root / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"台账登记的文件不存在：{relative_path}")

    doc_id = row["doc_id"].strip()
    suffix = path.suffix.lower()
    if suffix == ".docx":
        blocks, warnings = read_docx(path, doc_id)
    elif suffix == ".pdf":
        blocks, warnings = read_pdf(path, doc_id)
    else:
        raise ValueError(f"不支持的文档格式：{relative_path}（仅支持 .docx / .pdf）")

    if not blocks:
        raise ValueError(f"{relative_path} 清洗后无有效文本块")

    raw_count = len(blocks)
    return {
        "doc_id": doc_id,
        "family_id": row["family_id"].strip(),
        "title": row["title"].strip(),
        "doc_no": row["doc_no"].strip(),
        "issue_date": row["issue_date"].strip(),
        "version_label": row["version_label"].strip(),
        "status": row["status"].strip(),
        "source": row["source"].strip(),
        "doc_type": row["doc_type"].strip(),
        "visible_roles": row["visible_roles"].strip(),
        "file_path": relative_path,
        "checksum": _sha256(path),
        "parser_version": PARSER_VERSION,
        "parsed_at": datetime.now().isoformat(timespec="seconds"),
        "block_count": raw_count,
        "warnings": warnings,
        "blocks": [asdict(block) for block in blocks],
    }


def parse_all(
    rows: list[dict] | None = None,
    output_dir: Path | None = None,
    project_root: Path | None = None,
) -> list[Path]:
    """解析台账全部文档并逐份写出 JSON，返回写出的文件路径列表。"""
    root = project_root or PROJECT_ROOT
    target_dir = output_dir or (root / "data" / "processed" / "parsed")
    target_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for row in rows if rows is not None else load_ledger():
        parsed = parse_document(row, project_root=root)
        out_path = target_dir / f"{parsed['doc_id']}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(parsed, f, ensure_ascii=False, indent=2)
        written.append(out_path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="步骤 5：按台账解析并清洗制度文档")
    parser.add_argument("--doc-id", help="只解析指定 doc_id；不填则解析全部")
    parser.add_argument("--output-dir", help="自定义 JSON 输出目录")
    args = parser.parse_args()

    rows = load_ledger()
    if args.doc_id:
        rows = [r for r in rows if r["doc_id"].strip() == args.doc_id]
        if not rows:
            raise SystemExit(f"台账中找不到 doc_id={args.doc_id}")
    output_dir = Path(args.output_dir) if args.output_dir else None

    written = parse_all(rows=rows, output_dir=output_dir)
    for path in written:
        with open(path, "r", encoding="utf-8") as f:
            parsed = json.load(f)
        print(
            f"[OK] {parsed['doc_id']} | {parsed['status']:<6} | "
            f"{parsed['block_count']:>2} 块 | {parsed['file_path']}"
        )
        for warning in parsed["warnings"]:
            print(f"     [WARN] {warning}")
    print(f"解析完成：{len(written)} 份 -> {written[0].parent if written else '无'}")


if __name__ == "__main__":
    main()
