"""生成构造的模拟制度文档，仅用于步骤 5 验收，不含任何真实患者或院内信息。

按 metadata/document_ledger.csv 的 file_path 逐一生成，使解析模块能按台账定位文件。
故意放入：全角空格、连续空行、孤立页码、行首尾空白——供 clean_text 验证。
Word 末尾另附一张虚构分级表，含横向合并表头、数值阈值与空单元格——供步骤 5b 验证。
运行：.venv/Scripts/python.exe -m tests.make_sample_docs
"""

from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from src.config_loader import PROJECT_ROOT
from src.ingest.ledger import load_ledger

DISCLAIMER = "【教学虚构文档·仅用于步骤5解析验收·非本院制度】"


def _docx_paragraphs(doc_id: str, status: str, version: str) -> list[str]:
    """返回带脏数据的段落列表。"""
    return [
        f"压疮预防与护理制度（{version}）",
        DISCLAIMER,
        f"文档编号：{doc_id}　状态：{status}",   # 含全角空格
        "",
        "",
        "  第一条　目的  ",                      # 行首尾空白 + 全角空格
        "为规范住院患者压力性损伤的预防与护理，制定本制度。",
        "",
        "第二条　适用范围",
        "适用于全院各护理单元住院患者的压力性损伤风险评估与预防。",
        "",
        "  第三条　评估要求",
        "1.1　入院后 2 小时内完成 Braden 量表首次评估。",
        "1.2　评分 ≤ 12 分列为高危，每班复评并记录。",
        "1.3　评分 13–14 分列为中危，每日复评一次。",
        "",
        "- 1 -",                                 # 孤立页码
        "",
        "第四条　预防措施",
        "4.1　高危患者每 2 小时变换体位一次，使用减压敷料。",
        "4.2　保持床单位平整干燥，避免剪切力与摩擦力。",
        "4.3　每班检查器械接触部位皮肤，记录器械相关压力性损伤。",
        "",
        "　　第五条　上报流程",                   # 全角空格缩进
        "发现 2 期及以上院内压力性损伤，24 小时内经不良事件系统上报护理部。",
        "",
        "本制度自发布之日起施行，由护理部负责解释。",
    ]


def _add_braden_table(doc) -> None:
    """追加一张虚构分级表：合并表头 + 数值阈值 + 空单元格。

    第 0 行横向合并 3 列，python-docx 遍历 row.cells 时会重复返回同一底层
    单元格 3 次——正好用来验证解析器按单元格对象去重、而不是按文字去重。
    """
    table = doc.add_table(rows=5, cols=3)
    table.cell(0, 0).merge(table.cell(0, 2))
    table.cell(0, 0).text = "风险评估分级表（教学示例）"
    rows = [
        ["Braden 评分", "危险等级", "复评频次"],
        ["≤ 12 分", "高危", "每班复评并记录"],
        ["13–14 分", "中危", "每日复评一次"],
        ["15–18 分", "低危", ""],              # 故意留空，验证空位不丢失
    ]
    for r, values in enumerate(rows, start=1):
        for c, value in enumerate(values):
            table.cell(r, c).text = value


def make_docx(path: Path, doc_id: str, status: str, version: str) -> None:
    """生成一份带脏数据的 Word 文档（正文段落 + 表格）。"""
    doc = Document()
    for line in _docx_paragraphs(doc_id, status, version):
        doc.add_paragraph(line)
    _add_braden_table(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)


def make_pdf(path: Path, doc_id: str, status: str) -> None:
    """生成一份中文文字版 PDF（非扫描件），用内置 CID 字体避免外部字体依赖。"""
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    style = ParagraphStyle(
        name="CN", fontName="STSong-Light", fontSize=11, leading=18,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = SimpleDocTemplate(str(path), pagesize=A4)
    lines = [
        "压力性损伤预防护理规范（外院参考示例）",
        DISCLAIMER,
        f"文档编号：{doc_id}　状态：{status}",
        "",
        "第一条　本规范为外院参考资料，非本院制度，不得直接作为执行依据。",
        "第二条　入院后完成风险评估，高危患者制定个体化预防方案。",
        "第三条　每 2 小时变换体位，保持皮肤清洁干燥。",
        "第四条　本规范数值均为教学示例，不代表任何质量目标值。",
    ]
    story = []
    for line in lines:
        story.append(Paragraph(line if line else "&nbsp;", style))
        story.append(Spacer(1, 4))
    pdf.build(story)


def main(
    output_root: Path | None = None,
    rows: list[dict] | None = None,
    verbose: bool = True,
) -> list[Path]:
    """生成教学虚构文档。

    参数：
    - output_root：文件写入根目录。测试必须传临时目录，禁止写真实 data/documents/。
    - rows：台账行（含相对 file_path）。默认读真实台账。
    - verbose：是否打印进度。

    返回写出的文件路径列表，便于测试注入 parse_all(project_root=...)。
    """
    root = output_root or PROJECT_ROOT
    ledger_rows = rows if rows is not None else load_ledger()
    made: list[Path] = []
    for row in ledger_rows:
        rel = row["file_path"]
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        suffix = path.suffix.lower()
        if suffix == ".docx":
            make_docx(path, row["doc_id"], row["status"], row["version_label"])
        elif suffix == ".pdf":
            make_pdf(path, row["doc_id"], row["status"])
        else:
            raise ValueError(f"不支持的扩展名: {rel}")
        made.append(path)
        if verbose:
            print(f"[OK] {path}")
    if verbose:
        print(f"生成完成: {len(made)} 份模拟文档（均为教学虚构内容）")
    return made


if __name__ == "__main__":
    main()
