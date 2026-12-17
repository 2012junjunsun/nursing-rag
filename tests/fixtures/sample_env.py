"""步骤 18：测试自包含环境搭建。

真实文档导入后，测试绝不能读写 data/documents/ 和真实台账。
本模块在临时目录生成 5 份教学虚构文档 + 对应解析产物 + chunk 产物，
供需要端到端链路的测试注入，用完由调用方清理。
"""

import tempfile
from pathlib import Path

from src.config_loader import PROJECT_ROOT
from src.ingest.chunker import build_all
from src.ingest.document_parser import parse_all
from src.ingest.ledger import load_ledger
from tests.make_sample_docs import main as make_sample_docs

TEACHING_LEDGER = PROJECT_ROOT / "tests" / "fixtures" / "teaching_ledger.csv"


class SampleEnv:
    """临时教学文档环境。调用 dispose() 清理。"""

    def __init__(self, with_chunks: bool = False):
        self.tmp = tempfile.TemporaryDirectory(prefix="rag_sample_")
        self.root = Path(self.tmp.name)
        self.rows = load_ledger(TEACHING_LEDGER)
        self.docs = make_sample_docs(
            output_root=self.root, rows=self.rows, verbose=False
        )
        self.parsed_dir = self.root / "data" / "processed" / "parsed"
        self.parse_all()
        self.chunks_path = None
        if with_chunks:
            self.chunks_path = self.root / "data" / "processed" / "chunks" / "chunks.json"
            self.chunks_path.parent.mkdir(parents=True, exist_ok=True)
            build_all(
                parsed_dir=self.parsed_dir,
                output_path=self.chunks_path,
            )

    def parse_all(self):
        return parse_all(
            rows=self.rows,
            output_dir=self.parsed_dir,
            project_root=self.root,
        )

    def doc_path(self, filename: str) -> Path:
        """按原始文件名取临时文档路径，支持外院参考子目录。"""
        matches = [p for p in self.docs if p.name == filename]
        if not matches:
            raise KeyError(f"fixture 中无文档: {filename}")
        return matches[0]

    def dispose(self):
        self.tmp.cleanup()
