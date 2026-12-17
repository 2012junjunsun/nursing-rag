"""步骤 7 验收测试（二）：双索引构建。

用可注入的假 embedder 验证全部索引逻辑，不需要下载 BGE 模型、不产生 API 费用。
运行：.venv/Scripts/python.exe -m unittest tests.test_build_index -v
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from src.config_loader import load_config
from src.retrieval.build_index import (
    EXPECTED_CHUNKER_VERSION,
    INDEX_VERSION,
    build_all_index,
    build_bm25,
    build_faiss,
    load_chunks,
    load_faiss_index,
)
from src.retrieval.tokenizer import tokenize


class FakeEmbedder:
    """返回确定性的归一化向量，形状与真实模型一致但无需下载模型。"""

    def __init__(self, dimension: int = 512):
        self.dimension = dimension

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        size = len(texts) * self.dimension
        matrix = np.arange(1, size + 1, dtype="float32").reshape(
            len(texts), self.dimension
        )
        if normalize_embeddings:
            matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix


class BadShapeEmbedder:
    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        return np.ones((len(texts),), dtype="float32")


# 步骤 18：测试自包含，chunk 产物来自临时目录的教学文档，
# 绝不再读写真实 data/documents/ 或 data/processed/。
_ENV = None


def setUpModule():
    global _ENV
    from tests.fixtures.sample_env import SampleEnv

    _ENV = SampleEnv(with_chunks=True)


def tearDownModule():
    global _ENV
    if _ENV is not None:
        _ENV.dispose()
        _ENV = None


class TestLoadChunks(unittest.TestCase):
    """输入契约校验，不静默跳过。"""

    def test_project_chunks_loadable(self):
        chunks = load_chunks(_ENV.chunks_path)
        self.assertEqual(len(chunks), 29)
        ids = [c["chunk_id"] for c in chunks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(c["text"].strip() for c in chunks))

    def _write(self, tmp: str, data: dict) -> Path:
        path = Path(tmp) / "chunks.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        return path

    def test_wrong_chunker_version_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = {
                "chunker_version": "0.0.1",
                "chunks": [{"chunk_id": "X-C001", "text": "第一条 目的"}],
            }
            with self.assertRaisesRegex(ValueError, "重新运行步骤 6"):
                load_chunks(self._write(tmp, data))

    def test_duplicate_chunk_ids_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = {
                "chunker_version": EXPECTED_CHUNKER_VERSION,
                "chunks": [
                    {"chunk_id": "X-C001", "text": "第一条 目的"},
                    {"chunk_id": "X-C001", "text": "第二条 范围"},
                ],
            }
            with self.assertRaisesRegex(ValueError, "chunk_id 重复"):
                load_chunks(self._write(tmp, data))

    def test_empty_chunks_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = {"chunker_version": EXPECTED_CHUNKER_VERSION, "chunks": []}
            with self.assertRaisesRegex(ValueError, "chunk 列表为空"):
                load_chunks(self._write(tmp, data))

    def test_empty_text_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = {
                "chunker_version": EXPECTED_CHUNKER_VERSION,
                "chunks": [{"chunk_id": "X-C001", "text": "   "}],
            }
            with self.assertRaisesRegex(ValueError, "text 为空"):
                load_chunks(self._write(tmp, data))


class TestBm25(unittest.TestCase):
    """BM25 语料：中文分词、chunk_id 对齐、可检索。"""

    def test_corpus_aligned_with_chunk_ids(self):
        chunks = load_chunks(_ENV.chunks_path)
        data = build_bm25(chunks)
        self.assertEqual(len(data["corpus"]), len(chunks))
        self.assertEqual(len(data["chunk_ids"]), len(chunks))
        self.assertGreater(data["terms_count"], 10)
        self.assertTrue(all(data["corpus"]))

    def test_threshold_query_can_retrieve_table_chunk(self):
        chunks = load_chunks(_ENV.chunks_path)
        data = build_bm25(chunks)
        scores = BM25Okapi(data["corpus"]).get_scores(tokenize("≤ 12 分 高危"))
        best = data["chunk_ids"][int(np.argmax(scores))]
        hit = next(c for c in chunks if c["chunk_id"] == best)
        self.assertIn("12", hit["text"])

    def test_empty_tokenization_raises(self):
        with self.assertRaisesRegex(ValueError, "分词后为空"):
            build_bm25([{"chunk_id": "X-C001", "text": "≤ ， 。 ｜"}])


class TestFaiss(unittest.TestCase):
    """向量索引：维度、数量、归一化内积、异常形状。"""

    def test_dimension_and_count(self):
        chunks = load_chunks(_ENV.chunks_path)[:5]
        index, ids, dimension = build_faiss(chunks, FakeEmbedder(512))
        self.assertEqual(index.ntotal, 5)
        self.assertEqual(dimension, 512)
        self.assertEqual(ids, [c["chunk_id"] for c in chunks])

    def test_bad_shape_raises(self):
        with self.assertRaisesRegex(ValueError, "输出形状异常"):
            build_faiss(load_chunks(_ENV.chunks_path)[:3], BadShapeEmbedder())


class TestBuildAllIndex(unittest.TestCase):
    """端到端：四个产物、双索引共用主键、版本与配置校验。"""

    def _build(self, tmp: str, dimension: int = 512) -> tuple[dict, Path]:
        out = Path(tmp) / "index"
        meta = build_all_index(
            chunks=load_chunks(_ENV.chunks_path),
            embedder=FakeEmbedder(dimension),
            output_dir=out,
        )
        return meta, out

    def test_four_files_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta, out = self._build(tmp)
            for name in (
                "faiss.index", "chunk_ids.json", "bm25_corpus.json", "index_meta.json"
            ):
                self.assertTrue((out / name).is_file(), f"缺少 {name}")
            self.assertEqual(meta["chunk_count"], 29)
            self.assertEqual(meta["index_version"], INDEX_VERSION)
            self.assertEqual(meta["source_chunker_version"], EXPECTED_CHUNKER_VERSION)
            self.assertEqual(meta["dimension"], 512)

    def test_both_indexes_share_chunk_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, out = self._build(tmp)
            with open(out / "chunk_ids.json", "r", encoding="utf-8") as f:
                ids = json.load(f)
            with open(out / "bm25_corpus.json", "r", encoding="utf-8") as f:
                bm25 = json.load(f)
            self.assertEqual(ids, bm25["chunk_ids"])
            self.assertEqual(len(bm25["corpus"]), len(ids))

    def test_faiss_file_reloadable(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, out = self._build(tmp)
            index = load_faiss_index(out / "faiss.index")
            self.assertEqual(index.ntotal, 29)
            self.assertEqual(index.d, 512)

    def test_chinese_windows_path_writes_and_reloads(self):
        # 回归：真实项目路径 D:/护理部rag/ 含中文，FAISS 的 C++ fopen 会失败
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "护理部索引"
            meta = build_all_index(
                chunks=load_chunks(_ENV.chunks_path), embedder=FakeEmbedder(512), output_dir=out
            )
            self.assertTrue((out / "faiss.index").is_file())
            index = load_faiss_index(out / "faiss.index")
            self.assertEqual(index.ntotal, meta["chunk_count"])
            self.assertEqual(index.d, 512)

    def test_model_cache_dir_is_inside_project(self):
        cfg = load_config()["embedding"]
        self.assertEqual(cfg["cache_dir"], "data/models")
        self.assertEqual(cfg["hf_endpoint"], "https://hf-mirror.com")

    def test_query_instruction_recorded_in_meta(self):
        with tempfile.TemporaryDirectory() as tmp:
            meta, _ = self._build(tmp)
            self.assertTrue(meta["query_instruction"].strip())
            self.assertIn("BAAI", meta["embedding_model"])
            self.assertGreater(meta["terms_count"], 10)

    def test_dimension_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "不符"):
                self._build(tmp, dimension=8)


if __name__ == "__main__":
    unittest.main()
