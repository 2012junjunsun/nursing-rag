"""步骤 7：向量化与双索引入库。

输入：data/processed/chunks/chunks.json（步骤 6 产物）
输出：data/index/ 下的四个文件（该目录已被 .gitignore 排除）

  faiss.index        FAISS IndexFlatIP（向量已归一化，内积即余弦相似度）
  chunk_ids.json     双索引共用的主键列表；向量的第 i 行 <-> chunk_ids[i]
  bm25_corpus.json   分词后的语料 + 同一组 chunk_ids，加载时用 BM25Okapi 重建
  index_meta.json    版本、模型、维度、构建时间等，供步骤 8 校验

设计要点：
1. 向量索引与 BM25 必须共用同一组 chunk_id，步骤 8 才能合并去重。
2. BM25 只落盘「纯数据」（分词后的列表），不 pickle 对象，跨机器可重建。
3. BGE 模型采用 fastembed(ONNX Runtime) 后端并惰性导入；验收测试可注入
   假 embedder，不需要下载模型即可验证全部索引逻辑。
4. 国内直连 huggingface.co 不通，模型端点由 config.yaml 的 hf_endpoint 指定。

运行：.venv/Scripts/python.exe -m src.retrieval.build_index
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.config_loader import PROJECT_ROOT, load_config
from src.retrieval.tokenizer import load_terms, tokenize

INDEX_VERSION = "0.1.0"
EXPECTED_CHUNKER_VERSION = "0.1.0"

CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks" / "chunks.json"
INDEX_DIR = PROJECT_ROOT / "data" / "index"


def load_chunks(path: Path | None = None) -> list[dict]:
    """读取步骤 6 的 chunk 产物并做契约校验。"""
    target = path or CHUNKS_PATH
    if not target.is_file():
        raise FileNotFoundError(
            f"未找到 chunk 产物：{target}；请先运行 -m src.ingest.chunker"
        )
    with open(target, "r", encoding="utf-8") as f:
        data = json.load(f)

    version = data.get("chunker_version")
    if version != EXPECTED_CHUNKER_VERSION:
        raise ValueError(
            f"chunker_version={version}，期望 {EXPECTED_CHUNKER_VERSION}；"
            "请重新运行步骤 6，禁止旧 chunk 混入索引"
        )
    chunks = data.get("chunks") or []
    if not chunks:
        raise ValueError("chunk 列表为空，禁止按空索引静默通过")

    ids = [chunk["chunk_id"] for chunk in chunks]
    if len(ids) != len(set(ids)):
        raise ValueError("chunk_id 重复，双索引无法对齐")
    for chunk in chunks:
        if not chunk.get("text", "").strip():
            raise ValueError(f"{chunk['chunk_id']} 的 text 为空")
    return chunks


def build_bm25(chunks: list[dict]) -> dict:
    """构造 BM25 所需的纯数据，并冒烟验证可被 BM25Okapi 重建。"""
    corpus = [tokenize(chunk["text"]) for chunk in chunks]
    empty = [
        chunk["chunk_id"]
        for chunk, tokens in zip(chunks, corpus)
        if not tokens
    ]
    if empty:
        raise ValueError(f"以下 chunk 分词后为空：{empty}")

    bm25 = BM25Okapi(corpus)
    probe = bm25.get_scores(["压疮"])
    if len(probe) != len(chunks):
        raise ValueError("BM25 打分数量与 chunk 数量不一致")

    return {
        "chunk_ids": [chunk["chunk_id"] for chunk in chunks],
        "corpus": corpus,
        "terms_count": len(load_terms()),
    }


def build_faiss(chunks: list[dict], embedder) -> tuple[object, list[str], int]:
    """向量化并写入 FAISS；返回（索引, chunk_ids, 向量维度）。"""
    texts = [chunk["text"] for chunk in chunks]
    vectors = embedder.encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    )
    matrix = np.asarray(vectors, dtype="float32")
    if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
        raise ValueError(
            f"Embedding 输出形状异常：{matrix.shape}，期望 ({len(chunks)}, dim)"
        )

    dimension = int(matrix.shape[1])
    index = faiss.IndexFlatIP(dimension)
    index.add(matrix)
    if index.ntotal != len(chunks):
        raise ValueError("FAISS 写入数量与 chunk 数量不一致")
    return index, [chunk["chunk_id"] for chunk in chunks], dimension


def load_faiss_index(path: Path | None = None):
    """从文件回读 FAISS 索引。

    同样避开 faiss.read_index 的 C++ fopen：用 Python 读字节再反序列化，
    这样在含中文的 Windows 项目路径下也能正常工作。
    """
    target = path or (INDEX_DIR / "faiss.index")
    if not target.is_file():
        raise FileNotFoundError(f"FAISS 索引不存在：{target}")
    with open(target, "rb") as f:
        raw = f.read()
    if not raw:
        raise ValueError(f"FAISS 索引文件为空：{target}")
    buffer = np.frombuffer(raw, dtype="uint8").copy()
    return faiss.deserialize_index(buffer)


class LocalBgeEmbedder:
    """把 fastembed(ONNX Runtime) 包装成 build_faiss 需要的 encode 接口。

    为何不用 sentence-transformers：它会拉入 torch（Windows wheel 200MB+），
    实测本机 PyPI 仅约 30 kB/s，18 分钟只推进 18MB，安装不可行。ONNX 后端
    用的是同一个 BAAI/bge-small-zh-v1.5 模型、同样是 512 维，但依赖从 GB 级
    降到约 30MB，更适合 16G 内存与整个项目目录迁移到其他电脑。
    """

    def __init__(self, model_name: str | None = None):
        cfg = load_config().get("embedding", {})
        endpoint = cfg.get("hf_endpoint")
        if endpoint:
            os.environ.setdefault("HF_ENDPOINT", endpoint)

        from fastembed import TextEmbedding

        self.model_name = model_name or cfg.get("model", "BAAI/bge-small-zh-v1.5")
        # 默认缓存在系统临时目录，重启可能被清理；改放项目内，随目录整体迁移
        cache_dir = PROJECT_ROOT / cfg.get("cache_dir", "data/models")
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.model = TextEmbedding(
            model_name=self.model_name, cache_dir=str(cache_dir)
        )

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        """返回 (N, dim) 的 float32 矩阵，默认做 L2 归一化。"""
        vectors = np.asarray(list(self.model.embed(texts)), dtype="float32")
        if vectors.ndim != 2:
            raise ValueError(f"fastembed 输出形状异常：{vectors.shape}")
        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.maximum(norms, 1e-12)
        return vectors


def load_embedder(model_name: str | None = None):
    """加载本地 BGE 模型（ONNX Runtime 后端），端点由配置指定。"""
    return LocalBgeEmbedder(model_name)


def build_all_index(
    chunks: list[dict] | None = None,
    embedder=None,
    output_dir: Path | None = None,
    model_name: str | None = None,
) -> dict:
    """构建双索引并落盘，返回索引元信息。"""
    cfg = load_config().get("embedding", {})
    chunks = chunks or load_chunks()
    target_dir = output_dir or INDEX_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    bm25 = build_bm25(chunks)
    index, vector_ids, dimension = build_faiss(
        chunks, embedder if embedder is not None else load_embedder(model_name)
    )

    if bm25["chunk_ids"] != vector_ids:
        raise ValueError("双索引 chunk_id 顺序不一致，步骤 8 无法合并去重")
    expected_dim = cfg.get("dimension")
    if expected_dim and dimension != int(expected_dim):
        raise ValueError(
            f"模型输出维度 {dimension} 与 config.yaml 的 {expected_dim} 不符"
        )

    chunk_ids = vector_ids
    # Windows 中文路径下 faiss.write_index 的 C++ fopen 会失败，
    # 改用「内存序列化 + Python 写文件」，字节内容与原生格式完全一致。
    index_path = target_dir / "faiss.index"
    payload = np.asarray(faiss.serialize_index(index), dtype="uint8").tobytes()
    with open(index_path, "wb") as f:
        f.write(payload)
    with open(target_dir / "chunk_ids.json", "w", encoding="utf-8") as f:
        json.dump(chunk_ids, f, ensure_ascii=False, indent=2)
    with open(target_dir / "bm25_corpus.json", "w", encoding="utf-8") as f:
        json.dump(bm25, f, ensure_ascii=False, indent=2)

    meta = {
        "index_version": INDEX_VERSION,
        "source_chunker_version": EXPECTED_CHUNKER_VERSION,
        "embedding_model": model_name or cfg.get("model", "BAAI/bge-small-zh-v1.5"),
        "dimension": dimension,
        "chunk_count": len(chunks),
        "terms_count": bm25["terms_count"],
        "vector_metric": "cosine (IndexFlatIP + normalized embeddings)",
        "query_instruction": cfg.get("query_instruction", ""),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(target_dir / "index_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 写后立刻回读校验：中文路径、序列化格式一旦有问题，必须在此暴露，
    # 不能等到步骤 8 检索时才发现索引不可用。
    reloaded = load_faiss_index(index_path)
    if reloaded.ntotal != len(chunks) or reloaded.d != dimension:
        raise ValueError("FAISS 索引回读校验失败，产物不可用")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="步骤 7：向量化与双索引入库")
    parser.add_argument("--chunks", help="自定义 chunks.json 路径")
    parser.add_argument("--output-dir", help="自定义索引输出目录")
    parser.add_argument("--model", help="覆盖 config.yaml 中的 embedding 模型名")
    args = parser.parse_args()

    chunks = load_chunks(Path(args.chunks) if args.chunks else None)
    print(f"载入 {len(chunks)} 个 chunk，开始构建双索引……")
    meta = build_all_index(
        chunks=chunks,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        model_name=args.model,
    )
    print(f"[OK] FAISS 索引：{meta['chunk_count']} 条 / {meta['dimension']} 维")
    print(f"[OK] BM25 语料：{meta['terms_count']} 个护理术语已注册")
    print(f"[OK] 模型：{meta['embedding_model']}")
    print(f"索引输出目录：{args.output_dir or INDEX_DIR}")


if __name__ == "__main__":
    main()
