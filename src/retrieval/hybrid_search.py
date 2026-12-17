"""步骤 8：混合检索（向量 + BM25，RRF 融合）。

执行顺序（每一步都有明确职责，不要合并）：

  向量检索 → 相似度阈值拒答 → BM25 检索 → RRF 融合去重 →
  召回后过滤（版本/来源/权限）→ 近重复去重 → 截断 top_k

设计约束：

1. 阈值拒答在**调用云端模型之前**完成。最高向量分低于
   `llm.similarity_threshold` 时直接返回「资料库中未找到相关规定」，
   不组装上下文、不产生任何 API 费用。
2. 版本与权限过滤发生在**召回之后**。解析层是全入库的，若在建索引时
   物理删掉废止版，历史版本就查不到了。
3. 向量 query 加 `query_instruction` 前缀（BGE 官方建议），文档侧不加；
   BM25 query 必须用与建索引时相同的 `tokenize()`，否则词元不一致。
4. RRF 只用名次，不受余弦（0~1）与 BM25（无上界）分数尺度差异影响。

运行：.venv/Scripts/python.exe -m src.retrieval.hybrid_search "高危患者评分阈值"
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from src.config_loader import PROJECT_ROOT, load_config
from src.retrieval.build_index import (
    INDEX_DIR,
    load_chunks,
    load_embedder,
    load_faiss_index,
)
from src.retrieval.tokenizer import tokenize

DEFAULT_RRF_K = 60


def role_allowed(visible_roles: str, role: str | None) -> bool:
    """判断角色是否可见该 chunk。未指定角色视为本机自用，全部放行。"""
    if not role or visible_roles.strip() == "全部":
        return True
    allowed = {
        item.strip()
        for item in re.split(r"[;；,，]", visible_roles)
        if item.strip()
    }
    return role in allowed


class HybridSearcher:
    """加载双索引并提供混合检索；embedder 可注入，便于无模型验收。"""

    def __init__(self, index_dir=None, chunks=None, embedder=None, config=None):
        self.cfg = config or load_config()
        self.index_dir = Path(index_dir) if index_dir else INDEX_DIR
        self.chunks = chunks if chunks is not None else load_chunks()
        self.by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}

        self.faiss_index = load_faiss_index(self.index_dir / "faiss.index")
        with open(self.index_dir / "chunk_ids.json", "r", encoding="utf-8") as f:
            self.chunk_ids = json.load(f)
        with open(self.index_dir / "bm25_corpus.json", "r", encoding="utf-8") as f:
            bm25_data = json.load(f)
        with open(self.index_dir / "index_meta.json", "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        if bm25_data["chunk_ids"] != self.chunk_ids:
            raise ValueError("双索引 chunk_id 不一致，无法按名次融合")
        if self.faiss_index.ntotal != len(self.chunk_ids):
            raise ValueError("FAISS 向量数量与 chunk_ids 长度不一致")
        missing = [cid for cid in self.chunk_ids if cid not in self.by_id]
        if missing:
            raise ValueError(f"索引中的 chunk 缺少元数据：{missing[:5]}")

        self.bm25 = BM25Okapi(bm25_data["corpus"])
        self.embedder = embedder if embedder is not None else load_embedder()

    def _vector_search(self, query: str, top_n: int) -> list[tuple[str, float, int]]:
        instruction = self.cfg.get("embedding", {}).get("query_instruction", "")
        vector = np.asarray(
            self.embedder.encode(
                [instruction + query],
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype="float32",
        )
        limit = min(top_n, self.faiss_index.ntotal)
        scores, indices = self.faiss_index.search(vector, limit)
        hits = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0:
                continue
            hits.append((self.chunk_ids[int(idx)], float(score), rank))
        return hits

    def _bm25_search(self, query: str, top_n: int) -> list[tuple[str, float, int]]:
        scores = self.bm25.get_scores(tokenize(query))
        pairs = [
            (self.chunk_ids[i], float(scores[i]))
            for i in range(len(scores))
            if scores[i] > 0
        ]
        pairs.sort(key=lambda item: -item[1])
        return [
            (cid, score, rank)
            for rank, (cid, score) in enumerate(pairs[:top_n], start=1)
        ]

    @staticmethod
    def _rrf_merge(vector_hits, bm25_hits, k: int = DEFAULT_RRF_K) -> list[dict]:
        """倒数排名融合：同一 chunk 在两路出现时分数累加，天然完成合并。"""
        merged: dict[str, dict] = {}

        def blank(cid: str) -> dict:
            return {
                "chunk_id": cid,
                "rrf_score": 0.0,
                "vector_score": None,
                "vector_rank": None,
                "bm25_score": None,
                "bm25_rank": None,
            }

        for cid, score, rank in vector_hits:
            entry = merged.setdefault(cid, blank(cid))
            entry["rrf_score"] += 1.0 / (k + rank)
            entry["vector_score"] = score
            entry["vector_rank"] = rank
        for cid, score, rank in bm25_hits:
            entry = merged.setdefault(cid, blank(cid))
            entry["rrf_score"] += 1.0 / (k + rank)
            entry["bm25_score"] = score
            entry["bm25_rank"] = rank
        return sorted(
            merged.values(), key=lambda e: (-e["rrf_score"], e["chunk_id"])
        )

    def _filter(self, rows, role, include_history, include_external) -> list[dict]:
        kept = []
        for row in rows:
            chunk = self.by_id[row["chunk_id"]]
            if not include_history and chunk["status"] != "现行":
                continue
            if not include_external and chunk["source"] != "本院":
                continue
            if not role_allowed(chunk.get("visible_roles", ""), role):
                continue
            kept.append(row)
        return kept

    def _dedupe(self, rows, enabled: bool = True) -> list[dict]:
        """按去空白后的文本指纹去重；同指纹优先保留「现行 + 本院」。"""
        if not enabled:
            return rows
        ordered = sorted(
            rows,
            key=lambda r: (
                not (
                    self.by_id[r["chunk_id"]]["status"] == "现行"
                    and self.by_id[r["chunk_id"]]["source"] == "本院"
                ),
                -r["rrf_score"],
            ),
        )
        seen, kept = set(), []
        for row in ordered:
            text = self.by_id[row["chunk_id"]]["text"]
            fingerprint = hashlib.md5(
                re.sub(r"\s+", "", text).encode("utf-8")
            ).hexdigest()
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            kept.append(row)
        return sorted(kept, key=lambda r: -r["rrf_score"])

    def _refused(self, query, reason, max_sim, threshold, stats) -> dict:
        return {
            "query": query,
            "refused": True,
            "reason": reason,
            "max_similarity": round(float(max_sim), 4),
            "threshold": float(threshold),
            # 与正常返回体保持同一字段契约：拒答时更需要暴露判据信号
            "refusal_signals": stats.get("refusal_signals"),
            "results": [],
            "stats": stats,
        }

    def search(
        self,
        query: str,
        top_k: int | None = None,
        role: str | None = None,
        include_history: bool = False,
        include_external: bool = False,
    ) -> dict:
        """执行一次混合检索；拒答发生在任何云端调用之前。"""
        if not query or not query.strip():
            raise ValueError("查询不能为空")

        rcfg = self.cfg.get("retrieval", {})
        top_k = int(top_k or rcfg.get("top_k", 5))
        top_n = int(rcfg.get("rerank_top_n", 10))
        rrf_k = int(rcfg.get("rrf_k", DEFAULT_RRF_K))
        dedupe = bool(rcfg.get("dedupe_by_text", True))
        threshold = float(
            self.cfg.get("llm", {}).get("similarity_threshold", 0.5)
        )

        vector_hits = self._vector_search(query, top_n)
        max_sim = vector_hits[0][1] if vector_hits else 0.0
        stats = {
            "vector_candidates": len(vector_hits),
            "bm25_candidates": 0,
            "merged": 0,
            "after_filter": 0,
            "after_dedupe": 0,
        }

        # 反幻觉第一道防线：证据不足时直接拒答，不调用云端模型。
        # 步骤 17 起可用复合判据；未启用时保持步骤 8 的纯标量阈值行为。
        refusal_cfg = rcfg.get("refusal") or {}
        if refusal_cfg.get("enabled", False):
            from src.retrieval.refusal import evaluate_refusal

            low = float(refusal_cfg.get("low_similarity", 0.0))
            if max_sim < low:
                # 显著不相关：连 BM25 都不跑，保持原有的省算力短路
                stats["refusal_signals"] = {
                    "zone": "low", "judge": "composite", "refuse": True,
                    "max_similarity": round(float(max_sim), 4),
                    "scalar_threshold": float(threshold),
                    "low_similarity": low,
                }
                return self._refused(
                    query,
                    "相似度低于阈值且证据显著不足，资料库中未找到相关规定",
                    max_sim, threshold, stats,
                )
            bm25_hits = self._bm25_search(query, top_n)
            stats["bm25_candidates"] = len(bm25_hits)
            decision = evaluate_refusal(
                max_sim, threshold, bm25_hits, refusal_cfg
            )
            # zone / refuse 只在返回体顶层，原本没进 stats；补进来后
            # 审计与排障才能看出「这一次到底落在哪个判据区」
            stats["refusal_signals"] = {
                **decision["signals"],
                "zone": decision["zone"],
                "refuse": bool(decision["refuse"]),
            }
            if decision["refuse"]:
                return self._refused(
                    query, decision["reason"], max_sim, threshold, stats
                )
        else:
            if max_sim < threshold:
                return self._refused(
                    query, "相似度低于阈值，资料库中未找到相关规定",
                    max_sim, threshold, stats,
                )
            bm25_hits = self._bm25_search(query, top_n)
            stats["bm25_candidates"] = len(bm25_hits)
        merged = self._rrf_merge(vector_hits, bm25_hits, rrf_k)
        stats["merged"] = len(merged)

        filtered = self._filter(merged, role, include_history, include_external)
        stats["after_filter"] = len(filtered)
        if not filtered:
            return self._refused(
                query, "过滤后没有可见结果（版本/来源/权限）",
                max_sim, threshold, stats,
            )

        ranked = self._dedupe(filtered, dedupe)
        stats["after_dedupe"] = len(ranked)

        results = []
        for row in ranked[:top_k]:
            chunk = self.by_id[row["chunk_id"]]
            results.append(
                {
                    **row,
                    "doc_id": chunk["doc_id"],
                    "family_id": chunk["family_id"],
                    "title": chunk["title"],
                    "version_label": chunk["version_label"],
                    "status": chunk["status"],
                    "source": chunk["source"],
                    "visible_roles": chunk["visible_roles"],
                    "source_refs": chunk["source_refs"],
                    "text": chunk["text"],
                }
            )
        return {
            "query": query,
            "refused": False,
            "reason": None,
            "max_similarity": round(float(max_sim), 4),
            "threshold": float(threshold),
            "refusal_signals": stats.get("refusal_signals"),
            "filters": {
                "role": role,
                "include_history": include_history,
                "include_external": include_external,
            },
            "results": results,
            "stats": stats,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="步骤 8：混合检索（RRF）")
    parser.add_argument("query", help="查询问题")
    parser.add_argument("--role", help="角色，如 护理部主任 / 护士长 / 临床护士")
    parser.add_argument("--include-history", action="store_true", help="包含废止版")
    parser.add_argument("--include-external", action="store_true", help="包含外院参考")
    parser.add_argument("--top-k", type=int, help="返回条数，默认取 config")
    args = parser.parse_args()

    result = HybridSearcher().search(
        args.query,
        top_k=args.top_k,
        role=args.role,
        include_history=args.include_history,
        include_external=args.include_external,
    )
    if result["refused"]:
        zone = (result["stats"].get("refusal_signals") or {}).get(
            "zone", "scalar"
        )
        # 复合判据下不能硬写「<」：中间带拒答时 max_sim 可能高于标量阈值
        print(
            f"[拒答] {result['reason']} "
            f"（最高相似度 {result['max_similarity']}，"
            f"标量阈值 {result['threshold']}，判据区 {zone}）"
        )
        return
    for index, item in enumerate(result["results"], start=1):
        print(
            f"{index}. {item['chunk_id']} | {item['status']} | "
            f"RRF={item['rrf_score']:.4f} | 向量={item['vector_score']} | "
            f"BM25={item['bm25_score']}"
        )
        print(f"   出处：{', '.join(item['source_refs'][:3])}")
        print(f"   片段：{item['text'][:110].replace(chr(10), ' / ')}")
    print(f"统计：{result['stats']}")


if __name__ == "__main__":
    main()
