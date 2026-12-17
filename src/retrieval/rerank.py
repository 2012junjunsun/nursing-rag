"""步骤 9：Rerank 重排序（本地 cross-encoder）。

边界约束（不可放宽）：

1. **拒答结果不进入 Rerank**。没证据时"硬重排"没有意义，且会浪费算力。
2. **过滤不可逆**。Rerank 只接收步骤 8 已过滤的 `results`，无法访问被剔除的
   废止版 / 外院参考 / 无权限 chunk，因此不可能把它们重新排回来。
3. **只改顺序与分数，不新增内容**。`chunk_id`、`source_refs`、`text` 原样保留，
   并保留 `rrf_score` 形成双分数，供步骤 16 评测对比重排收益。

模型：`BAAI/bge-reranker-v2-m3-int8`（fastembed / ONNX Runtime，约 0.57GB）。
`TextCrossEncoder` 不在 fastembed 顶层，必须从 `fastembed.rerank.cross_encoder` 导入。
其 `rerank()` 返回与文档等长的 logit 分数（可正可负、不是 0~1），分数越大越相关。

运行：.venv/Scripts/python.exe -m src.retrieval.rerank "高危患者评分阈值"
"""

import argparse
import os
from pathlib import Path

from src.config_loader import PROJECT_ROOT, load_config
from src.retrieval.hybrid_search import HybridSearcher

RERANK_VERSION = "0.1.0"
DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3-int8"


class LocalCrossEncoder:
    """包装 fastembed 的 TextCrossEncoder，提供可替换的 score 接口。"""

    def __init__(self, model_name: str | None = None, cache_dir: str | None = None):
        cfg = load_config()
        rcfg = cfg.get("rerank", {})
        endpoint = cfg.get("embedding", {}).get("hf_endpoint")
        if endpoint:
            os.environ.setdefault("HF_ENDPOINT", endpoint)

        # 延迟导入：验收测试注入假 scorer 时完全不需要下载 0.57GB 模型
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name or rcfg.get("model", DEFAULT_MODEL)
        target = PROJECT_ROOT / (
            cache_dir or rcfg.get("cache_dir", "data/models")
        )
        target.mkdir(parents=True, exist_ok=True)
        self.model = TextCrossEncoder(
            model_name=self.model_name, cache_dir=str(target)
        )

    def score(self, query: str, documents: list[str]) -> list[float]:
        return [
            float(value)
            for value in self.model.rerank(query, documents)
        ]


def rerank_results(search_result: dict, scorer=None, top_k=None, config=None) -> dict:
    """对步骤 8 的检索结果重排；只改顺序与分数，不新增内容。

    `scorer` 可注入，只需实现 `score(query, documents) -> list[float]`，
    因此验收测试不依赖真实模型下载，也不产生任何 API 费用。
    """
    # 边界 1：拒答直接原样返回，连 scorer 都不构造
    if search_result.get("refused"):
        return {
            **search_result,
            "reranked": False,
            "rerank_version": RERANK_VERSION,
            "rerank_reason": "拒答结果不进入 Rerank",
        }

    results = search_result.get("results") or []
    if not results:
        raise ValueError("检索结果为空且未拒答，禁止静默通过")

    cfg = config or load_config()
    rcfg = cfg.get("retrieval", {})
    top_k = int(top_k or rcfg.get("top_k", 5))
    candidate_limit = int(rcfg.get("rerank_top_n", 10))
    candidates = results[:candidate_limit]

    active_scorer = scorer if scorer is not None else LocalCrossEncoder()
    documents = [item["text"] for item in candidates]
    scores = active_scorer.score(search_result["query"], documents)
    if len(scores) != len(candidates):
        raise ValueError(
            f"Rerank 分数数量 {len(scores)} 与候选数 {len(candidates)} 不一致"
        )

    ranked = [
        {**item, "rerank_score": round(float(score), 6)}
        for item, score in zip(candidates, scores)
    ]
    ranked.sort(key=lambda item: (-item["rerank_score"], item["chunk_id"]))
    for rank, item in enumerate(ranked, start=1):
        item["rerank_rank"] = rank

    # 步骤 18：Rerank 后二次拒答。
    # 向量 + BM25 在真实语料上对库外问题区分度不足（负例靠通用词触发关键词救援），
    # cross-encoder 与查询做联合编码，实测区分度显著更高。最高分低于标定阈值即拒答。
    # 关闭配置时完全不改变既有行为，保证向后兼容。
    refusal_cfg = (rcfg.get("rerank_refusal") or cfg.get("rerank", {}).get("refusal") or {})
    if refusal_cfg.get("enabled", False):
        min_score = float(refusal_cfg.get("min_score", -1.7))
        best_score = ranked[0]["rerank_score"]
        if best_score < min_score:
            stats = dict(search_result.get("stats") or {})
            stats["rerank_refusal"] = {
                "enabled": True,
                "min_score": min_score,
                "best_score": best_score,
                "judge": "rerank_secondary",
            }
            return {
                "query": search_result["query"],
                "refused": True,
                "reason": (
                    f"重排后最高相关度 {best_score:.4f} 低于阈值 {min_score}，"
                    "资料库中未找到相关规定"
                ),
                "reranked": True,
                "rerank_version": RERANK_VERSION,
                "rerank_model": getattr(active_scorer, "model_name", "injected-scorer"),
                "max_similarity": search_result.get("max_similarity"),
                "threshold": search_result.get("threshold"),
                "filters": search_result.get("filters"),
                "results": [],
                "stats": stats,
            }

    kept = ranked[:top_k]

    # 边界 2：结果必须是输入候选的子集，不允许凭空补回任何 chunk
    before = {item["chunk_id"] for item in candidates}
    after = {item["chunk_id"] for item in kept}
    if not after.issubset(before):
        raise ValueError("Rerank 产生了索引中不存在的 chunk，已拦截")

    stats = dict(search_result.get("stats") or {})
    stats["rerank_candidates"] = len(candidates)
    stats["rerank_returned"] = len(kept)
    return {
        "query": search_result["query"],
        "refused": False,
        "reranked": True,
        "rerank_version": RERANK_VERSION,
        "rerank_model": getattr(active_scorer, "model_name", "injected-scorer"),
        "max_similarity": search_result.get("max_similarity"),
        "threshold": search_result.get("threshold"),
        "filters": search_result.get("filters"),
        "results": kept,
        "stats": stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="步骤 9：Rerank 重排序")
    parser.add_argument("query", help="查询问题")
    parser.add_argument("--role", help="角色")
    parser.add_argument("--include-history", action="store_true")
    parser.add_argument("--include-external", action="store_true")
    parser.add_argument("--top-k", type=int, help="返回条数，默认取 config")
    args = parser.parse_args()

    search_result = HybridSearcher().search(
        args.query,
        top_k=args.top_k,
        role=args.role,
        include_history=args.include_history,
        include_external=args.include_external,
    )
    result = rerank_results(search_result, top_k=args.top_k)
    if result["refused"]:
        print(f"[拒答] {result['reason']}（不进入 Rerank）")
        return
    for item in result["results"]:
        print(
            f"{item['rerank_rank']}. {item['chunk_id']} | "
            f"rerank={item['rerank_score']:.4f} | RRF={item['rrf_score']:.4f} | "
            f"{item['status']}"
        )
        print(f"   出处：{', '.join(item['source_refs'][:3])}")
        print(f"   片段：{item['text'][:100].replace(chr(10), ' / ')}")
    print(f"模型：{result['rerank_model']} | 统计：{result['stats']}")


if __name__ == "__main__":
    main()
