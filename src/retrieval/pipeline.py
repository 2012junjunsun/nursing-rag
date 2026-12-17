"""步骤 17：检索编排（召回 → 重排 → 截断）。

解决的问题：原链路先按 `top_k=5` 截断检索结果，再交给 Rerank，
导致重排模型只能在这 5 条里换顺序，无法把第 6–10 名的相关片段提上来。
本模块统一为「先召回 `recall_k`（10）条 → Rerank → 截到 `top_k`（5）条」。

API 与批量评测共用 `resolve_k()` 计算两段条数，避免两边口径不一致。
`default_scorer()` 做进程级缓存：0.57GB 的本地重排模型只加载一次。
"""

from src.retrieval.rerank import LocalCrossEncoder, rerank_results

_SCORER = None


def default_scorer():
    """进程内复用同一个 cross-encoder，避免每次查询重新加载 0.57GB 模型。"""
    global _SCORER
    if _SCORER is None:
        _SCORER = LocalCrossEncoder()
    return _SCORER


def resolve_k(config: dict, top_k: int | None = None, use_rerank: bool = True):
    """返回 `(final_k, candidate_k)`。

    `final_k` 是最终交给生成层的证据条数；`candidate_k` 是检索阶段召回条数。
    跳过 Rerank 时两者相同，保证 A/B 对比的候选口径公平。
    """
    rcfg = config.get("retrieval", {}) or {}
    final_k = int(top_k or rcfg.get("top_k", 5))
    recall_k = int(rcfg.get("recall_k", final_k))
    candidate_k = max(final_k, recall_k) if use_rerank else final_k
    return final_k, candidate_k


def run_retrieval(
    query: str,
    *,
    searcher,
    config: dict,
    role: str,
    scorer=None,
    top_k: int | None = None,
    include_history: bool = False,
    include_external: bool = False,
    use_rerank: bool = True,
) -> dict:
    """执行一次完整检索编排；`searcher` / `scorer` 均可注入，测试零模型依赖。"""
    final_k, candidate_k = resolve_k(config, top_k, use_rerank)
    raw = searcher.search(
        query,
        top_k=candidate_k,
        role=role,
        include_history=include_history,
        include_external=include_external,
    )
    refused = bool(raw.get("refused"))
    if refused or not use_rerank:
        ranked = raw
    else:
        active_scorer = scorer if scorer is not None else default_scorer()
        ranked = rerank_results(
            raw, scorer=active_scorer, top_k=final_k, config=config
        )
    return {
        **ranked,
        "pipeline_k": {
            "final_k": final_k,
            "candidate_k": candidate_k,
            "rerank_applied": bool(use_rerank and not refused),
        },
    }
