"""步骤 17：复合拒答判据（反幻觉第一道防线的升级）。

背景：步骤 16 的模拟基线显示，固定标量阈值 0.5 对中文短句区分度不足——
库外问题「护理部绩效奖金怎么计算」相似度 0.5102、「化疗药物外渗」0.5476
都越过阈值未被拒答，4 道库外题只拒答 1 道。

本模块把判定从「单一标量」改为三个分区：

1. `high` 区（max_sim >= high_similarity）：向量证据充分，直接放行。
2. `low` 区（max_sim < low_similarity）：显著不相关，直接拒答，连 BM25 都不跑。
3. 中间带：必须同时满足「BM25 命中数 >= 阈值」且「BM25 最高分 >= 阈值」，
   才以「关键词强证据」放行；否则拒答。

参数由 `config.yaml` 的 `retrieval.refusal` 外置，便于换真实文档后重新标定。

兼容性：若 `llm.similarity_threshold` 被显式调得比 `high_similarity` 更高，
说明配置方要求更严格，此时退化为纯阈值判定，不给关键词申诉机会。
"""

DEFAULT_REFUSAL_CONFIG = {
    "enabled": False,
    "high_similarity": 0.59,
    "low_similarity": 0.35,
    "bm25_min_score": 3.0,
    "bm25_min_hits": 4,
}


def evaluate_refusal(
    max_sim: float,
    threshold: float,
    bm25_hits: list,
    config: dict | None = None,
) -> dict:
    """返回 `{"refuse": bool, "zone": str, "reason": str|None, "signals": dict}`。

    `bm25_hits` 为 `[(chunk_id, score, rank), ...]`，按分数降序。
    这是纯函数，不读文件、不联网，便于在没有索引的情况下单测。
    """
    cfg = {**DEFAULT_REFUSAL_CONFIG, **(config or {})}
    high = float(cfg["high_similarity"])
    low = float(cfg["low_similarity"])
    min_score = float(cfg["bm25_min_score"])
    min_hits = int(cfg["bm25_min_hits"])

    bm25_max = float(bm25_hits[0][1]) if bm25_hits else 0.0
    bm25_count = len(bm25_hits)
    strong = bm25_count >= min_hits and bm25_max >= min_score

    signals = {
        "max_similarity": round(float(max_sim), 4),
        "scalar_threshold": float(threshold),
        "high_similarity": high,
        "low_similarity": low,
        "bm25_max": round(bm25_max, 4),
        "bm25_hits": bm25_count,
        "bm25_min_score": min_score,
        "bm25_min_hits": min_hits,
        "keyword_evidence_strong": bool(strong),
        "judge": "composite",
    }

    # 配置方显式提高了标量阈值：尊重配置，退化为纯阈值判定
    if threshold > high:
        signals["judge"] = "scalar_explicit"
        refuse = max_sim < threshold
        return {
            "refuse": refuse,
            "zone": "scalar_explicit",
            "reason": (
                "相似度低于阈值，资料库中未找到相关规定" if refuse else None
            ),
            "signals": signals,
        }

    if max_sim < low:
        return {
            "refuse": True,
            "zone": "low",
            "reason": "相似度低于阈值且证据显著不足，资料库中未找到相关规定",
            "signals": signals,
        }
    if max_sim >= high:
        return {
            "refuse": False,
            "zone": "high",
            "reason": None,
            "signals": signals,
        }
    if strong:
        return {
            "refuse": False,
            "zone": "keyword_rescue",
            "reason": None,
            "signals": signals,
        }
    return {
        "refuse": True,
        "zone": "weak",
        "reason": (
            "相似度处于中间带且关键词命中偏弱，"
            "资料库中未找到相关规定"
        ),
        "signals": signals,
    }
