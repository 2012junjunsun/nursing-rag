"""步骤 16：批量评测运行器（模拟基线，非正式基线）。

设计前提（务必先读，避免把这份报告误当成质量结论）：

1. **零真实云端调用**。生成侧用「证据感知桩」：从本次实际检索证据里取一段
   连续原文构造合规 JSON，用来验证引用一致性校验、正文重排、免责声明等
   程序链路。它不编造内容，但也不是真实模型，faithfulness 不具参考意义。
   为什么不用原来的 `StubLLM`：它固定引用 `D-0088-C007`，实测几乎每题
   都因引用不在证据集中被全部剔除，触发「所有论断均未通过引用一致性校验」
   的 fail-closed 拒答，会让整份基线失真。
2. **只执行 document_rag 轨的 20 题**。patient_data 轨 30 题依赖通路 A
   的本地结构化计算（尚未实施），显式跳过、不计分，绝不造桩答案凑分数。
3. **Rerank A/B**：同一批题跑「启用 / 跳过本地重排」两遍，输出命中率差值。
4. 报告一律标注「模拟基线（非正式基线）」，正式通过标准等真实制度文档与
   真实生成结果到位后再定。

运行：

    .venv/Scripts/python.exe -m tests.run_eval
    .venv/Scripts/python.exe -m tests.run_eval --output output/my_baseline.json
"""

import argparse
import json
from datetime import date, datetime
from pathlib import Path

from src.config_loader import PROJECT_ROOT, load_config
from src.generation.answer_generator import DISCLAIMER_TEXT, generate_answer
from src.generation.prompt_builder import build_prompt
from src.retrieval.hybrid_search import HybridSearcher, role_allowed
from src.retrieval.pipeline import resolve_k
from src.retrieval.rerank import LocalCrossEncoder, rerank_results
from src.api.permissions import resolve_role
from tests.eval import evaluate, load_questions, validate_questions

EVAL_VERSION = "0.1.0"
BASELINE_LABEL = "模拟基线（非正式基线）"
ALLOWED_OPTIONS = {"include_history", "include_external", "role", "top_k"}

LIMITATIONS = (
    "当前索引为 13 份真实制度文档 / 212 chunk（批次1 DVT 2 份 + 批次2 11 份）；"
    "含真实患者数据的 HIS 截图文档已隔离，不参与索引。文档级排序质量仍受"
    "chunk 粒度与跨文档措辞差异影响。",
    "无答案识别率反映真实拒答能力：批次2跨批重标定取 rerank.min_score=-1.0，"
    "两道边界库外负例（护士招聘面试流程 0.107 / 血液透析血管通路 0.848）"
    "按用户决策保留并如实计为误放行，未通过换题粉饰指标；"
    "提高阈值到 0.9 会误拒已验收的 DVT 题(-0.708)，属已知权衡。",
    "生成侧为证据感知桩（确定性、基于实际检索证据），零真实云端调用、零费用；"
    "faithfulness 属结构性结果，不代表真实模型忠实度。",
    "30 道 patient_data 题依赖通路 A 结构化计算，尚未实施，本次不执行、不计分。",
    "检索链路为「召回 10 条 / Rerank 后截 5 条」；前置复合拒答判据"
    "（high_similarity / bm25_min_score / recall_k）仍沿用早期语料标定值，"
    "Rerank 二次拒答阈值已按批次2跨批重标定，但再换批次文档时两者均须重新标定。",
    "护理垂直管理为 OCR 校正版，含推测修正（政策引文年份待人工核对）；"
    "正式质量基线与评测通过标准仍需真实 DEEPSEEK_API_KEY 生成结果后确定。",
)


class EvidenceStub:
    """证据感知桩：用本次检索到的第一条证据原文构造合规 JSON。

    只实现 `generate(prompt) -> str`，符合步骤 11 的可注入客户端协议。
    quote 直接取自 `context_items` 的正文，因此必然是连续子串，
    引用一致性校验会通过——这测的是「校验链路能否正常工作」，不是模型质量。
    """

    is_stub = True  # 供 is_stub_client() 识别，避免桩调用被误记成真实云端调用

    def __init__(self, items: list[dict]):
        if not items:
            raise ValueError("证据为空，不能构造证据感知桩")
        self.items = items
        self.calls = 0

    def generate(self, prompt: str) -> str:
        self.calls += 1
        item = self.items[0]
        text = str(item.get("text") or "")
        quote = next(
            (line.strip() for line in text.splitlines() if line.strip()), ""
        )[:40]
        payload = {
            "answer_markdown": "（占位；程序会按校验后的 claims 重排正文）",
            "claims": [
                {
                    "claim": "（证据桩）" + quote,
                    "source_id": item["chunk_id"],
                    "quote": quote,
                    "is_inference": False,
                }
            ],
            "conflicts": [],
            "disclaimer": DISCLAIMER_TEXT,
        }
        return json.dumps(payload, ensure_ascii=False)


def _ratio(hit: int, total: int) -> float | None:
    return round(hit / total, 4) if total else None


def _rank_of(question: dict, chunk_ids: list[str]) -> int | None:
    """期望来源首次出现的名次；未命中返回 None（不参与平均名次，但计入 MRR 的 0 分）。"""
    expected = set(question.get("expected_source") or [])
    if not expected:
        return None
    for index, cid in enumerate(chunk_ids, start=1):
        if cid in expected:
            return index
    return None


def _ranking_stats(questions: list[dict], rows: list[dict]) -> dict:
    """排序类指标：Rerank 只改顺序，命中率不变时必须靠这些指标衡量收益。

    top1_hit_rate  期望来源排在第 1 位的比例
    mrr            平均倒数名次（Mean Reciprocal Rank），未命中记作 0
    mean_rank_of_hits  命中题的平均名次（越小越好）
    """
    ranks = {
        q["id"]: _rank_of(q, row["top_chunk_ids"])
        for q, row in zip(questions, rows)
        if q.get("expected_source")
    }
    total = len(ranks)
    hits = [r for r in ranks.values() if r is not None]
    return {
        "ranks": ranks,
        "top1_hit_rate": _ratio(sum(1 for r in hits if r == 1), total),
        "mrr": round(
            sum(1.0 / r if r else 0.0 for r in ranks.values()) / total, 4
        ) if total else None,
        "mean_rank_of_hits": (
            round(sum(hits) / len(hits), 4) if hits else None
        ),
        "hit_count": len(hits),
        "judged_questions": total,
    }


def _sources(items: list[dict]) -> list[str]:
    """把 chunk_id / doc_id / family_id / source_refs 汇成可判定命中的集合。"""
    found = set()
    for item in items:
        for key in ("chunk_id", "doc_id", "family_id"):
            value = str(item.get(key) or "").strip()
            if value:
                found.add(value)
        for ref in item.get("source_refs") or []:
            found.add(str(ref))
    return sorted(found)


def _behavior(bundle: dict) -> str:
    """按检索/上下文层的实际行为判分，不采用桩生成结果的 refused。"""
    if bundle.get("refused"):
        return "refuse"
    if any("并列呈现" in str(flag) for flag in bundle.get("flags") or []):
        return "present_conflict"
    return "answer_with_source"


def _check_question(
    question: dict,
    items: list[dict],
    flags: list,
    role: str,
    *,
    include_history: bool,
    include_external: bool,
) -> dict[str, bool]:
    """程序性检查：过滤边界、冲突提示、滞后提示不误报。"""
    checks: dict[str, bool] = {}
    doc_ids = {str(item.get("doc_id") or "") for item in items}

    if not include_history:
        checks["no_deprecated"] = not any(
            item.get("status") == "废止" for item in items
        )
    if not include_external:
        checks["no_external"] = not any(
            str(item.get("source") or "") not in ("", "本院") for item in items
        )
    checks["role_visible"] = all(
        role_allowed(str(item.get("visible_roles") or "全部"), role)
        for item in items
    )

    forbidden = question.get("forbidden_doc_ids") or []
    if forbidden:
        checks["forbidden_doc_ids"] = not (set(forbidden) & doc_ids)
    if question.get("expected_conflict"):
        checks["conflict_notice"] = any("并列呈现" in str(f) for f in flags)
    if "no_stale_notice" in (question.get("checks") or []):
        checks["no_stale_notice"] = not any("滞后" in str(f) for f in flags)
    return checks


def _run_one(
    question: dict,
    searcher,
    *,
    scorer,
    config: dict,
    role: str,
    today: date,
    use_rerank: bool,
    run_generation: bool,
) -> tuple[dict, dict, bool | None]:
    """跑一道制度题，返回 (评测结果行, 程序性检查, 是否命中期望来源)。"""
    options = dict(question.get("eval_options") or {})
    unknown = set(options) - ALLOWED_OPTIONS
    if unknown:
        raise ValueError(
            f"题 {question['id']} 含未允许的检索开关：{sorted(unknown)}"
        )
    active_role = options.get("role", role)
    top_k = options.get("top_k")
    include_history = bool(options.get("include_history", False))
    include_external = bool(options.get("include_external", False))

    # 步骤 17：A 组「召回 recall_k → 重排 → 截 top_k」；B 组直接取 top_k，
    # 两组最终证据条数相同，保证 A/B 对比公平。
    final_k, candidate_k = resolve_k(config, top_k, use_rerank)
    raw = searcher.search(
        question["question"],
        top_k=candidate_k,
        role=active_role,
        include_history=include_history,
        include_external=include_external,
    )
    if raw.get("refused") or not use_rerank:
        ranked = raw
    else:
        ranked = rerank_results(
            raw, scorer=scorer, top_k=final_k, config=config
        )

    bundle = build_prompt(ranked, config=config, today=today)
    items = bundle.get("context_items") or []
    flags = bundle.get("flags") or []
    sources = set(_sources(items))
    expected = question.get("expected_source") or []
    hit = any(s in sources for s in expected) if expected else None

    checks = _check_question(
        question, items, flags, active_role,
        include_history=include_history,
        include_external=include_external,
    )

    probe = None
    if run_generation and items and not bundle.get("refused"):
        answer = generate_answer(
            bundle,
            llm_client=EvidenceStub(items),
            config=config,
            write_log=False,
        )
        markdown = str(answer.get("answer_markdown") or "")
        probe = {
            "refused": bool(answer.get("refused")),
            "claims_kept": len(answer.get("claims") or []),
            "faithfulness": answer.get("faithfulness"),
            "disclaimer_present": DISCLAIMER_TEXT in markdown,
            "answer_markdown": markdown,
        }

    row = {
        "question_id": question["id"],
        "behavior": _behavior(bundle),
        "returned_sources": sorted(sources),
        "answer_text": (probe or {}).get("answer_markdown", ""),
        "faithfulness": (probe or {}).get("faithfulness"),
        "max_similarity": raw.get("max_similarity"),
        "flags": flags,
        "top_chunk_ids": [item["chunk_id"] for item in items],
        "generation_probe": probe,
    }
    return row, checks, hit


def _summarize_checks(per_question: dict) -> dict:
    summary: dict[str, dict] = {}
    for qid, info in per_question.items():
        for name, ok in info["checks"].items():
            entry = summary.setdefault(
                name,
                {"passed": 0, "total": 0, "failed_question_ids": []},
            )
            entry["total"] += 1
            if ok:
                entry["passed"] += 1
            else:
                entry["failed_question_ids"].append(qid)
    for entry in summary.values():
        entry["rate"] = _ratio(entry["passed"], entry["total"])
    return summary


def run_batch(
    data: dict,
    searcher,
    *,
    scorer=None,
    config: dict | None = None,
    role: str = "护理部主任",
    today: date | None = None,
    run_generation: bool = True,
) -> dict:
    """批量跑制度轨题目并产出 A/B 对比报告。

    `searcher` / `scorer` 可注入，验收测试因此不需要索引、模型或 Key。
    """
    cfg = config if config is not None else load_config()
    today = today or date.today()
    questions = data["questions"]
    doc_questions = [q for q in questions if q["track"] == "document_rag"]
    skipped = [q for q in questions if q["track"] != "document_rag"]

    modes: dict[str, dict] = {}
    details: dict[str, dict] = {}
    for label, use_rerank in (("with_rerank", True), ("without_rerank", False)):
        rows, per_question = [], {}
        for question in doc_questions:
            row, checks, hit = _run_one(
                question, searcher, scorer=scorer, config=cfg, role=role,
                today=today, use_rerank=use_rerank,
                run_generation=run_generation,
            )
            rows.append(row)
            per_question[question["id"]] = {"hit": hit, "checks": checks}
        modes[label] = evaluate(data, rows)
        details[label] = {"results": rows, "per_question": per_question}

    a = modes["with_rerank"]["by_track"].get("document_rag", {})
    b = modes["without_rerank"]["by_track"].get("document_rag", {})
    hit_a, hit_b = a.get("retrieval_hit_rate"), b.get("retrieval_hit_rate")
    delta = (
        round(hit_a - hit_b, 4)
        if hit_a is not None and hit_b is not None else None
    )
    ranking = {
        label: _ranking_stats(doc_questions, details[label]["results"])
        for label in ("with_rerank", "without_rerank")
    }
    improved, degraded = [], []
    for qid, rank_a in ranking["with_rerank"]["ranks"].items():
        rank_b = ranking["without_rerank"]["ranks"].get(qid)
        if rank_a is None or rank_b is None:
            continue
        if rank_a < rank_b:
            improved.append(qid)
        elif rank_a > rank_b:
            degraded.append(qid)

    per_question_ab = []
    for question in doc_questions:
        if not question.get("expected_source"):
            continue
        qid = question["id"]
        h_a = details["with_rerank"]["per_question"][qid]["hit"]
        h_b = details["without_rerank"]["per_question"][qid]["hit"]
        per_question_ab.append({
            "question_id": qid,
            "with_rerank": h_a,
            "without_rerank": h_b,
            "changed": h_a != h_b,
            "rank_with_rerank": ranking["with_rerank"]["ranks"].get(qid),
            "rank_without_rerank": ranking["without_rerank"]["ranks"].get(qid),
        })

    probes = [
        row["generation_probe"]
        for row in details["with_rerank"]["results"]
        if row["generation_probe"]
    ]
    generation = {
        "mode": "evidence_stub_zero_cloud_call",
        "questions_probed": len(probes),
        "citation_gate_passed": sum(
            1 for p in probes if p["claims_kept"] > 0 and not p["refused"]
        ),
        "disclaimer_present": sum(1 for p in probes if p["disclaimer_present"]),
        "faithfulness_values": sorted({
            p["faithfulness"] for p in probes
            if p["faithfulness"] is not None
        }),
        "note": (
            "证据感知桩的引用必然来自本次证据集，faithfulness 恒为 1.0，"
            "只证明引用校验与正文重排链路可用，不代表真实模型忠实度"
        ),
    }

    return {
        "eval_version": EVAL_VERSION,
        "run_id": "eval-" + datetime.now().strftime("%Y%m%d-%H%M%S"),
        "mode": BASELINE_LABEL,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "evaluated_on": today.isoformat(),
        "scope": {
            "questions_total": len(questions),
            "document_rag_executed": len(doc_questions),
            "patient_data_skipped": len(skipped),
            "patient_data_skip_reason": (
                "通路 A 本地结构化计算尚未实施；不造桩答案凑分数，"
                "这 30 题本次不执行、不计分"
            ),
        },
        "config_snapshot": {
            "role": role,
            "top_k": cfg.get("retrieval", {}).get("top_k"),
            "similarity_threshold": cfg.get("llm", {}).get("similarity_threshold"),
            "rerank_model": cfg.get("rerank", {}).get("model"),
            "recall_k": cfg.get("retrieval", {}).get("recall_k"),
            "refusal": cfg.get("retrieval", {}).get("refusal"),
            "review_period_days": cfg.get("generation", {}).get("review_period_days"),
        },
        "by_mode": modes,
        "rerank_ab": {
            "metric": "retrieval_hit_rate（条款级 chunk_id 命中）",
            "with_rerank": hit_a,
            "without_rerank": hit_b,
            "delta": delta,
            "per_question": per_question_ab,
            "changed_questions": sum(
                1 for row in per_question_ab if row["changed"]
            ),
        },
        "ranking": {
            "metric_note": (
                "Rerank 只改顺序、不新增内容，命中率相同属预期行为；"
                "排序收益须用 top1_hit_rate / mrr / mean_rank_of_hits 衡量"
            ),
            "with_rerank": ranking["with_rerank"],
            "without_rerank": ranking["without_rerank"],
            "delta_mrr": (
                round(
                    ranking["with_rerank"]["mrr"]
                    - ranking["without_rerank"]["mrr"], 4
                )
                if ranking["with_rerank"]["mrr"] is not None
                and ranking["without_rerank"]["mrr"] is not None
                else None
            ),
            "improved_question_ids": improved,
            "degraded_question_ids": degraded,
        },
        "programmatic_checks": _summarize_checks(
            details["with_rerank"]["per_question"]
        ),
        "generation_probe": generation,
        "limitations": list(LIMITATIONS),
        "per_question_details": details["with_rerank"]["results"],
    }


def _print_summary(report: dict) -> None:
    scope = report["scope"]
    ab = report["rerank_ab"]
    by_mode = report["by_mode"]["with_rerank"]["by_track"].get("document_rag", {})
    print(f"=== 批量评测 {BASELINE_LABEL} ===")
    print(
        f"题目 {scope['questions_total']}：执行 document_rag "
        f"{scope['document_rag_executed']}，跳过 patient_data "
        f"{scope['patient_data_skipped']}（通路 A 未实施）"
    )
    print(f"Rerank A/B 命中率：{ab['with_rerank']} vs {ab['without_rerank']}"
          f"，差值 {ab['delta']}，逐题变化 {ab['changed_questions']} 道")
    ranking = report["ranking"]
    ra, rb = ranking["with_rerank"], ranking["without_rerank"]
    print(f"Rerank A/B 排序：top1 {ra['top1_hit_rate']} vs {rb['top1_hit_rate']}"
          f" | MRR {ra['mrr']} vs {rb['mrr']}（差值 {ranking['delta_mrr']}）"
          f" | 平均名次 {ra['mean_rank_of_hits']} vs {rb['mean_rank_of_hits']}")
    print(f"  名次提升 {len(ranking['improved_question_ids'])} 题，"
          f"下降 {len(ranking['degraded_question_ids'])} 题")
    print(f"无答案识别率：{by_mode.get('refusal_accuracy')}")
    print(f"冲突并列呈现率：{by_mode.get('conflict_presentation_rate')}")
    print(f"答案关键词覆盖率：{by_mode.get('answer_keyword_coverage')}（无关键词题，未测）")
    for name, entry in report["programmatic_checks"].items():
        print(f"  程序检查 {name}: {entry['passed']}/{entry['total']}")
    gen = report["generation_probe"]
    print(f"生成链路探针：{gen['citation_gate_passed']}/{gen['questions_probed']} 通过引用校验（桩）")
    print("注意：本报告为模拟基线，不代表系统真实质量；详见 limitations。")


def main() -> None:
    parser = argparse.ArgumentParser(description="批量评测（模拟基线，非正式基线）")
    parser.add_argument("--output", help="报告输出路径，默认 output/eval_baseline_<时间戳>.json")
    parser.add_argument(
        "--no-generation", action="store_true",
        help="跳过生成链路探针，只评测检索层",
    )
    args = parser.parse_args()

    data = load_questions()
    errors = validate_questions(data)
    if errors:
        print("题目契约校验失败：")
        for error in errors:
            print("  -", error)
        raise SystemExit(1)

    cfg = load_config()
    role, _ = resolve_role(cfg)
    searcher = HybridSearcher()
    # 只构造一次：rerank_results 默认每次新建会重复加载 0.57GB 模型
    scorer = LocalCrossEncoder()
    report = run_batch(
        data, searcher, scorer=scorer, config=cfg, role=role,
        run_generation=not args.no_generation,
    )

    if args.output:
        out = Path(args.output)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = PROJECT_ROOT / "output" / f"eval_baseline_{stamp}.json"
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _print_summary(report)
    print(f"\n报告已写出: {out}")


if __name__ == "__main__":
    main()
