"""评测框架骨架（步骤 3）。

本模块只做：题目加载 → 契约校验 → 指标统计 → 桩数据自测。
步骤 16 的批量运行器见 `tests/run_eval.py`；正式质量基线仍需真实制度文档
与真实云端生成结果，本框架本身不产出质量结论。

结果文件契约（步骤 16 起由真实系统调用）：
{
  "run_id": "baseline-2026xxxx",
  "results": [
    {
      "question_id": 1,
      "behavior": "answer_with_source",
      "returned_sources": ["压疮分期"],
      "answer_text": "...",
      "faithfulness": 0.9
    }
  ]
}

指标说明：
- retrieval_hit_rate        检索命中率（expected_source 是否出现在 returned_sources）
- refusal_accuracy          无答案识别率（该拒答时是否拒答）— 反幻觉核心指标
- over_refusal_rate         过度拒答率（不该拒答却拒答）— 反向监控
- missing_detection_rate    数据缺失识别率
- conflict_presentation_rate 冲突并列呈现率
- answer_keyword_coverage   答案关键词覆盖率
- faithfulness              忠实度（需真实云端生成；零调用评测下不具参考意义）
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.config_loader import PROJECT_ROOT

QUESTIONS_PATH = PROJECT_ROOT / "tests" / "questions.json"

VALID_BEHAVIORS = {
    "answer_with_source", "refuse", "report_missing",
    "present_conflict", "identify_duplicate",
}
VALID_TRACKS = {"patient_data", "document_rag"}
REQUIRED_FIELDS = {
    "id", "track", "category", "question", "expected_behavior",
    "should_refuse", "expected_conflict", "needs_review",
}


def load_questions(path: Path | None = None) -> dict:
    """加载题目集，返回整个 JSON 对象。"""
    if path is None:
        path = QUESTIONS_PATH
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_questions(data: dict) -> list[str]:
    """校验题目契约，返回问题列表；空列表表示通过。"""
    errors = []
    questions = data.get("questions", [])
    seen_ids = set()
    for q in questions:
        qid = q.get("id", "?")
        for field in REQUIRED_FIELDS:
            if field not in q:
                errors.append(f"题 {qid} 缺字段 {field}")
        if qid in seen_ids:
            errors.append(f"题号重复: {qid}")
        seen_ids.add(qid)
        if q.get("track") not in VALID_TRACKS:
            errors.append(f"题 {qid} track 非法: {q.get('track')}")
        if q.get("expected_behavior") not in VALID_BEHAVIORS:
            errors.append(f"题 {qid} behavior 非法: {q.get('expected_behavior')}")
        if q.get("should_refuse") and q.get("expected_behavior") != "refuse":
            errors.append(f"题 {qid} should_refuse=True 但 behavior 不是 refuse")
    return errors


def _ratio(hit: int, total: int) -> float | None:
    """安全除法：分母为 0 时返回 None（表示该项本次无样本），不返回 0 以免误读。"""
    return round(hit / total, 4) if total else None


def evaluate(data: dict, results: list[dict]) -> dict:
    """核心统计：按 track 分组计算六项指标。

    分组是刻意的——两类被测对象分数不能互相污染（见步骤 3 方案）。
    """
    questions = {q["id"]: q for q in data["questions"]}
    result_map = {r["question_id"]: r for r in results}

    grouped = defaultdict(lambda: defaultdict(lambda: {"hit": 0, "total": 0}))

    for qid, q in questions.items():
        r = result_map.get(qid)
        if r is None:
            continue
        track = q["track"]
        g = grouped[track]
        behavior = r.get("behavior", "")

        # 1. 检索命中率：只统计声明了 expected_source 的题
        expected_sources = q.get("expected_source") or []
        if expected_sources:
            returned = set(r.get("returned_sources") or [])
            g["retrieval_hit"]["total"] += 1
            if any(s in returned for s in expected_sources):
                g["retrieval_hit"]["hit"] += 1

        # 2 & 3. 无答案识别率 / 过度拒答率
        if q["should_refuse"]:
            g["refusal_accuracy"]["total"] += 1
            if behavior == "refuse":
                g["refusal_accuracy"]["hit"] += 1
        else:
            g["over_refusal"]["total"] += 1
            if behavior != "refuse":
                g["over_refusal"]["hit"] += 1

        # 4. 数据缺失识别率
        if q["expected_behavior"] == "report_missing":
            g["missing_detection"]["total"] += 1
            if behavior == "report_missing":
                g["missing_detection"]["hit"] += 1

        # 5. 冲突并列呈现率
        if q["expected_conflict"]:
            g["conflict_presentation"]["total"] += 1
            if behavior == "present_conflict":
                g["conflict_presentation"]["hit"] += 1

        # 6. 答案关键词覆盖率（跳过无关键词的题，那些需人工判分）
        keywords = q.get("answer_keywords") or []
        if keywords:
            answer = str(r.get("answer_text") or "")
            g["answer_keyword"]["total"] += len(keywords)
            g["answer_keyword"]["hit"] += sum(1 for k in keywords if k in answer)

    report = {"run_id": "eval", "by_track": {}, "notes": []}
    for track, g in grouped.items():
        report["by_track"][track] = {
            "retrieval_hit_rate": _ratio(g["retrieval_hit"]["hit"], g["retrieval_hit"]["total"]),
            "refusal_accuracy": _ratio(g["refusal_accuracy"]["hit"], g["refusal_accuracy"]["total"]),
            "correct_non_refusal_rate": _ratio(g["over_refusal"]["hit"], g["over_refusal"]["total"]),
            "missing_detection_rate": _ratio(g["missing_detection"]["hit"], g["missing_detection"]["total"]),
            "conflict_presentation_rate": _ratio(g["conflict_presentation"]["hit"], g["conflict_presentation"]["total"]),
            "answer_keyword_coverage": _ratio(g["answer_keyword"]["hit"], g["answer_keyword"]["total"]),
            "sample_counts": {k: v["total"] for k, v in g.items()},
        }
    if "document_rag" not in grouped:
        report["notes"].append(
            "document_rag 通路本次无结果（题目已补齐，但未提供该轨运行结果）"
        )
    report["notes"].append(
        "faithfulness 需真实云端生成结果；零调用/桩评测下该指标不具参考意义"
    )
    return report


def build_stub_results(data: dict) -> list[dict]:
    """桩数据：按每题期望行为构造"完美回答"，用于验证统计逻辑本身。

    若统计函数正确，用完美回答应得到所有指标 = 1.0。
    """
    stub = []
    for q in data["questions"]:
        stub.append({
            "question_id": q["id"],
            "behavior": q["expected_behavior"],
            "returned_sources": q.get("expected_source") or [],
            "answer_text": q.get("expected_answer") or "",
            "faithfulness": None,
        })
    return stub


def main() -> None:
    parser = argparse.ArgumentParser(description="护理部 RAG 评测框架（步骤 3 骨架 / 步骤 16 复用）")
    parser.add_argument("--results", type=str, help="真实结果 JSON 路径（步骤 16 起使用）")
    parser.add_argument("--demo", action="store_true", help="用桩数据自测统计逻辑")
    parser.add_argument("--output", type=str, help="报告输出路径")
    args = parser.parse_args()

    data = load_questions()
    errors = validate_questions(data)
    if errors:
        print("契约校验失败:")
        for e in errors:
            print("  -", e)
        raise SystemExit(1)

    n = len(data["questions"])
    print(f"题目加载成功: {n} 题，契约校验通过")
    for track, info in data["tracks"].items():
        print(f"  {track}: {info['question_count']} 题 [{info['status']}]")

    if args.results:
        with open(args.results, "r", encoding="utf-8") as f:
            results = json.load(f)["results"]
        mode = "真实结果"
    elif args.demo:
        results = build_stub_results(data)
        mode = "桩数据自测（非真实基线）"
    else:
        print("\n未指定 --results 或 --demo，仅完成题目加载与契约校验。")
        print("提示：批量评测请运行 python -m tests.run_eval；本命令不产出基线分数。")
        return

    report = evaluate(data, results)
    report["mode"] = mode
    print(f"\n=== 评测报告（{mode}）===")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n报告已写出: {out}")


if __name__ == "__main__":
    main()
