"""步骤 11：生成与推理链（可注入客户端 + 逐条引用校验 + 忠实度量化）。

反幻觉闭环的关键设计：模型只提供**结构化 claims**，程序**重新排版正文**，
不直接采用模型写的 `answer_markdown`。否则模型可以在正文里夹带未经核验的
内容，逐条校验 claims 就形同虚设。

调用前置条件（任一不满足即拒绝发起云端请求）：

1. `should_call_llm` 为 True，且不是检索阶段拒答
2. `outbound_check` 存在，且 `checked_items == len(context_items)`（步骤 10 出口校验）
3. `prompt` 非空
4. `architecture.patient_data_cloud_allowed` 为 False（双通路安全标记未被破坏）

运行（本轮默认零费用）：

    .venv/Scripts/python.exe -m src.generation.answer_generator --demo
    .venv/Scripts/python.exe -m src.generation.answer_generator "问题"   # 需真实 Key
"""

import argparse
import hashlib
import json
import re
import time
from datetime import datetime
from pathlib import Path

from src.config_loader import PROJECT_ROOT, load_config
from src.generation.llm_client import (
    DeepSeekClient,
    MissingAPIKeyError,
    StubLLM,
    is_stub_client,
)
from src.generation.prompt_builder import DISCLAIMER_TEXT

ANSWER_VERSION = "0.1.0"


def _answer_cfg(config: dict | None = None) -> dict:
    cfg = config if config is not None else load_config()
    return cfg.get("answer", {}) or {}


def classify_generation_failure(error_text: str) -> tuple[str, str]:
    """把最后一次失败原因归为稳定类别 + 用户可见提示。

    设计要点：
    1. 不把原始异常全文回传给前端——异常里可能带端点、内部路径等细节。
       这里只输出预置的人类可读提示，既"指出问题"又不泄露内部信息。
    2. 类别用稳定英文标识（timeout / rate_limited / forbidden / ...），
       便于前端按类别分支、也便于审计统计；提示用中文，直接给用户看。
    3. 判定顺序不可颠倒：429/403 都是 HTTP，必须先于通用 "HTTP" 分支。
    """
    text = str(error_text or "")
    if "超时" in text:
        return "timeout", "单次模型调用超时"
    if "429" in text or "concurrency" in text.lower():
        return "rate_limited", "云端平台并发或配额受限"
    if "403" in text:
        return "forbidden", "当前密钥无权调用该模型"
    if "HTTP" in text:
        return "http_error", "云端接口返回错误"
    if "连接失败" in text:
        return "connection", "云端连接失败"
    return "format", "模型输出不符合约定的 JSON 结构"


def check_call_gate(prompt_bundle: dict, config: dict | None = None) -> bool:
    """调用云端的准入闸；任何异常都直接抛错，不降级为告警。"""
    cfg = config if config is not None else load_config()
    if prompt_bundle.get("refused"):
        raise ValueError("检索阶段已拒答，不得调用云端模型")
    if not prompt_bundle.get("should_call_llm"):
        raise ValueError("Prompt 未通过生成准入，拒绝调用云端模型")
    items = prompt_bundle.get("context_items") or []
    outbound = prompt_bundle.get("outbound_check") or {}
    if not items or not outbound:
        raise ValueError("上云前数据出口校验缺失，拒绝调用云端模型")
    if outbound.get("checked_items", 0) != len(items):
        raise ValueError("出口校验条数与上下文条数不符，拒绝调用云端模型")
    if not prompt_bundle.get("prompt"):
        raise ValueError("Prompt 为空，拒绝调用云端模型")
    if bool(cfg.get("architecture", {}).get("patient_data_cloud_allowed", False)):
        raise ValueError(
            "双通路安全标记异常：个体患者数据上云开关被打开，拒绝调用云端模型"
        )
    return True


def extract_json(raw: str) -> dict:
    """从模型返回中取出 JSON 对象。

    模型常见三种"不听话"：带 ```json 代码块、前后有解释文字、直接吐非法 JSON。
    这里统一提取最外层花括号再解析；失败由调用方重试或拒答。
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("模型返回为空")
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("模型返回中未找到 JSON 对象")
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"模型返回不是合法 JSON：{exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("模型返回的 JSON 顶层必须是对象")
    return payload


def _claim_problem(claim, by_id: dict[str, dict]) -> str | None:
    """返回 None 表示通过；否则返回剔除原因。"""
    if not isinstance(claim, dict):
        return "论断不是 JSON 对象"
    for field in ("claim", "source_id", "quote", "is_inference"):
        if field not in claim:
            return f"缺少字段 {field}"
    if not isinstance(claim["claim"], str) or not claim["claim"].strip():
        return "claim 为空"
    sid = claim["source_id"]
    if not isinstance(sid, str) or sid not in by_id:
        return "source_id 不在本次证据集中（疑似编造出处）"
    quote = claim["quote"]
    if not isinstance(quote, str) or not quote.strip():
        return "quote 为空"
    if quote not in by_id[sid]["text"]:
        return "quote 不是该 chunk 原文的连续子串（疑似编造引用）"
    if not isinstance(claim["is_inference"], bool):
        return "is_inference 不是布尔值"
    return None


def validate_claims(payload: dict, context_items: list[dict]) -> tuple[list, list, float | None]:
    """逐条核验引用；不通过的论断剔除并记录，不做静默丢弃。"""
    raw_claims = payload.get("claims")
    if not isinstance(raw_claims, list):
        raise ValueError("模型输出缺少 claims 数组")
    by_id = {item["chunk_id"]: item for item in context_items}
    kept, rejected = [], []
    for index, claim in enumerate(raw_claims, start=1):
        record = {
            "index": index,
            "claim": claim.get("claim") if isinstance(claim, dict) else None,
            "source_id": claim.get("source_id") if isinstance(claim, dict) else None,
        }
        problem = _claim_problem(claim, by_id)
        if problem:
            rejected.append({**record, "reason": problem})
            continue
        kept.append(
            {
                "claim": claim["claim"],
                "source_id": claim["source_id"],
                "quote": claim["quote"],
                "is_inference": claim["is_inference"],
                "conflict_with": claim.get("conflict_with", []),
            }
        )
    total = len(raw_claims)
    faithfulness = round(len(kept) / total, 4) if total else None
    return kept, rejected, faithfulness


def build_answer_markdown(
    kept: list[dict],
    conflicts: list,
    disclaimer: str,
    rejected: list[dict],
    query: str,
) -> str:
    """只用通过校验的 claims 重新排版正文，事实与归纳严格分节。"""
    facts = [item for item in kept if not item["is_inference"]]
    inferences = [item for item in kept if item["is_inference"]]
    lines = ["## 查询", "", query, "", "## 事实（原文依据）", ""]
    if facts:
        for item in facts:
            lines.append(f"- {item['claim']}")
            lines.append(f"  - 出处：`{item['source_id']}`；原文：{item['quote']}")
    else:
        lines.append("- 无可核验的原文事实。")
    lines += ["", "## 归纳提示（基于资料归纳，非原文直接表述）", ""]
    if inferences:
        for item in inferences:
            lines.append(f"- {item['claim']}")
            lines.append(f"  - 依据：`{item['source_id']}`；原文：{item['quote']}")
    else:
        lines.append("- 无。")
    if conflicts:
        lines += ["", "## 并列冲突（不做裁决）", ""]
        lines.extend(f"- {text}" for text in conflicts)
    if rejected:
        lines += ["", "## 未通过引用核验（已剔除）", ""]
        lines.extend(f"- {item['reason']}" for item in rejected)
    lines += ["", "---", "", disclaimer]
    return "\n".join(lines)


def _refusal_markdown(reason: str, rejected: list[dict]) -> str:
    lines = [f"资料库中未找到相关规定（{reason}）。", "", "## 未通过引用核验（已剔除）", ""]
    if rejected:
        lines.extend(f"- {item['reason']}" for item in rejected)
    else:
        lines.append("- 无可核验内容。")
    lines += ["", "---", "", DISCLAIMER_TEXT]
    return "\n".join(lines)


def write_audit(
    record: dict, *, config: dict | None = None, path: Path | None = None
) -> Path:
    """追加一条调用审计。只写元数据，绝不写 query 原文、prompt 全文、chunk 正文或密钥。"""
    rel = _answer_cfg(config).get("audit_log", "output/llm_audit.jsonl")
    if path is not None:
        target = Path(path)
    else:
        candidate = Path(rel)
        target = candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return target


def generate_answer(
    prompt_bundle: dict,
    *,
    llm_client=None,
    config: dict | None = None,
    audit_path: Path | None = None,
    write_log: bool = True,
) -> dict:
    """主入口：已校验的 Prompt → 云端生成 → 逐条引用核验 → 可交付答案。

    `llm_client` 可注入任意 `generate(prompt) -> str` 对象；
    不注入时构造 `DeepSeekClient`（Key 缺失会明确报错，不静默发请求）。
    """
    cfg = config if config is not None else load_config()
    query = prompt_bundle.get("query", "") or ""
    base_audit = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "answer_version": ANSWER_VERSION,
        "prompt_version": prompt_bundle.get("prompt_version"),
        "query_sha256_12": hashlib.sha256(query.encode("utf-8")).hexdigest()[:12],
        "query_chars": len(query),
        "context_items": len(prompt_bundle.get("context_items") or []),
    }

    if prompt_bundle.get("refused"):
        audit = {
            **base_audit,
            "llm_called": False,
            "attempts": 0,
            "model": None,
            "stub": False,
            "claims_total": 0,
            "claims_kept": 0,
            "claims_rejected": 0,
            "faithfulness": None,
            "elapsed_ms": 0.0,
            "reason": "检索阶段拒答",
        }
        if write_log:
            write_audit(audit, config=cfg, path=audit_path)
        return {
            "refused": True,
            "reason": prompt_bundle.get("reason", "检索证据不足"),
            "answer_markdown": prompt_bundle.get("refusal_text", ""),
            "claims": [],
            "rejected_claims": [],
            "conflicts": [],
            "disclaimer": DISCLAIMER_TEXT,
            "faithfulness": None,
            "audit": audit,
        }

    check_call_gate(prompt_bundle, cfg)
    acfg = _answer_cfg(cfg)
    max_retries = max(0, int(acfg.get("max_retries", 1)))
    client = llm_client if llm_client is not None else DeepSeekClient(cfg)
    # 步骤 17：按类属性标记识别所有桩客户端（StubLLM / EvidenceStub /
    # EvidenceAwareStub），否则桩调用会在审计里被误记成真实云端调用。
    stub = is_stub_client(llm_client)
    model_name = getattr(client, "model", "injected-client")

    payload = None
    kept, rejected, faithfulness = [], [], None
    last_error = "未知错误"
    attempts = 0
    # 记录每次失败的归类（非原文、非异常全文），便于诊断"为何用了 2 次"。
    # 只存稳定类别标识，不存异常文本，符合审计"只写元数据"的约束。
    attempt_failures: list[str] = []
    started = time.perf_counter()
    for _ in range(max_retries + 1):
        attempts += 1
        try:
            raw = client.generate(prompt_bundle["prompt"])
            payload = extract_json(raw)
            kept, rejected, faithfulness = validate_claims(
                payload, prompt_bundle["context_items"]
            )
            break
        except (ValueError, RuntimeError) as exc:
            last_error = str(exc)
            payload = None
            attempt_failures.append(classify_generation_failure(last_error)[0])
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)

    claims_total = len(payload.get("claims") or []) if payload else 0
    audit = {
        **base_audit,
        "llm_called": True,
        "attempts": attempts,
        "attempt_failures": attempt_failures,
        "model": model_name,
        "stub": stub,
        "claims_total": claims_total,
        "claims_kept": len(kept),
        "claims_rejected": len(rejected),
        "faithfulness": faithfulness if payload else None,
        "elapsed_ms": elapsed_ms,
    }

    if payload is None:
        # 3 次调用全部失败：不再静默拒答，而是标记"需用户决策"，
        # 由前端展示具体失败原因并询问「再试一次 / 换个问法」。
        # 保留 refused=True 与 reason 含"无法解析"，兼容既有调用方与测试契约；
        # 新增字段只增不减，旧前端忽略即可，不破坏向后兼容。
        failure_kind, failure_hint = classify_generation_failure(last_error)
        reason = (
            f"模型输出无法解析为约定 JSON（已尝试 {attempts} 次，全部失败）："
            f"{failure_hint}"
        )
        audit["reason"] = reason
        audit["retry_exhausted"] = True
        audit["failure_kind"] = failure_kind
        if write_log:
            write_audit(audit, config=cfg, path=audit_path)
        return {
            "refused": True,
            "reason": reason,
            # 明确指出问题，而不是笼统说"资料库中未找到相关规定"——
            # 这是调用失败，与"检索无证据"是完全不同的两类拒答。
            "answer_markdown": (
                f"本次已连续调用云端模型 {attempts} 次均未获得可核验结果。\n\n"
                f"失败原因：{failure_hint}。\n\n"
                f"请稍后重试，或调整问题措辞后重新查询。\n\n"
                f"{DISCLAIMER_TEXT}"
            ),
            "claims": [],
            "rejected_claims": [],
            "conflicts": [],
            "disclaimer": DISCLAIMER_TEXT,
            "faithfulness": None,
            "audit": audit,
            # 新增：结构化决策字段，供前端区分"重试耗尽"与"检索拒答"。
            "retry_exhausted": True,
            "decision": {
                "required": True,
                "kind": failure_kind,
                "hint": failure_hint,
                "attempts": attempts,
                "question": "是否再试一次，还是换个问法？",
                "options": ["retry", "rephrase"],
            },
        }

    if not kept:
        reason = "所有论断均未通过引用一致性校验"
        audit["reason"] = reason
        if write_log:
            write_audit(audit, config=cfg, path=audit_path)
        return {
            "refused": True,
            "reason": reason,
            "answer_markdown": _refusal_markdown(reason, rejected),
            "claims": [],
            "rejected_claims": rejected,
            "conflicts": payload.get("conflicts") or [],
            "disclaimer": DISCLAIMER_TEXT,
            "faithfulness": faithfulness,
            "audit": audit,
        }

    # disclaimer 强制用程序常量，不采用模型返回值，防止模型改写免责声明
    if write_log:
        write_audit(audit, config=cfg, path=audit_path)
    return {
        "refused": False,
        "reason": None,
        "answer_markdown": build_answer_markdown(
            kept,
            payload.get("conflicts") or [],
            DISCLAIMER_TEXT,
            rejected,
            query,
        ),
        "claims": kept,
        "rejected_claims": rejected,
        "conflicts": payload.get("conflicts") or [],
        "disclaimer": DISCLAIMER_TEXT,
        "faithfulness": faithfulness,
        "audit": audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="步骤 11：生成与推理链（--demo 零 API 调用）"
    )
    parser.add_argument("query", nargs="?", help="查询问题")
    parser.add_argument("--role", help="角色")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--include-history", action="store_true")
    parser.add_argument("--include-external", action="store_true")
    parser.add_argument("--demo", action="store_true", help="桩客户端，不联网、零费用")
    args = parser.parse_args()

    from src.generation.prompt_builder import _demo_result, build_prompt

    if args.demo:
        bundle = build_prompt(
            _demo_result(), known_chunk_ids={"D-0088-C007"}, enrich=False
        )
        client = StubLLM()
    else:
        if not args.query:
            parser.error("请提供查询问题，或使用 --demo")
        from src.retrieval.hybrid_search import HybridSearcher
        from src.retrieval.rerank import rerank_results

        raw = HybridSearcher().search(
            args.query,
            top_k=args.top_k,
            role=args.role,
            include_history=args.include_history,
            include_external=args.include_external,
        )
        bundle = build_prompt(rerank_results(raw, top_k=args.top_k))
        client = None

    try:
        result = generate_answer(bundle, llm_client=client)
    except MissingAPIKeyError as exc:
        print(f"[未执行真实调用] {exc}")
        return

    print("=" * 70)
    print(
        f"忠实度：{result['faithfulness']} | 保留论断 {len(result['claims'])} 条 | "
        f"剔除 {len(result['rejected_claims'])} 条 | 云端调用次数 {result['audit']['attempts']}"
    )
    print("=" * 70)
    print(result["answer_markdown"])
    print("=" * 70)
    print(f"审计记录：{result['audit']}")


if __name__ == "__main__":
    main()
