"""步骤 10：Prompt 工程（上下文组装 + 数据出口硬校验 + 模板渲染）。

本模块**不调用任何云端 API**，也不发起任何网络请求。
唯一职责：把步骤 9 的检索 / 重排结果，变成一份可审计的、准备上云的输入。

四条硬约束：

1. **数据出口校验**：`query` 与每条 chunk 都扫描；命中禁送模式直接抛错，
   不是记日志。这是合规包 K4 在代码里的落地点。
2. **chunk_id 白名单**：证据必须来自步骤 6 的 chunk 产物，防止凭空构造证据。
3. **上下文整条丢弃**：超预算丢整条，不截断半句，避免引用被切断。
4. **结构化输出契约**：`OUTPUT_SCHEMA` 在此定义，步骤 11 用它做程序化引用校验。

运行（本步零 API 调用）：

    .venv/Scripts/python.exe -m src.generation.prompt_builder "高危患者评分阈值"
    .venv/Scripts/python.exe -m src.generation.prompt_builder --demo
"""

import argparse
import csv
import json
import re
from datetime import date, datetime
from pathlib import Path

from src.config_loader import PROJECT_ROOT, load_config
from src.retrieval.build_index import load_chunks

PROMPT_VERSION = "0.1.0"
DOC_ID_PATTERN = re.compile(r"^D-\d{4}$")
DISCLAIMER_TEXT = "本内容为制度资料检索结果，非医嘱，需结合临床判断"

OUTPUT_SCHEMA = {
    "type": "object",
    "required": ["answer_markdown", "claims", "disclaimer"],
    "properties": {
        "answer_markdown": {
            "type": "string",
            "description": "面向护理部人员的正文，Markdown 格式；事实与归纳必须分节",
        },
        "claims": {
            "type": "array",
            "description": "逐条论断；步骤 11 会逐条校验 quote 与 source_id",
            "items": {
                "type": "object",
                "required": ["claim", "source_id", "quote", "is_inference"],
                "properties": {
                    "claim": {"type": "string", "description": "一条可核查的论断"},
                    "source_id": {
                        "type": "string",
                        "description": "必须等于某个资料片段的 chunk_id",
                    },
                    "quote": {
                        "type": "string",
                        "description": "必须是该 chunk 的 text 的连续子串，逐字抄录",
                    },
                    "is_inference": {
                        "type": "boolean",
                        "description": "true=基于资料归纳，false=原文直接表述",
                    },
                    "conflict_with": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "并列冲突时填写其他论断的 source_id",
                    },
                },
            },
        },
        "conflicts": {
            "type": "array",
            "items": {"type": "string"},
            "description": "并列呈现的冲突说明；不得裁决谁对谁错",
        },
        "disclaimer": {
            "type": "string",
            "description": "固定声明，以及忽略患者个体信息时的说明",
        },
    },
}

REQUIRED_CHUNK_FIELDS = (
    "chunk_id",
    "doc_id",
    "title",
    "version_label",
    "status",
    "source",
    "issue_date",
    "source_refs",
    "text",
)

DEFAULT_ALLOWED_STATUSES = ("现行", "废止", "外院参考", "试行")

# 禁送模式：命中即拦截，绝不把文本发到云端。
# 身份证 / 手机号两侧加 (?<![\d.]) 与 (?![\d.])，
# 避免把检索分数的小数尾数（如 0.033060109289617486）误判成证件号。
# 这是「最后一道兜底闸」，不替代 data/patient/ 与 data/documents/ 的物理隔离。
DEFAULT_FORBIDDEN_PATTERNS = (
    r"data/patient/",                        # 患者数据目录痕迹
    r"(?<![\d.])\d{17}[\dXx](?![\d.])",       # 身份证号
    r"(?<![\d.])1[3-9]\d{9}(?![\d.])",        # 手机号
    r"住院号[:：]?\s*\d{6,}",                  # 住院号标签 + 数字
)


def _gen_cfg(config: dict | None = None) -> dict:
    """取 generation 配置段；允许测试注入整份 config。"""
    cfg = config if config is not None else load_config()
    return cfg.get("generation", {}) or {}


def _compile_patterns(gcfg: dict) -> list[re.Pattern]:
    raw = gcfg.get("forbidden_patterns") or list(DEFAULT_FORBIDDEN_PATTERNS)
    return [re.compile(pattern) for pattern in raw]


def _known_chunk_ids() -> set[str]:
    """从步骤 6 的 chunk 产物读取合法证据编号白名单。"""
    return {item["chunk_id"] for item in load_chunks()}


def load_ledger_review_dates(path: Path | None = None) -> dict[str, str]:
    """从元数据台账读取每个 doc_id 的最近复核日期。

    `review_date` 只存在于台账，不随 chunk / 检索结果透传；
    生成层需要它来判断「制度可能已滞后」，因此在此按 doc_id 补齐。
    用 utf-8-sig 是为了兼容台账的 UTF-8 BOM（Excel 直接打开所需）。
    """
    target = path or PROJECT_ROOT / "metadata" / "document_ledger.csv"
    if not target.is_file():
        raise FileNotFoundError(f"未找到元数据台账：{target}")
    with open(target, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return {
            row["doc_id"].strip(): (row.get("review_date") or "").strip()
            for row in reader
        }


def enrich_results(
    results: list[dict],
    *,
    chunks_by_id: dict[str, dict] | None = None,
    ledger_by_doc: dict[str, str] | None = None,
) -> list[dict]:
    """上云前把检索结果补全到「可审计」状态。

    步骤 8/9 的 results 只带检索分数与部分元数据：
    `issue_date` 在 chunk 里但没透传，`review_date` 只在台账里。
    与其回头改动步骤 6/7 的输出契约并全量重建索引，不如在生成层
    ——即上云前最后一站——按 chunk_id / doc_id 一次性补齐。
    已有字段不覆盖，避免改动检索层给出的分数与排序。
    """
    if chunks_by_id is None:
        chunks_by_id = {item["chunk_id"]: item for item in load_chunks()}
    if ledger_by_doc is None:
        ledger_by_doc = load_ledger_review_dates()

    passthrough = (
        "doc_id", "family_id", "title", "doc_no", "version_label",
        "status", "source", "doc_type", "visible_roles", "issue_date",
        "source_refs", "text", "block_types",
    )
    enriched = []
    for raw in results:
        cid = raw.get("chunk_id")
        chunk = chunks_by_id.get(cid)
        if chunk is None:
            raise ValueError(
                f"证据 {cid} 不在步骤 6 的 chunk 产物中，无法补全元数据"
            )
        item = dict(raw)
        for field in passthrough:
            if item.get(field) in (None, "") and field in chunk:
                item[field] = chunk[field]
        doc_id = str(item.get("doc_id", ""))
        item["review_date"] = item.get("review_date") or ledger_by_doc.get(
            doc_id, ""
        )
        enriched.append(item)
    return enriched


def check_outbound(
    query: str,
    items: list[dict],
    *,
    config: dict | None = None,
    known_chunk_ids: set[str] | None = None,
) -> dict:
    """上云前最后一道闸门。命中任何异常直接抛 ValueError，绝不静默放行。

    扫描范围同时包含「用户问题」和「每条证据的全部字段」——
    临床护士完全可能在提问时顺手粘一个住院号，只查 chunk 是挡不住的。
    """
    gcfg = _gen_cfg(config)
    patterns = _compile_patterns(gcfg)
    allowed_statuses = set(
        gcfg.get("allowed_statuses") or DEFAULT_ALLOWED_STATUSES
    )

    if not isinstance(query, str) or not query.strip():
        raise ValueError("查询不能为空")
    for pattern in patterns:
        if pattern.search(query):
            raise ValueError(
                f"用户问题中命中禁送模式 {pattern.pattern}，已拦截上云；"
                "请改用不含患者标识符的问法"
            )

    require_known = bool(gcfg.get("require_known_chunks", True))
    known = known_chunk_ids
    if require_known and known is None:
        known = _known_chunk_ids()

    for item in items:
        cid = item.get("chunk_id", "<缺失>")
        missing = [field for field in REQUIRED_CHUNK_FIELDS if field not in item]
        if missing:
            raise ValueError(f"证据 {cid} 缺少字段 {missing}，禁止进入 Prompt")
        if not DOC_ID_PATTERN.match(str(item["doc_id"])):
            raise ValueError(
                f"证据 {cid} 的 doc_id={item['doc_id']} 不是制度文档编号"
            )
        if item["status"] not in allowed_statuses:
            raise ValueError(f"证据 {cid} 的 status={item['status']} 不在允许集合")
        if not str(item["source"]).strip():
            raise ValueError(f"证据 {cid} 缺少来源标注")
        if not str(item["text"]).strip():
            raise ValueError(f"证据 {cid} 正文为空")
        if not isinstance(item["source_refs"], list) or not item["source_refs"]:
            raise ValueError(f"证据 {cid} 缺少 source_refs，无法做 L3 溯源")
        if require_known and cid not in known:
            raise ValueError(
                f"证据 {cid} 不在步骤 6 的 chunk 产物中，疑似凭空构造，已拦截"
            )
        # 只扫描字符串字段。检索分数（rrf_score / rerank_score / vector_score
        # / bm25_score）是浮点数；把它们序列化后扫标识符正则会把小数尾数
        # 误判成身份证号，是真实链路冒烟时踩到的坑。
        scan_parts: list[str] = []
        for key, value in item.items():
            if isinstance(value, str):
                scan_parts.append(f"{key}={value}")
            elif isinstance(value, list):
                scan_parts.extend(
                    f"{key}={entry}" for entry in value if isinstance(entry, str)
                )
        blob = "\n".join(scan_parts)
        for pattern in patterns:
            if pattern.search(blob):
                raise ValueError(
                    f"证据 {cid} 命中禁送模式 {pattern.pattern}，已拦截上云"
                )

    return {
        "checked_items": len(items),
        "checked_patterns": len(patterns),
        "known_chunks_required": require_known,
    }


def _is_stale(review_date: str, period_days: int, today: date) -> tuple[bool, str]:
    """按季度核查规则判断制度是否可能滞后。"""
    text = str(review_date or "").strip()
    if not text or text.upper() in ("TBD", "N/A", "NONE"):
        return True, "该制度未登记最近复核日期，可能已滞后，建议核查最新版本"
    try:
        reviewed = datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        return True, "该制度复核日期格式无法识别，可能已滞后，建议核查最新版本"
    delta = (today - reviewed).days
    if delta < 0:
        return True, "该制度复核日期晚于当前日期，请核对台账，建议核查最新版本"
    if delta > period_days:
        return True, (
            f"该制度距上次复核已 {delta} 天（阈值 {period_days} 天），"
            "可能已滞后，建议核查最新版本"
        )
    return False, ""


def _render_block(item: dict) -> str:
    """把一条证据渲染成带编号、出处与元数据的上下文文本块。"""
    refs = ", ".join(str(ref) for ref in item["source_refs"][:5])
    if len(item["source_refs"]) > 5:
        refs += f" ...（共 {len(item['source_refs'])} 处）"
    lines = [
        f"[{item['index']}] chunk_id={item['chunk_id']}",
        f"文档：{item['title']}（{item['version_label']}）",
        f"状态：{item['status']} | 来源：{item['source']} | "
        f"发布日期：{item['issue_date']} | 复核日期：{item['review_date']}",
        f"出处：{refs}",
        "正文：",
        item["text"],
    ]
    if item["stale_notice"]:
        lines.append(f"[提示] {item['stale_notice']}")
    return "\n".join(lines)


def _render_notes(flags: list[str]) -> str:
    if not flags:
        return "无额外提示。请严格执行上述硬性规则。"
    return "以下提示由程序按台账自动生成，请在回答中体现：\n" + "\n".join(
        f"- {flag}" for flag in flags
    )


def build_context(
    results: list[dict],
    *,
    config: dict | None = None,
    today: date | None = None,
) -> dict:
    """编号、标注出处、附加滞后提示，并做上下文预算控制。

    预算超限时**整条丢弃**，不截断半句：引用被切断会导致步骤 11 的
    「quote 与原文精确匹配」必然失败，进而制造假幻觉告警。
    """
    gcfg = _gen_cfg(config)
    period_days = int(gcfg.get("review_period_days", 90))
    max_chars = int(gcfg.get("max_context_chars", 6000))
    today = today or date.today()

    items: list[dict] = []
    flags: list[str] = []
    kept_texts: list[str] = []
    used, dropped = 0, 0
    families: dict[str, set[str]] = {}

    for raw in results:
        stale, notice = _is_stale(raw.get("review_date"), period_days, today)
        item = {
            "index": len(items) + 1,
            "chunk_id": raw["chunk_id"],
            "doc_id": raw["doc_id"],
            "family_id": raw.get("family_id", ""),
            "title": raw["title"],
            "version_label": raw.get("version_label", ""),
            "status": raw["status"],
            "source": raw["source"],
            "issue_date": raw.get("issue_date", ""),
            "review_date": raw.get("review_date", ""),
            "source_refs": list(raw["source_refs"]),
            "text": raw["text"],
            "stale": stale,
            "stale_notice": notice or None,
        }
        block = _render_block(item)
        if used + len(block) > max_chars:
            dropped += 1
            continue
        used += len(block)
        kept_texts.append(block)
        items.append(item)
        if stale:
            flags.append(f"[{item['index']}] {notice}")
        family = str(item["family_id"] or "").strip()
        if family:
            families.setdefault(family, set()).add(str(item["doc_id"]))

    multi = {key: value for key, value in families.items() if len(value) > 1}
    if multi:
        flags.append(
            "同一制度族存在多份文档证据："
            + "、".join(sorted(multi))
            + "；请并列呈现，不做裁决"
        )

    if not items:
        raise ValueError("上下文预算过小或证据为空，禁止生成空上下文")

    stats = {
        "input_candidates": len(results),
        "context_items": len(items),
        "dropped_for_budget": dropped,
        "context_chars": used,
        "stale_items": sum(1 for item in items if item["stale"]),
        "multi_version_families": len(multi),
    }
    return {
        "context_text": "\n\n".join(kept_texts),
        "items": items,
        "flags": flags,
        "extra_notes": _render_notes(flags),
        "stats": stats,
    }


def render_prompt(
    query: str,
    context_text: str,
    *,
    config: dict | None = None,
    extra_notes: str = "",
) -> str:
    """读取外置模板并渲染；用 str.replace 而非 str.format，避免与 JSON 花括号冲突。"""
    gcfg = _gen_cfg(config)
    rel = gcfg.get("prompt_file", "config/prompts/answer_v1.txt")
    path = Path(rel)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"未找到 Prompt 模板：{path}")
    template = path.read_text(encoding="utf-8")

    schema_text = json.dumps(OUTPUT_SCHEMA, ensure_ascii=False, indent=2)
    replacements = {
        "{{QUERY}}": query,
        "{{CONTEXT}}": context_text,
        "{{OUTPUT_SCHEMA}}": schema_text,
        "{{EXTRA_NOTES}}": extra_notes or "无额外提示。请严格执行上述硬性规则。",
    }
    for key, value in replacements.items():
        if key not in template:
            raise ValueError(f"Prompt 模板缺少占位符 {key}")
        template = template.replace(key, value)
    for key in replacements:
        if key in template:
            raise ValueError(f"Prompt 模板占位符 {key} 未被完全替换")
    if DISCLAIMER_TEXT not in template:
        raise ValueError("Prompt 模板缺少固定免责声明")
    return template


def build_prompt(
    search_result: dict,
    *,
    config: dict | None = None,
    known_chunk_ids: set[str] | None = None,
    today: date | None = None,
    enrich: bool = True,
    chunks_by_id: dict[str, dict] | None = None,
    ledger_by_doc: dict[str, str] | None = None,
) -> dict:
    """主入口：检索 / 重排结果 → 可审计的上云输入（本步不发送）。

    返回值中 `should_call_llm=True` 只表示「这份 Prompt 已通过全部校验、可以发送」，
    步骤 10 不负责发送；真正调用云端 API 是步骤 11 的职责。

    `enrich=True`（默认）会在校验前按 chunk_id / doc_id 补齐制度元数据；
    验收测试传 `enrich=False` 并直接给出完整桩数据，保持零文件依赖。
    """
    query = search_result.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("检索结果缺少 query")

    base = {
        "query": query,
        "prompt_version": PROMPT_VERSION,
        "output_schema": OUTPUT_SCHEMA,
        "disclaimer": DISCLAIMER_TEXT,
    }

    if search_result.get("refused"):
        reason = search_result.get("reason", "检索证据不足")
        closest = search_result.get("results") or []
        near = "、".join(
            f"[{index}] {item.get('chunk_id', '')}"
            for index, item in enumerate(closest[:3], start=1)
        ) or "无可引用的最接近片段"
        return {
            **base,
            "refused": True,
            "should_call_llm": False,
            "reason": reason,
            # 步骤 17：复合判据下拒答不一定是因为「相似度低于阈值」——
            # 中间带会因关键词证据弱而拒答，此时 max_sim 可能高于标量阈值。
            # 旧文案硬写「X 低于阈值 Y」会输出一个数值上不成立的结论，
            # 与反幻觉目标直接冲突；改为只陈述数值，不做隐含比较判断。
            # reason 本身已含「资料库中未找到相关规定」，不再重复拼固定前缀。
            "refusal_text": (
                f"{reason}；"
                f"本次最高向量相似度 {search_result.get('max_similarity')}，"
                f"标量阈值 {search_result.get('threshold')}。"
                f"最接近内容：{near}。{DISCLAIMER_TEXT}。"
            ),
            "prompt": None,
            "context_items": [],
            "flags": [],
            "stats": {"refused": True, "closest_items": len(closest[:3])},
            "outbound_check": {
                "checked_items": 0,
                "checked_patterns": 0,
                "skipped": "拒答不进入上云链路",
            },
        }

    results = search_result.get("results") or []
    if not results:
        raise ValueError("检索结果为空且未拒答，禁止静默通过")

    if enrich:
        if chunks_by_id is None:
            chunks_by_id = {item["chunk_id"]: item for item in load_chunks()}
        results = enrich_results(
            results, chunks_by_id=chunks_by_id, ledger_by_doc=ledger_by_doc
        )
        if known_chunk_ids is None:
            known_chunk_ids = set(chunks_by_id)

    outbound = check_outbound(
        query, results, config=config, known_chunk_ids=known_chunk_ids
    )
    context = build_context(results, config=config, today=today)
    prompt = render_prompt(
        query,
        context["context_text"],
        config=config,
        extra_notes=context["extra_notes"],
    )

    stats = dict(search_result.get("stats") or {})
    stats.update(context["stats"])
    stats["prompt_chars"] = len(prompt)
    stats["prompt_version"] = PROMPT_VERSION
    stats["reranked"] = bool(search_result.get("reranked"))

    return {
        **base,
        "refused": False,
        "should_call_llm": True,
        "prompt": prompt,
        "context_items": context["items"],
        "flags": context["flags"],
        "stats": stats,
        "outbound_check": outbound,
        "filters": search_result.get("filters"),
        "max_similarity": search_result.get("max_similarity"),
    }


def _demo_result() -> dict:
    """桩数据：完全不加载索引与模型，用于演示与测试。"""
    return {
        "query": "高危患者的 Braden 评分阈值和复评频次",
        "refused": False,
        "reranked": True,
        "max_similarity": 0.72,
        "threshold": 0.5,
        "filters": {"status": "现行", "source": "本院"},
        "stats": {"after_dedupe": 1},
        "results": [
            {
                "chunk_id": "D-0088-C007",
                "doc_id": "D-0088",
                "family_id": "FAM-0012",
                "title": "压疮预防与护理制度",
                "version_label": "2025修订版",
                "status": "现行",
                "source": "本院",
                "doc_type": "制度",
                "issue_date": "2025-06-15",
                "review_date": "2026-10-01",
                "source_refs": ["D-0088#t0-r2"],
                "text": "Braden 评分｜危险等级｜复评频次：≤ 12 分｜高危｜每班复评并记录",
                "rrf_score": 0.0328,
                "rerank_score": 3.14,
            }
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="步骤 10：Prompt 组装（本步不调用云端 API）"
    )
    parser.add_argument("query", nargs="?", help="查询问题")
    parser.add_argument("--role", help="角色")
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--include-history", action="store_true")
    parser.add_argument("--include-external", action="store_true")
    parser.add_argument("--demo", action="store_true", help="用桩数据，不加载索引与模型")
    args = parser.parse_args()

    if args.demo:
        search_result = _demo_result()
        if args.query:
            search_result["query"] = args.query
        known = {"D-0088-C007"}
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
        search_result = rerank_results(raw, top_k=args.top_k)
        known = None

    result = build_prompt(
        search_result, known_chunk_ids=known, enrich=not args.demo
    )
    if result["refused"]:
        print("[拒答]", result["refusal_text"])
        return
    print("=" * 70)
    print("上云前数据出口校验：", result["outbound_check"])
    print("上下文条目数：", len(result["context_items"]))
    print("自动提示：", result["flags"] or "无")
    print("=" * 70)
    print(result["prompt"])
    print("=" * 70)
    print("[本步未调用云端 API；Prompt 仅渲染到本地，步骤 11 才发送]")


if __name__ == "__main__":
    main()
