"""步骤 17：证据感知桩客户端（供 `--stub` 一键启动模式使用）。

与 `StubLLM` 的区别：

- `StubLLM` 固定引用 `D-0088-C007`，只适合步骤 11 的单元测试；检索编排改为
  「召回 10 条、重排后截 5 条」后，该 chunk 常常不在证据里，导致每条论断
  都被引用校验剔除、触发 fail-closed 拒答。实测 15 道可生成制度题中有
  11 道因此被误拒答（73%）。
- `EvidenceAwareStub` 从 Prompt 的**第一条证据块**里取 `chunk_id` 和一段连续
  原文，动态构造合规 JSON，因此任何通过检索的查询都能走通
  「引用校验 → 正文重排 → 免责声明」全链路。

解析上的两个加固（真实 chunk 正文 29/29 都含换行）：

1. 先按 `[N] chunk_id=` 把上下文切成证据块，只在**第 1 块内**找正文，
   避免 `chunk_id` 与 `quote` 来自不同证据、制造假幻觉告警。
2. 取「正文：」后第一个**非空行**的前 40 字，且不 strip——strip 会破坏
   「quote 必须是 chunk 原文连续子串」这一硬校验。

解析不到证据时返回空 claims，由生成层 fail-closed 明确拒答，
绝不编造引用或凭空补内容。

它是确定性桩：零联网、零费用，**不代表真实模型生成质量**。
仅用于本机联调、演示与验收；真实答案请填 `DEEPSEEK_API_KEY` 后使用默认模式。
"""

import json
import re

# 不能用「【资料片段】…【用户问题】」切上下文：模板首行就写着
# 「依据下面提供的【资料片段】回答问题」，该标记在 Prompt 里出现两次，
# 从第一个标记切会把硬性规则、JSON 契约一起当成第一块，解析必然失败。
# 改为直接锁定第 1 条证据块：从 `[1] chunk_id=` 行起，到下一个证据块起点
# 或【用户问题】标记止，保证 chunk_id 与 quote 出自同一块。
_FIRST_BLOCK = re.compile(
    r"^\[1\]\s+chunk_id=(\S+)[^\n]*\n"
    r"(.*?)(?=^\[\d+\]\s+chunk_id=|【用户问题】|\Z)",
    re.MULTILINE | re.DOTALL,
)
_BODY_MARK = re.compile(r"^正文：[ \t\r]*$", re.MULTILINE)

MAX_QUOTE_CHARS = 40

DISCLAIMER = "本内容为制度资料检索结果，非医嘱，需结合临床判断"


def _first_evidence(prompt: str) -> tuple[str, str] | None:
    """返回 `(chunk_id, quote)`；解析失败返回 None，绝不降级为编造内容。"""
    first = _FIRST_BLOCK.search(prompt or "")
    if not first:
        return None
    block = first.group(2)
    mark = _BODY_MARK.search(block)
    if not mark:
        return None
    tail = block[mark.end():]
    # 不 strip：quote 必须是该 chunk 原文 text 的连续子串
    line = next((item for item in tail.splitlines() if item.strip()), "")
    quote = line[:MAX_QUOTE_CHARS]
    if not quote.strip():
        return None
    return first.group(1), quote


class EvidenceAwareStub:
    """实现 `generate(prompt) -> str` 协议，可直接注入 `generate_answer()`。"""

    is_stub = True

    def __init__(self):
        self.calls = 0
        self.last_prompt: str | None = None

    def generate(self, prompt: str) -> str:
        self.calls += 1
        self.last_prompt = prompt
        evidence = _first_evidence(prompt or "")

        claims = []
        if evidence:
            chunk_id, quote = evidence
            claims.append(
                {
                    "claim": "（证据桩）" + quote.strip(),
                    "source_id": chunk_id,
                    "quote": quote,
                    "is_inference": False,
                }
            )

        # 空 claims 时生成层会 fail-closed 拒答，这是预期的安全方向
        return json.dumps(
            {
                "answer_markdown": "（占位；程序会按校验后的 claims 重排正文）",
                "claims": claims,
                "conflicts": [],
                "disclaimer": DISCLAIMER,
            },
            ensure_ascii=False,
        )
