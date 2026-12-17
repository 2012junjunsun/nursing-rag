"""步骤 11：云端大模型客户端（可注入）。

提供三种用法：

1. `DeepSeekClient`：真实客户端，用标准库 urllib 调 DeepSeek Chat Completions。
   密钥只从 `config/.env` 读取，绝不打印、绝不写进审计日志。
2. `StubLLM`：桩客户端，返回固定的合规 JSON，不联网、零费用。
3. 任何实现了 `generate(prompt: str) -> str` 的对象都能注入 `generate_answer()`，
   因此验收测试完全不需要真实 API Key。

**导入本模块不会发起任何网络请求**；只有显式调用
`DeepSeekClient().generate()` 才会连接云端。
"""

import json
import urllib.error
import urllib.request
from typing import Protocol

from src.config_loader import is_placeholder, load_config, load_secret


class LLMClient(Protocol):
    """鸭子类型协议：只要有 generate 方法就能注入。"""

    def generate(self, prompt: str) -> str: ...


class MissingAPIKeyError(RuntimeError):
    """未配置真实 API Key 时抛出，避免静默失败或误发请求。"""


class DeepSeekClient:
    """真实云端客户端。构造时若 Key 仍是占位符，立即抛错，不发起请求。"""

    def __init__(self, config: dict | None = None):
        cfg = config or load_config()
        llm = cfg.get("llm", {})
        acfg = cfg.get("answer", {})
        self.model = llm.get("model", "deepseek-chat")
        self.api_base = llm.get(
            "api_base", "https://api.deepseek.com/chat/completions"
        )
        self.temperature = float(llm.get("temperature", 0))
        self.timeout = int(acfg.get("request_timeout_seconds", 60))
        self.max_tokens = int(acfg.get("max_tokens", 2048))
        self.api_key = load_secret("DEEPSEEK_API_KEY")
        if is_placeholder(self.api_key):
            raise MissingAPIKeyError(
                "未配置真实 DEEPSEEK_API_KEY（当前为占位符）。"
                "请复制 config/.env.example 为 config/.env 并填入真实值；"
                "本步骤的验收测试与 --demo 不需要 Key、不产生费用。"
            )

    def generate(self, prompt: str) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt 为空，拒绝发起云端请求")
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        request = urllib.request.Request(
            self.api_base,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"云端 API 返回 HTTP {exc.code}") from exc
        except TimeoutError as exc:
            # 关键修复：urlopen 读超时抛的是 TimeoutError（socket.timeout 的别名），
            # 它不是 URLError / HTTPError 的子类。此前未捕获，会直接穿透到
            # generate_answer() 之外，导致重试机制对超时场景完全失效。
            # 转为 RuntimeError 后，调用方既能重试，也能在决策反馈里归类原因。
            raise RuntimeError(
                f"云端 API 单次调用超时（上限 {self.timeout} 秒）"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"云端 API 连接失败：{exc.reason}") from exc
        try:
            return payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                "云端 API 返回结构异常，缺少 choices[0].message.content"
            ) from exc


STUB_PAYLOAD = {
    "answer_markdown": "（模型正文占位；程序会按校验后的 claims 重排，不直接采用）",
    "claims": [
        {
            "claim": "Braden 评分 ≤ 12 分列为高危，需每班复评并记录。",
            "source_id": "D-0088-C007",
            "quote": "≤ 12 分｜高危｜每班复评并记录",
            "is_inference": False,
        },
        {
            "claim": "对 ≤ 12 分的高危患者，建议把每班复评的执行情况列为重点核查环节。",
            "source_id": "D-0088-C007",
            "quote": "每班复评",
            "is_inference": True,
        },
    ],
    "conflicts": [],
    "disclaimer": "本内容为制度资料检索结果，非医嘱，需结合临床判断",
}

STUB_RESPONSE = json.dumps(STUB_PAYLOAD, ensure_ascii=False, indent=2)


def is_stub_client(client) -> bool:
    """判断客户端是否为「桩」：零联网、零费用，答案不代表真实模型质量。

    用类属性 `is_stub` 做鸭子类型标记，而不是把类名写死在 isinstance 里：
    步骤 16 的 `EvidenceStub`、步骤 17 的 `EvidenceAwareStub` 都是桩，
    新增桩客户端时只需加一行标记，不必回来改审计与状态的判定逻辑。

    审计日志的 `stub` 字段和 API 的 `llm_mode` 都以此为准——否则桩调用
    会被误记成「真实云端调用」，事后追溯费用与质量结论时会出现假证据。
    """
    return bool(getattr(client, "is_stub", False))


class StubLLM:
    """桩客户端：返回固定 JSON，不联网、零费用，用于 --demo 与验收测试。"""

    is_stub = True

    def __init__(self, response: str | None = None):
        self.response = response if response is not None else STUB_RESPONSE
        self.calls = 0
        self.last_prompt: str | None = None

    def generate(self, prompt: str) -> str:
        self.calls += 1
        self.last_prompt = prompt
        return self.response
