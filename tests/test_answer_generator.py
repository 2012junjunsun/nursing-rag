"""步骤 11 验收测试：生成与推理链。

全部注入假客户端，不发起网络请求、不需要 API Key、不产生费用。
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.config_loader import load_config
from src.generation.answer_generator import (
    ANSWER_VERSION,
    build_answer_markdown,
    check_call_gate,
    extract_json,
    generate_answer,
    validate_claims,
)
from src.generation.llm_client import (
    STUB_PAYLOAD,
    STUB_RESPONSE,
    DeepSeekClient,
    MissingAPIKeyError,
    StubLLM,
)
from src.generation.prompt_builder import DISCLAIMER_TEXT, _demo_result, build_prompt

KNOWN = {"D-0088-C007"}
DEMO_TEXT = "Braden 评分｜危险等级｜复评频次：≤ 12 分｜高危｜每班复评并记录"


def _bundle(**overrides):
    result = build_prompt(
        _demo_result(), known_chunk_ids=KNOWN, enrich=False
    )
    result.update(overrides)
    return result


def _cfg(**overrides):
    answer = {
        "answer_version": ANSWER_VERSION,
        "max_retries": 1,
        "request_timeout_seconds": 60,
        "max_tokens": 2048,
        "audit_log": "output/llm_audit.jsonl",
    }
    answer.update(overrides.get("answer", {}))
    return {
        "answer": answer,
        "architecture": {
            "patient_data_cloud_allowed": overrides.get(
                "patient_data_cloud_allowed", False
            )
        },
        "llm": {
            "model": "deepseek-chat",
            "api_base": "https://api.deepseek.com/chat/completions",
            "temperature": 0,
        },
    }


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.model = "fake-model"

    def generate(self, prompt: str) -> str:
        self.calls += 1
        return self.responses[min(self.calls - 1, len(self.responses) - 1)]


def _payload(claims=None, **overrides):
    data = {
        "answer_markdown": "（占位）",
        "claims": claims if claims is not None else json.loads(
            json.dumps(STUB_PAYLOAD["claims"], ensure_ascii=False)
        ),
        "conflicts": [],
        "disclaimer": DISCLAIMER_TEXT,
    }
    data.update(overrides)
    return json.dumps(data, ensure_ascii=False)


class TestGate(unittest.TestCase):
    def test_valid_bundle_passes(self):
        self.assertTrue(check_call_gate(_bundle(), _cfg()))

    def test_refused_bundle_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "已拒答"):
            check_call_gate(_bundle(refused=True), _cfg())

    def test_missing_should_call_llm_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "生成准入"):
            check_call_gate(_bundle(should_call_llm=False), _cfg())

    def test_missing_outbound_check_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "数据出口校验缺失"):
            check_call_gate(_bundle(outbound_check={}), _cfg())

    def test_count_mismatch_is_rejected(self):
        bad = _bundle()
        bad["outbound_check"]["checked_items"] = 99
        with self.assertRaisesRegex(ValueError, "条数不符"):
            check_call_gate(bad, _cfg())

    def test_empty_prompt_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Prompt 为空"):
            check_call_gate(_bundle(prompt=""), _cfg())

    def test_patient_cloud_switch_blocks_call(self):
        with self.assertRaisesRegex(ValueError, "双通路安全标记异常"):
            check_call_gate(_bundle(), _cfg(patient_data_cloud_allowed=True))


class TestExtractJson(unittest.TestCase):
    def test_plain_json(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})

    def test_fenced_json_block(self):
        raw = '```json\n{"a": 1}\n```'
        self.assertEqual(extract_json(raw), {"a": 1})

    def test_surrounding_text(self):
        raw = '好的，结果如下：\n{"a": 1}\n以上。'
        self.assertEqual(extract_json(raw), {"a": 1})

    def test_invalid_json_raises(self):
        with self.assertRaisesRegex(ValueError, "不是合法 JSON"):
            extract_json("{不是 JSON}")

    def test_no_object_raises(self):
        with self.assertRaisesRegex(ValueError, "未找到 JSON 对象"):
            extract_json("模型拒绝回答")

    def test_empty_raises(self):
        with self.assertRaisesRegex(ValueError, "返回为空"):
            extract_json("   ")

    def test_plain_array_raises(self):
        with self.assertRaisesRegex(ValueError, "未找到 JSON 对象"):
            extract_json("[1, 2, 3]")


class TestValidateClaims(unittest.TestCase):
    def setUp(self):
        self.items = _bundle()["context_items"]

    def test_valid_claims_are_kept(self):
        payload = json.loads(_payload())
        kept, rejected, score = validate_claims(payload, self.items)
        self.assertEqual(len(kept), 2)
        self.assertEqual(rejected, [])
        self.assertEqual(score, 1.0)

    def test_fabricated_quote_is_rejected(self):
        claims = [{
            "claim": "虚构论断", "source_id": "D-0088-C007",
            "quote": "这句原文里根本没有", "is_inference": False,
        }]
        kept, rejected, score = validate_claims(
            {"claims": claims}, self.items
        )
        self.assertEqual(kept, [])
        self.assertIn("编造引用", rejected[0]["reason"])
        self.assertEqual(score, 0.0)

    def test_unknown_source_id_is_rejected(self):
        claims = [{
            "claim": "虚构论断", "source_id": "D-9999-C999",
            "quote": "任意", "is_inference": False,
        }]
        _, rejected, _ = validate_claims({"claims": claims}, self.items)
        self.assertIn("不在本次证据集", rejected[0]["reason"])

    def test_missing_field_is_rejected(self):
        _, rejected, _ = validate_claims(
            {"claims": [{"claim": "x"}]}, self.items
        )
        self.assertIn("缺少字段", rejected[0]["reason"])

    def test_non_bool_is_inference_is_rejected(self):
        claims = [{
            "claim": "x", "source_id": "D-0088-C007",
            "quote": "每班复评", "is_inference": "false",
        }]
        _, rejected, _ = validate_claims({"claims": claims}, self.items)
        self.assertIn("不是布尔值", rejected[0]["reason"])

    def test_empty_claim_is_rejected(self):
        claims = [{
            "claim": "  ", "source_id": "D-0088-C007",
            "quote": "每班复评", "is_inference": False,
        }]
        _, rejected, _ = validate_claims({"claims": claims}, self.items)
        self.assertIn("claim 为空", rejected[0]["reason"])

    def test_claims_not_list_raises(self):
        with self.assertRaisesRegex(ValueError, "缺少 claims 数组"):
            validate_claims({"claims": "oops"}, self.items)

    def test_partial_failure_yields_half_faithfulness(self):
        claims = [
            {
                "claim": "真实论断", "source_id": "D-0088-C007",
                "quote": "每班复评", "is_inference": False,
            },
            {
                "claim": "编造论断", "source_id": "D-0088-C007",
                "quote": "不存在的话", "is_inference": False,
            },
        ]
        kept, rejected, score = validate_claims(
            {"claims": claims}, self.items
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(score, 0.5)

    def test_empty_claims_yields_none_faithfulness(self):
        _, _, score = validate_claims({"claims": []}, self.items)
        self.assertIsNone(score)


class TestMarkdown(unittest.TestCase):
    def test_facts_and_inferences_are_separate(self):
        payload = json.loads(_payload())
        kept, _, _ = validate_claims(payload, _bundle()["context_items"])
        text = build_answer_markdown(kept, [], DISCLAIMER_TEXT, [], "测试问题")
        self.assertIn("## 事实（原文依据）", text)
        self.assertIn("## 归纳提示（基于资料归纳，非原文直接表述）", text)
        self.assertIn("D-0088-C007", text)

    def test_rejected_claims_are_listed(self):
        text = build_answer_markdown(
            [], [], DISCLAIMER_TEXT,
            [{"reason": "疑似编造引用"}], "测试问题",
        )
        self.assertIn("## 未通过引用核验（已剔除）", text)
        self.assertIn("疑似编造引用", text)

    def test_conflicts_are_listed_without_verdict(self):
        text = build_answer_markdown(
            [], ["版本 A 与版本 B 表述不同"], DISCLAIMER_TEXT, [], "测试问题"
        )
        self.assertIn("## 并列冲突（不做裁决）", text)
        self.assertIn("版本 A 与版本 B 表述不同", text)


class TestGenerateAnswer(unittest.TestCase):
    def test_refusal_bundle_never_calls_llm(self):
        client = FakeLLM([STUB_RESPONSE])
        refused = _bundle(
            refused=True, reason="相似度低于阈值",
            refusal_text="资料库中未找到相关规定。",
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = generate_answer(
                refused, llm_client=client, config=_cfg(),
                audit_path=Path(tmp) / "audit.jsonl",
            )
        self.assertTrue(result["refused"])
        self.assertEqual(client.calls, 0)
        self.assertFalse(result["audit"]["llm_called"])

    def test_stub_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = generate_answer(
                _bundle(), llm_client=StubLLM(), config=_cfg(),
                audit_path=Path(tmp) / "audit.jsonl",
            )
        self.assertFalse(result["refused"])
        self.assertEqual(len(result["claims"]), 2)
        self.assertEqual(result["faithfulness"], 1.0)
        self.assertEqual(result["disclaimer"], DISCLAIMER_TEXT)
        self.assertIn("## 事实（原文依据）", result["answer_markdown"])

    def test_exclude_and_record_strategy(self):
        claims = [
            {
                "claim": "真实论断", "source_id": "D-0088-C007",
                "quote": "每班复评", "is_inference": False,
            },
            {
                "claim": "编造论断", "source_id": "D-0088-C007",
                "quote": "不存在的原文", "is_inference": False,
            },
        ]
        client = FakeLLM([_payload(claims=claims)])
        with tempfile.TemporaryDirectory() as tmp:
            result = generate_answer(
                _bundle(), llm_client=client, config=_cfg(),
                audit_path=Path(tmp) / "audit.jsonl",
            )
        self.assertFalse(result["refused"], "一条小错不应让整题无答案")
        self.assertEqual(len(result["claims"]), 1)
        self.assertEqual(len(result["rejected_claims"]), 1)
        self.assertEqual(result["faithfulness"], 0.5)
        self.assertIn("未通过引用核验", result["answer_markdown"])

    def test_disclaimer_is_forced_from_code(self):
        client = FakeLLM([_payload(disclaimer="模型自己乱写的免责声明")])
        with tempfile.TemporaryDirectory() as tmp:
            result = generate_answer(
                _bundle(), llm_client=client, config=_cfg(),
                audit_path=Path(tmp) / "audit.jsonl",
            )
        self.assertEqual(result["disclaimer"], DISCLAIMER_TEXT)
        self.assertNotIn("模型自己乱写", result["answer_markdown"])

    def test_parse_failure_retries_then_refuses(self):
        client = FakeLLM(["not json", "still not json"])
        with tempfile.TemporaryDirectory() as tmp:
            result = generate_answer(
                _bundle(), llm_client=client, config=_cfg(),
                audit_path=Path(tmp) / "audit.jsonl",
            )
        self.assertTrue(result["refused"])
        self.assertEqual(client.calls, 2)
        self.assertIn("无法解析", result["reason"])

    def test_three_failures_exhaust_retries_and_request_decision(self):
        """3 次全部失败后停止调用，并返回 retry_exhausted 决策字段。"""
        client = FakeLLM(["not json", "still not json", "again not json"])
        # _cfg() 默认 max_retries=1（共 2 次），这里显式给 2 次重试 = 共 3 次
        config = _cfg(answer={"max_retries": 2})
        with tempfile.TemporaryDirectory() as tmp:
            result = generate_answer(
                _bundle(), llm_client=client, config=config,
                audit_path=Path(tmp) / "audit.jsonl",
            )
        self.assertTrue(result["refused"])
        self.assertEqual(client.calls, 3, "应恰好调用 3 次，不多不少")
        self.assertFalse(client.calls > 3, "3 次用尽后必须停止，不得继续调用")
        self.assertTrue(result["retry_exhausted"])
        decision = result["decision"]
        self.assertTrue(decision["required"])
        self.assertEqual(decision["attempts"], 3)
        self.assertIn("retry", decision["options"])
        self.assertIn("rephrase", decision["options"])
        self.assertIn("换个问法", decision["question"])
        # 失败原因须归类且不泄露原始异常全文
        self.assertIn(decision["kind"], {"format", "timeout", "http_error",
                                         "rate_limited", "forbidden", "connection"})
        self.assertNotIn("not json", result["answer_markdown"])

    def test_audit_records_intermediate_failure_kinds(self):
        """先失败后成功时，审计须记录第一次失败的类别，便于诊断。"""

        class FailThenOk:
            def __init__(self):
                self.calls = 0
                self.model = "fake"

            def generate(self, prompt: str) -> str:
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("云端 API 单次调用超时（上限 120 秒）")
                return STUB_RESPONSE

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.jsonl"
            result = generate_answer(
                _bundle(), llm_client=FailThenOk(), config=_cfg(),
                audit_path=path,
            )
            record = json.loads(path.read_text(encoding="utf-8").strip())
        self.assertEqual(result["audit"]["attempt_failures"], ["timeout"])
        self.assertEqual(record["attempt_failures"], ["timeout"])

    def test_retry_decision_classifies_timeout(self):
        """超时类失败应归类为 timeout，提示用户是单次调用超时。"""
        kind, hint = __import__(
            "src.generation.answer_generator", fromlist=["classify_generation_failure"]
        ).classify_generation_failure("云端 API 单次调用超时（上限 120 秒）")
        self.assertEqual(kind, "timeout")
        self.assertIn("超时", hint)

    def test_parse_failure_then_success_on_retry(self):
        client = FakeLLM(["bad output", STUB_RESPONSE])
        with tempfile.TemporaryDirectory() as tmp:
            result = generate_answer(
                _bundle(), llm_client=client, config=_cfg(),
                audit_path=Path(tmp) / "audit.jsonl",
            )
        self.assertFalse(result["refused"])
        self.assertEqual(client.calls, 2)
        self.assertEqual(result["faithfulness"], 1.0)

    def test_all_claims_rejected_refuses_but_records(self):
        claims = [{
            "claim": "虚构", "source_id": "D-0088-C007",
            "quote": "不存在", "is_inference": False,
        }]
        client = FakeLLM([_payload(claims=claims)])
        with tempfile.TemporaryDirectory() as tmp:
            result = generate_answer(
                _bundle(), llm_client=client, config=_cfg(),
                audit_path=Path(tmp) / "audit.jsonl",
            )
        self.assertTrue(result["refused"])
        self.assertEqual(result["faithfulness"], 0.0)
        self.assertEqual(len(result["rejected_claims"]), 1)

    def test_audit_contains_only_metadata(self):
        query = _bundle()["query"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.jsonl"
            generate_answer(
                _bundle(), llm_client=StubLLM(), config=_cfg(), audit_path=path
            )
            content = path.read_text(encoding="utf-8")
            record = json.loads(content.strip().splitlines()[0])
        self.assertNotIn(query, content)
        self.assertNotIn(DEMO_TEXT, content)
        self.assertNotIn("Bearer", content)
        self.assertIn("query_sha256_12", record)
        self.assertIn("faithfulness", record)
        self.assertEqual(record["answer_version"], ANSWER_VERSION)

    def test_audit_is_append_only_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.jsonl"
            for _ in range(2):
                generate_answer(
                    _bundle(), llm_client=StubLLM(), config=_cfg(),
                    audit_path=path,
                )
            lines = path.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 2)
        for line in lines:
            self.assertTrue(isinstance(json.loads(line), dict))

    def test_write_log_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.jsonl"
            generate_answer(
                _bundle(), llm_client=StubLLM(), config=_cfg(),
                audit_path=path, write_log=False,
            )
            self.assertFalse(path.exists())

    def test_missing_api_key_raises_without_network(self):
        with patch(
            "src.generation.llm_client.load_secret",
            return_value="your_api_key_here",
        ):
            with self.assertRaises(MissingAPIKeyError):
                DeepSeekClient(_cfg())

    def test_urlopen_timeout_is_wrapped_as_runtime_error(self):
        """读超时必须转成 RuntimeError，才能被 generate_answer 的重试逻辑接住。"""
        with patch(
            "src.generation.llm_client.load_secret", return_value="sk-test"
        ), patch(
            "src.generation.llm_client.urllib.request.urlopen",
            side_effect=TimeoutError("timed out"),
        ):
            client = DeepSeekClient(_cfg())
            with self.assertRaises(RuntimeError) as ctx:
                client.generate("任意 prompt")
        self.assertIn("超时", str(ctx.exception))

    def test_urlopen_timeout_retries_within_generate_answer(self):
        """超时经包装后，应在 generate_answer 内被重试，而非穿透到外层。"""

        class TimeoutThenOk:
            def __init__(self):
                self.calls = 0
                self.model = "fake"

            def generate(self, prompt: str) -> str:
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("云端 API 单次调用超时（上限 120 秒）")
                return STUB_RESPONSE

        client = TimeoutThenOk()
        with tempfile.TemporaryDirectory() as tmp:
            result = generate_answer(
                _bundle(), llm_client=client, config=_cfg(),
                audit_path=Path(tmp) / "audit.jsonl",
            )
        self.assertFalse(result["refused"])
        self.assertEqual(client.calls, 2)

    def test_real_config_has_answer_section(self):
        cfg = load_config()
        self.assertEqual(cfg["answer"]["answer_version"], ANSWER_VERSION)
        self.assertIn("api_base", cfg["llm"])
        self.assertFalse(cfg["architecture"]["patient_data_cloud_allowed"])


if __name__ == "__main__":
    unittest.main()
