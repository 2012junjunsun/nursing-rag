"""步骤 17 验收测试：证据感知桩客户端与 `--stub` 启动链路。

零联网、零费用、零真实索引：全部用 `build_prompt()` 渲染出的真实 Prompt
与注入桩，不需要 FAISS、Embedding、Rerank 模型或 API Key。

锁住的四件事：

1. 从真实 Prompt 解析出的 `quote` 必须是第 1 条证据原文的连续子串，
   能通过 `validate_claims()`（否则又会退化成 fail-closed 假拒答）。
2. Prompt 模板首行本身含「【资料片段】」字样，解析不能因此切错块。
3. 解析不到证据时返回空 claims，由生成层拒答，绝不编造引用。
4. `--stub` 必须用 `EvidenceAwareStub`，且所有桩在审计里标 `stub=True`。
"""

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.server import create_app, make_llm_client
from src.config_loader import load_config
from src.generation.answer_generator import generate_answer, validate_claims
from src.generation.evidence_stub import (
    DISCLAIMER,
    EvidenceAwareStub,
    _first_evidence,
)
from src.generation.llm_client import StubLLM, is_stub_client
from src.generation.prompt_builder import DISCLAIMER_TEXT, _demo_result, build_prompt
from tests.run_eval import EvidenceStub

FIRST_TEXT = "Braden 评分｜危险等级｜复评频次：≤ 12 分｜高危｜每班复评并记录"
SECOND_TEXT = "第六条 复评频次\n高危患者每班复评并记录，交接班时复核。"


def _two_evidence_bundle(first_text=FIRST_TEXT):
    """构造含两条证据的真实渲染 Prompt，用于验证「只取第 1 块」。"""
    raw = _demo_result()
    first = dict(raw["results"][0])
    first["text"] = first_text
    second = dict(first)
    second.update(
        {
            "chunk_id": "D-0201-C004",
            "doc_id": "D-0201",
            "title": "压疮风险评估与报告流程",
            "text": SECOND_TEXT,
        }
    )
    raw["results"] = [first, second]
    return build_prompt(
        raw,
        known_chunk_ids={"D-0088-C007", "D-0201-C004"},
        enrich=False,
    )


class TestEvidenceParsing(unittest.TestCase):
    def test_template_first_line_also_mentions_context_marker(self):
        """回归锁：模板首行就写了【资料片段】，不能用它切上下文。"""
        prompt = _two_evidence_bundle()["prompt"]
        self.assertIn("【资料片段】", prompt.splitlines()[0])

    def test_first_evidence_returns_chunk_id_and_continuous_quote(self):
        bundle = _two_evidence_bundle()
        result = _first_evidence(bundle["prompt"])
        self.assertIsNotNone(result)
        chunk_id, quote = result
        self.assertEqual(chunk_id, "D-0088-C007")
        self.assertIn(quote, FIRST_TEXT)
        self.assertNotIn(quote, SECOND_TEXT)

    def test_quote_passes_citation_validation(self):
        bundle = _two_evidence_bundle()
        payload = json.loads(EvidenceAwareStub().generate(bundle["prompt"]))
        kept, rejected, faithfulness = validate_claims(
            payload, bundle["context_items"]
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(rejected, [])
        self.assertEqual(faithfulness, 1.0)
        self.assertEqual(kept[0]["source_id"], "D-0088-C007")
        self.assertFalse(kept[0]["is_inference"])

    def test_blank_first_body_line_is_skipped_without_strip(self):
        """真实 chunk 正文 29/29 含换行；首行为空时取下一非空行，且不 strip。"""
        bundle = _two_evidence_bundle(first_text="\n第一条 目的\n" + FIRST_TEXT)
        result = _first_evidence(bundle["prompt"])
        self.assertIsNotNone(result)
        chunk_id, quote = result
        self.assertEqual(chunk_id, "D-0088-C007")
        self.assertIn(quote, bundle["context_items"][0]["text"])

    def test_unparseable_prompt_returns_empty_claims(self):
        bad_prompts = (
            "",
            "没有任何证据块的裸文本",
            "【资料片段】\n【用户问题】",
            "[1] chunk_id=D-0088-C007\n但没有正文标记",
        )
        stub = EvidenceAwareStub()
        for prompt in bad_prompts:
            with self.subTest(prompt=prompt[:24]):
                payload = json.loads(stub.generate(prompt))
                self.assertEqual(payload["claims"], [])
                self.assertEqual(payload["disclaimer"], DISCLAIMER)
                self.assertEqual(payload["conflicts"], [])

    def test_stub_records_calls_and_prompt(self):
        stub = EvidenceAwareStub()
        self.assertEqual(stub.calls, 0)
        stub.generate("abc")
        stub.generate("def")
        self.assertEqual(stub.calls, 2)
        self.assertEqual(stub.last_prompt, "def")


class TestStubIdentification(unittest.TestCase):
    def test_all_three_stub_clients_are_recognized(self):
        clients = (
            StubLLM(),
            EvidenceAwareStub(),
            EvidenceStub([{"chunk_id": "D-0088-C007", "text": FIRST_TEXT}]),
        )
        for client in clients:
            with self.subTest(client=type(client).__name__):
                self.assertTrue(is_stub_client(client))

    def test_real_or_injected_clients_are_not_marked_stub(self):
        class DummyClient:
            def generate(self, prompt: str) -> str:
                return "{}"

        self.assertFalse(is_stub_client(None))
        self.assertFalse(is_stub_client(DummyClient()))
        self.assertFalse(is_stub_client("not a client"))


class TestGenerationIntegration(unittest.TestCase):
    def test_evidence_aware_stub_does_not_fail_closed(self):
        bundle = _two_evidence_bundle()
        result = generate_answer(
            bundle, llm_client=EvidenceAwareStub(), write_log=False
        )
        self.assertFalse(result["refused"])
        self.assertIsNone(result["reason"])
        self.assertEqual(len(result["claims"]), 1)
        self.assertEqual(result["rejected_claims"], [])
        self.assertEqual(result["faithfulness"], 1.0)
        self.assertIn(DISCLAIMER_TEXT, result["answer_markdown"])

    def test_audit_marks_stub_as_true(self):
        bundle = _two_evidence_bundle()
        result = generate_answer(
            bundle, llm_client=EvidenceAwareStub(), write_log=False
        )
        self.assertTrue(result["audit"]["stub"])
        self.assertTrue(result["audit"]["llm_called"])

    def test_fixed_reference_stub_fails_on_foreign_evidence(self):
        """对照：把 D-0088-C007 换掉后，旧固定引用桩会被全部剔除。"""
        raw = _demo_result()
        raw["results"][0]["chunk_id"] = "D-0201-C004"
        raw["results"][0]["doc_id"] = "D-0201"
        bundle = build_prompt(
            raw, known_chunk_ids={"D-0201-C004"}, enrich=False
        )
        result = generate_answer(bundle, llm_client=StubLLM(), write_log=False)
        self.assertTrue(result["refused"])
        self.assertEqual(len(result["rejected_claims"]), 2)
        evidence_result = generate_answer(
            bundle, llm_client=EvidenceAwareStub(), write_log=False
        )
        self.assertFalse(evidence_result["refused"])
        self.assertEqual(len(evidence_result["claims"]), 1)


class TestServerStubMode(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = dict(load_config())
        self.cfg["answer"] = dict(self.cfg["answer"])
        self.cfg["answer"]["audit_log"] = str(
            Path(self.tmp.name) / "audit.jsonl"
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _app(self):
        def pipeline(query, **kwargs):
            return _two_evidence_bundle()

        return create_app(
            llm_client=make_llm_client(True),
            pipeline=pipeline,
            config=self.cfg,
            strict=False,
        )

    def test_make_llm_client_returns_evidence_aware_stub(self):
        self.assertIsInstance(make_llm_client(True), EvidenceAwareStub)
        self.assertIsNone(make_llm_client(False))

    def test_health_and_meta_report_stub_mode(self):
        with TestClient(self._app()) as client:
            self.assertEqual(client.get("/api/health").json()["llm_mode"], "stub")
            self.assertEqual(client.get("/api/meta").json()["llm_mode"], "stub")

    def test_ask_returns_answer_instead_of_false_refusal(self):
        with TestClient(self._app()) as client:
            body = client.post("/api/ask", json={"query": "高危患者复评频次"}).json()
        self.assertFalse(body["refused"])
        self.assertEqual(len(body["claims"]), 1)
        self.assertIn(DISCLAIMER_TEXT, body["answer_markdown"])
        self.assertTrue(body["audit"]["stub"])
        self.assertIn("role_used", body)


if __name__ == "__main__":
    unittest.main()
