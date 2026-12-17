"""步骤 7 验收测试（一）：中文分词与护理术语词典。

不依赖 torch / FAISS，可独立运行。
运行：.venv/Scripts/python.exe -m unittest tests.test_tokenizer -v
"""

import tempfile
import unittest
from pathlib import Path

from src.retrieval.tokenizer import TERMS_PATH, load_terms, tokenize


class TestTerms(unittest.TestCase):
    """词典加载与自定义词注册。"""

    def test_default_terms_file_exists_and_nonempty(self):
        self.assertTrue(TERMS_PATH.is_file())
        terms = load_terms()
        self.assertGreater(len(terms), 10)
        self.assertIn("压力性损伤", terms)
        self.assertIn("器械相关压力性损伤", terms)

    def test_comment_lines_are_not_registered(self):
        terms = load_terms()
        self.assertNotIn("#", terms)
        self.assertTrue(all(not t.startswith("#") for t in terms))

    def test_custom_dict_is_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "terms.txt"
            path.write_text(
                "# 临时测试词典\n器械相关压力性损伤 50 n\n压疮 50 n\n",
                encoding="utf-8",
            )
            self.assertEqual(load_terms(path), ["器械相关压力性损伤", "压疮"])

    def test_missing_dict_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                load_terms(Path(tmp) / "missing.txt")

    def test_empty_dict_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.txt"
            path.write_text("# 只有注释\n\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "词典为空"):
                load_terms(path)


class TestTokenize(unittest.TestCase):
    """分词行为：术语完整、数值保留、标点过滤。"""

    def test_compound_nursing_term_not_split(self):
        tokens = tokenize("记录器械相关压力性损伤的发生情况")
        self.assertIn("器械相关压力性损伤", tokens)

    def test_short_term_not_split(self):
        tokens = tokenize("每班检查压力性损伤高危患者皮肤")
        self.assertIn("压力性损伤", tokens)

    def test_numeric_threshold_tokens_preserved(self):
        tokens = tokenize("评分 ≤ 12 分列为高危，每班复评")
        self.assertIn("12", tokens)
        self.assertIn("分", tokens)

    def test_time_unit_token_preserved(self):
        tokens = tokenize("发现 2 期及以上院内压力性损伤，24 小时内上报")
        self.assertIn("24", tokens)
        self.assertIn("小时", tokens)
        self.assertIn("期", tokens)

    def test_english_is_lowercased(self):
        tokens = tokenize("Braden 量表首次评估")
        self.assertIn("braden", tokens)

    def test_punctuation_and_whitespace_filtered(self):
        self.assertEqual(tokenize("  ≤  ， 。 ｜  "), [])
        self.assertEqual(tokenize("   \n\t "), [])

    def test_empty_input_returns_empty_list(self):
        self.assertEqual(tokenize(""), [])


if __name__ == "__main__":
    unittest.main()
