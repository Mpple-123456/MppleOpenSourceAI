"""Basic smoke tests. Run: python -m unittest discover -s tests -v"""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from common import iter_jsonl, jsonl_paths, parse_size  # noqa: E402
from finetune import format_example, parse_example  # noqa: E402
from synthesize import TEMPLATES, render_example  # noqa: E402


class TestCommon(unittest.TestCase):
    def test_parse_size(self):
        self.assertEqual(parse_size("5GB"), 5 * 1024 ** 3)
        self.assertEqual(parse_size("500MB"), 500 * 1024 ** 2)
        self.assertEqual(parse_size(1024), 1024)

    def test_render_example(self):
        lang = random.choice(list(TEMPLATES))
        record = render_example(lang, random.Random(7))
        self.assertEqual(record["lang"], lang)
        self.assertIn("### 指令:", record["text"])
        self.assertIn("### 回复:", record["text"])
        self.assertTrue(record["text"].endswith("<eos>"))


class TestFinetuneFormat(unittest.TestCase):
    def test_parse_example(self):
        text = "### 指令:\n写一个函数\n\n### 回复:\n```python\npass\n```\n<eos>"
        instruction, response = parse_example(text)
        self.assertEqual(instruction, "写一个函数")
        self.assertIn("```python", response)

    def test_plain_format_without_chat_template(self):
        class FakeTokenizer:
            eos_token = "<|endoftext|>"
            eos_token_id = 1

        text = "### 指令:\n写一个函数\n\n### 回复:\npass\n<eos>"
        out = format_example(text, FakeTokenizer(), "plain")
        self.assertIn("### Instruction:", out)
        self.assertIn("写一个函数", out)
        self.assertTrue(out.endswith("<|endoftext|>"))


class TestCompressedCorpus(unittest.TestCase):
    def test_streaming_decompress(self):
        compressed = ROOT / "data" / "raw" / "compressed"
        paths = jsonl_paths(compressed)
        if not paths:
            self.skipTest("压缩语料尚未生成")
        record = next(iter_jsonl(paths[:1]))
        self.assertIn("text", record)
        self.assertIsInstance(record["text"], str)
        self.assertTrue(record["text"])


class TestTokenizer(unittest.TestCase):
    def test_roundtrip_if_exists(self):
        path = ROOT / "data" / "tokenizer" / "tokenizer.json"
        if not path.exists():
            self.skipTest("tokenizer 尚未训练")
        from tokenizers import Tokenizer  # type: ignore

        tokenizer = Tokenizer.from_file(str(path))
        probe = "### 指令:\n写个函数\n\n### 回复:\nreturn 1\n<eos>"
        encoded = tokenizer.encode(probe)
        bos = tokenizer.token_to_id("<bos>")
        ids = encoded.ids[1:] if encoded.ids and encoded.ids[0] == bos else encoded.ids
        self.assertEqual(tokenizer.decode(ids, skip_special_tokens=False), probe)


class TestModel(unittest.TestCase):
    def test_forward_if_torch(self):
        try:
            import torch  # type: ignore
        except ImportError:
            self.skipTest("torch 尚未安装")
        from model import GPT, GPTConfig  # type: ignore

        model = GPT(GPTConfig(vocab_size=128, block_size=16, n_layer=1, n_head=2, n_embd=16))
        idx = torch.randint(0, 128, (2, 8))
        logits, loss = model(idx, idx)
        self.assertEqual(tuple(logits.shape), (2, 8, 128))
        self.assertIsNotNone(loss)


if __name__ == "__main__":
    unittest.main()
