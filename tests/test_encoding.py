import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import encode


class TokenizerStub:
    unk_token_id = 0

    def convert_tokens_to_ids(self, token):
        return 99

    def apply_chat_template(self, messages, **kwargs):
        return 'prompt'

    def encode(self, text, **kwargs):
        return [10, 11, 12] if text == 'prompt' else [20] * len(text)


class EncodingTests(unittest.TestCase):
    def test_only_answer_and_eos_supervised(self):
        data, skipped = encode([('question', 'ab')], TokenizerStub(), 6)
        self.assertEqual(data[0]['input_ids'], [10, 11, 12, 20, 20, 99])
        self.assertEqual(data[0]['labels'], [-100, -100, -100, 20, 20, 99])
        self.assertEqual(skipped, 0)

    def test_long_examples_skipped_whole(self):
        data, skipped = encode([('q1', 'a'), ('q2', 'abc')], TokenizerStub(), 5)
        self.assertEqual(len(data), 1)
        self.assertEqual(skipped, 1)

    def test_no_usable_examples_fails(self):
        with self.assertRaises(ValueError):
            encode([('q', 'abc')], TokenizerStub(), 4)


if __name__ == '__main__':
    unittest.main()
