import unittest

from speech_recognition.assistant import is_stop_word
from speech_recognition.llm import normalize_target, parse_intent

VALID = {"pick", "prioritize", "cancel", "stop", "resume", "none"}


class TestIntent(unittest.TestCase):
    def test_normalize_target(self):
        for raw, expected in {"A": "A", "a": "A", "Ａ": "A", "エー": "A", "ビー": "B", "Cの箱": "C", "B箱": "B", "": "", "赤い箱": "赤い"}.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_target(raw), expected)

    def test_parse_intent(self):
        i = parse_intent('{"action": "pick", "target": "ｂ", "reply": "取ります"}', VALID)
        self.assertEqual((i.action, i.target, i.reply), ("pick", "B", "取ります"))
        # 余計な文字付き・未知の action は none
        i = parse_intent('結果: {"action": "dance", "target": "", "reply": "はい"} です', VALID)
        self.assertEqual(i.action, "none")

    def test_stop_word(self):
        words = ["止まって", "ストップ", "待って"]
        self.assertTrue(is_stop_word("止まって！", words))
        self.assertTrue(is_stop_word("、ストップ", words))
        self.assertFalse(is_stop_word("Aの箱をとって", words))


if __name__ == "__main__":
    unittest.main()
