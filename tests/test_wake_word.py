import unittest

from speech_recognition.wake_word import extract_command


class TestWakeWord(unittest.TestCase):
    def test_with_command(self):
        cases = {
            "G1、前に進んで": "前に進んで",
            "G1，右を向いて。": "右を向いて。",
            "Ｇ１、こんにちは": "こんにちは",
            "g1 stop": "stop",
            "G-1、止まって": "止まって",
            "ジーワン、手を振って": "手を振って",
            "じーわん 座って": "座って",
            "Gワン、歩いて": "歩いて",
            "ねえG1、元気？": "元気?",
            "G one, hello": "hello",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(extract_command(text), expected)

    def test_wake_only(self):
        for text in ["G1", "G1。", "ジーワン！", " Ｇ１ "]:
            with self.subTest(text=text):
                self.assertEqual(extract_command(text), "")

    def test_ignored(self):
        for text in ["前に進んで", "今日はいい天気", "", "1G、進んで", "その G1 は何？"]:
            with self.subTest(text=text):
                self.assertIsNone(extract_command(text))


if __name__ == "__main__":
    unittest.main()
