"""PC のマイク音声を Whisper (faster-whisper) で認識し，
「G1，〜」と話しかけられたときだけ「〜」の部分をテキストとして出力する．

使い方:
    pixi run listen                    # デフォルト設定で起動
    pixi run listen --model medium     # モデル変更
    pixi run list-devices              # 入力デバイス一覧

ライブラリとして:
    from speech_recognition.listener import WakeWordListener
    WakeWordListener(on_command=lambda text: print(text)).run()
"""

import argparse
import collections
import json
import queue
import sys
import time
from typing import Callable, Optional

import numpy as np
import sounddevice as sd
import webrtcvad
from faster_whisper import WhisperModel

from .wake_word import extract_command

SAMPLE_RATE = 16000  # Whisper / webrtcvad ともに 16kHz
FRAME_MS = 30  # webrtcvad が受け付けるフレーム長 (10/20/30ms)
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000

# 無音・雑音に対して Whisper が出しがちな定型文
_HALLUCINATIONS = (
    "ご視聴ありがとうございました",
    "チャンネル登録",
    "最後までご視聴",
    "お疲れ様でした",
)


class WakeWordListener:
    def __init__(
        self,
        on_command: Callable[[str], None],
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "int8",
        language: str = "ja",
        input_device: Optional[str] = None,
        vad_aggressiveness: int = 2,
        silence_ms: int = 700,
        min_speech_ms: int = 300,
        max_speech_s: float = 15.0,
        follow_up_s: float = 5.0,
        min_rms: float = 0.01,
        verbose: bool = False,
    ):
        """
        Args:
            on_command: コマンド文を受け取るコールバック
            model_size: Whisper モデル (tiny/base/small/medium/large-v3 など)
            silence_ms: この長さ無音が続いたら発話終了とみなす
            min_speech_ms: これより短い発話は無視（咳・物音対策）
            max_speech_s: 1 発話の最大長
            follow_up_s: 「G1」とだけ言った後，この秒数以内の発話をコマンドとして扱う
            min_rms: 発話区間の RMS (0〜1) がこれ未満なら認識しない
            verbose: 無視した発話もログ出力する
        """
        self.on_command = on_command
        self.language = language
        self.input_device = input_device
        self.vad = webrtcvad.Vad(vad_aggressiveness)
        self.silence_frames = silence_ms // FRAME_MS
        self.min_speech_frames = min_speech_ms // FRAME_MS
        self.max_speech_frames = int(max_speech_s * 1000) // FRAME_MS
        self.follow_up_s = follow_up_s
        self.min_rms = min_rms
        self.verbose = verbose
        self._audio_q: "queue.Queue[bytes]" = queue.Queue()
        self._armed_until = 0.0  # 「G1」単独発話後の待ち受け期限
        # DC 成分・低周波ドリフト除去用 1 次ハイパスフィルタ (fc ≒ 80Hz) の状態
        self._hp_a = 1.0 / (1.0 + 2 * np.pi * 80.0 / SAMPLE_RATE)
        self._hp_x = 0.0
        self._hp_y = 0.0

        _log(f"Whisper モデル '{model_size}' をロード中...")
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        _log("ロード完了")

    # ------------------------------------------------------------------
    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            _log(f"[audio] {status}")
        x = indata[:, 0]
        y = np.empty_like(x)
        a, px, py = self._hp_a, self._hp_x, self._hp_y
        for i, xi in enumerate(x):
            py = a * (py + xi - px)
            px = xi
            y[i] = py
        self._hp_x, self._hp_y = float(px), float(py)
        pcm = (np.clip(y, -1.0, 1.0) * 32767).astype(np.int16)
        self._audio_q.put(pcm.tobytes())

    def _utterances(self):
        """VAD で区切った発話 (float32 ndarray) を順に yield する．"""
        # 発話開始直前の音も含めるためのリングバッファ (約 300ms)
        pre_roll = collections.deque(maxlen=10)
        voiced: list[bytes] = []
        speech_frames = 0
        silent_run = 0
        in_speech = False

        while True:
            frame = self._audio_q.get()
            is_speech = self.vad.is_speech(frame, SAMPLE_RATE)

            if not in_speech:
                pre_roll.append(frame)
                if is_speech:
                    in_speech = True
                    voiced = list(pre_roll)
                    speech_frames = 1
                    silent_run = 0
                continue

            voiced.append(frame)
            if is_speech:
                speech_frames += 1
                silent_run = 0
            else:
                silent_run += 1

            if silent_run >= self.silence_frames or len(voiced) >= self.max_speech_frames:
                in_speech = False
                pre_roll.clear()
                if speech_frames >= self.min_speech_frames:
                    pcm = np.frombuffer(b"".join(voiced), dtype=np.int16)
                    yield pcm.astype(np.float32) / 32768.0
                voiced = []

    def _transcribe(self, audio: np.ndarray) -> str:
        # 小さすぎる音は無視（無音に対する Whisper の幻聴対策）
        rms = float(np.sqrt(np.mean(audio**2)))
        if self.verbose:
            _log(f"[vad] 発話区間 {len(audio) / SAMPLE_RATE:.1f}s, rms={rms:.3f}")
        if rms < self.min_rms:
            return ""
        segments, _ = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=5,
            # 「G1」を正しく書き起こしやすくするためのヒント
            # (initial_prompt に文例を入れると，雑音時にその文例を幻聴するため hotwords を使う)
            hotwords="G1",
            condition_on_previous_text=False,
            vad_filter=False,
        )
        texts = []
        for s in segments:
            # 発話らしくない / 自信の低いセグメントを除外
            if s.no_speech_prob > 0.6 or s.avg_logprob < -1.0 or s.compression_ratio > 2.4:
                continue
            if any(h in s.text for h in _HALLUCINATIONS):
                continue
            texts.append(s.text)
        return "".join(texts).strip()

    def _handle(self, text: str):
        if not text:
            return
        command = extract_command(text)
        now = time.monotonic()

        if command is None:
            # ウェイクワード無し．直前に「G1」だけ言われていればコマンドとして扱う
            if now < self._armed_until:
                self._armed_until = 0.0
                self.on_command(text)
            elif self.verbose:
                _log(f"[ignore] {text}")
            return

        if command == "":
            _log(f"[wake] 「G1」を検出．{self.follow_up_s:.0f} 秒以内に続けて話してください")
            self._armed_until = now + self.follow_up_s
            return

        self._armed_until = 0.0
        self.on_command(command)

    def run(self):
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SAMPLES,
            dtype="float32",
            channels=1,
            device=self.input_device,
            callback=self._audio_callback,
        ):
            _log("待ち受け中...「G1，〜」と話しかけてください (Ctrl+C で終了)")
            for audio in self._utterances():
                self._handle(self._transcribe(audio))
                # 認識・コールバック（LLM 応答の発話など）の間に溜まった音声は捨てる
                # （自分の返答音声を拾って再認識しないように）
                self._drain()

    def _drain(self):
        while True:
            try:
                self._audio_q.get_nowait()
            except queue.Empty:
                return


def _log(msg: str):
    # 認識結果 (stdout) と区別するためログは stderr へ
    print(msg, file=sys.stderr, flush=True)


def add_listener_args(p: argparse.ArgumentParser):
    g = p.add_argument_group("音声認識")
    g.add_argument("--model", default="small", help="Whisper モデル (tiny/base/small/medium/large-v3)")
    g.add_argument("--device", default="auto", help="推論デバイス (auto/cpu/cuda)")
    g.add_argument("--compute-type", default="int8", help="int8 / float16 / float32 など")
    g.add_argument("--language", default="ja")
    g.add_argument("--input-device", default=None, help="入力デバイス番号または名前")
    g.add_argument("--vad", type=int, default=2, choices=[0, 1, 2, 3], help="VAD の厳しさ")
    g.add_argument("--silence-ms", type=int, default=700, help="発話終了とみなす無音長")
    g.add_argument("--follow-up", type=float, default=5.0, help="「G1」単独発話後の待ち受け秒数")
    g.add_argument("--min-rms", type=float, default=0.01, help="これより小さい音量の発話は無視 (0〜1)")
    g.add_argument("-v", "--verbose", action="store_true", help="無視した発話も表示")
    g.add_argument("--list-devices", action="store_true", help="オーディオデバイス一覧を表示して終了")


def listener_from_args(args, on_command: Callable[[str], None]) -> WakeWordListener:
    return WakeWordListener(
        on_command=on_command,
        model_size=args.model,
        device=args.device,
        compute_type=args.compute_type,
        language=args.language,
        input_device=_device(args.input_device),
        vad_aggressiveness=args.vad,
        silence_ms=args.silence_ms,
        follow_up_s=args.follow_up,
        min_rms=args.min_rms,
        verbose=args.verbose,
    )


def _device(d):
    return int(d) if d is not None and d.isdigit() else d


def main():
    p = argparse.ArgumentParser(description="G1 ウェイクワード付き Whisper 音声認識")
    add_listener_args(p)
    p.add_argument("--json", action="store_true", help="結果を JSON Lines で出力")
    args = p.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    def on_command(text: str):
        if args.json:
            print(json.dumps({"time": time.time(), "text": text}, ensure_ascii=False), flush=True)
        else:
            print(text, flush=True)

    try:
        listener_from_args(args, on_command).run()
    except KeyboardInterrupt:
        _log("終了します")


if __name__ == "__main__":
    main()
