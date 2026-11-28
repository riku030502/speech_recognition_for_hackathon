"""VOICEVOX による日本語音声合成と，PC / G1 スピーカーでの再生．"""

import io
import os
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np


class VoicevoxTTS:
    def __init__(self, core_dir: str | None = None, speaker_id: int = 3, vvm: str = "0.vvm", speed: float = 1.0):
        """
        Args:
            core_dir: voicevox_core ディレクトリ（models / dict / onnxruntime を含む）．
                      未指定なら環境変数 VOICEVOX_CORE_DIR
            speaker_id: 話者スタイル ID（0.vvm: 2=四国めたん, 3=ずんだもん, 8=春日部つむぎ など）
            vvm: 読み込む音声モデルファイル（speaker_id を含むもの）
        """
        from voicevox_core.blocking import Onnxruntime, OpenJtalk, Synthesizer, VoiceModelFile

        core = Path(core_dir or os.environ.get("VOICEVOX_CORE_DIR", "")).expanduser()
        if not (core / "models").is_dir():
            raise RuntimeError(f"VOICEVOX core が見つかりません: '{core}'（--voicevox-dir か VOICEVOX_CORE_DIR を指定してください）")

        ort = core / "onnxruntime" / "lib" / Onnxruntime.LIB_VERSIONED_FILENAME
        dic = next((core / "dict").glob("open_jtalk_dic_utf_8-*"))
        self.synth = Synthesizer(Onnxruntime.load_once(filename=str(ort)), OpenJtalk(str(dic)))
        with VoiceModelFile.open(str(core / "models" / "vvms" / vvm)) as model:
            self.synth.load_voice_model(model)
        self.speaker_id = speaker_id
        self.speed = speed

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """テキスト → (int16 モノラル波形, サンプリング周波数)"""
        query = self.synth.create_audio_query(text, self.speaker_id)
        query.speed_scale = self.speed
        wav_bytes = self.synth.synthesis(query, self.speaker_id)
        with wave.open(io.BytesIO(wav_bytes)) as w:
            sr = w.getframerate()
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
            if w.getnchannels() > 1:
                pcm = pcm.reshape(-1, w.getnchannels())[:, 0]
        return pcm, sr


def resample(pcm: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return pcm
    n = int(round(len(pcm) * sr_to / sr_from))
    x = np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm.astype(np.float32))
    return np.clip(x, -32768, 32767).astype(np.int16)


class PcSpeaker:
    """この PC のスピーカーで再生（再生終了までブロック）．"""

    def __init__(self, output_device=None):
        self.output_device = output_device

    def play(self, pcm: np.ndarray, sr: int):
        import sounddevice as sd

        # sd.play だと再生終了時に ALSA の underrun が出るため，
        # ブロッキング write ＋末尾に無音を足して最後まで確実に再生する
        pad = np.zeros(int(sr * 0.3), dtype=np.int16)
        with sd.OutputStream(
            samplerate=sr, channels=1, dtype="int16", device=self.output_device, latency="high"
        ) as stream:
            stream.write(np.concatenate([pcm.astype(np.int16), pad]).reshape(-1, 1))


class G1Speaker:
    """G1 実機のスピーカーで再生（16kHz / モノラル / 16bit PCM を PlayStream で送信）．"""

    SR = 16000
    APP_NAME = "speech_recognition"

    def __init__(self, interface: str, volume: int | None = None):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient

        ChannelFactoryInitialize(0, interface)
        self.client = AudioClient()
        self.client.SetTimeout(10.0)
        self.client.Init()
        time.sleep(1.0)  # エンドポイントのディスカバリ待ち
        if volume is not None:
            self.client.SetVolume(volume)

    def play(self, pcm: np.ndarray, sr: int):
        pcm = resample(pcm, sr, self.SR)
        stream_id = str(int(time.time() * 1000))
        chunk = self.SR  # 1 秒ずつ送信
        start = time.monotonic()
        for i in range(0, len(pcm), chunk):
            part = pcm[i : i + chunk]
            ret = self.client.PlayStream(self.APP_NAME, stream_id, part.tobytes())
            code = ret[0] if isinstance(ret, tuple) else ret  # (code, data) が返る
            if code != 0:
                print(f"[G1] PlayStream エラー: {ret}", file=sys.stderr, flush=True)
                break
            # ロボット側のバッファが溢れないよう再生ペースに合わせて送る
            ahead = (i + len(part)) / self.SR - (time.monotonic() - start)
            if ahead > 1.0:
                time.sleep(ahead - 1.0)
        # 再生が終わるまで待つ（マイクが返答音声を拾わないように）
        remain = len(pcm) / self.SR - (time.monotonic() - start)
        if remain > 0:
            time.sleep(remain)
        self.client.PlayStop(self.APP_NAME)


def clean_for_speech(text: str) -> str:
    """LLM 出力から読み上げに不要な記号を取り除く．"""
    text = re.sub(r"[*#`_>\-•・]+", " ", text)
    text = re.sub(r"[\U0001F000-\U0001FFFF☀-➿]", "", text)  # 絵文字
    text = re.sub(r"[GgＧｇ]\s*[1１]", "ジーワン", text)  # 「ジーいち」と読まれないように
    return re.sub(r"\s+", " ", text).strip()
