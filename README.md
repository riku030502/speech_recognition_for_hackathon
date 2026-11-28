# speech_recognition

PC のマイク音声を [faster-whisper](https://github.com/SYSTRAN/faster-whisper)（Whisper の高速実装）で認識し，
**「G1，〜」と話しかけられたときだけ「〜」の部分をテキストとして出力** します．
「G1」で始まらない発話はすべて無視します．

さらに `pixi run assistant` では，認識したテキストを **ローカル LLM（Ollama）** に送り，
返答を **VOICEVOX** で合成して **この PC または G1 実機のスピーカー** から発話します．

```
マイク → Whisper → 「G1，〜」判定 → Ollama (qwen2.5:3b) → VOICEVOX → PC / G1 スピーカー
```

```
「G1、前に進んで」      → 前に進んで
「G1」（間）「右を向いて」 → 右を向いて   ※「G1」だけ言った後 5 秒以内の発話をコマンドとして扱う
「今日はいい天気だね」    → （無視）
```

## セットアップ

```bash
# Linux ではシステムの PortAudio を使用します（PulseAudio / PipeWire 経由でマイクを取得）
sudo apt install libportaudio2

cd speech_recognition
pixi install
pixi run pull-model   # LLM (qwen2.5:3b, 約 2GB) のダウンロード
```

- 初回起動時に Whisper モデル（`small` で約 500MB）が自動でダウンロードされます．
- VOICEVOX core（モデル・辞書・onnxruntime）は `~/voice_ws/src/voicevox_ros2/voicevox_core` を使います．
  別の場所にある場合は `pixi.toml` の `VOICEVOX_CORE_DIR` か `--voicevox-dir` で指定してください．
  （入手方法は [voicevox_core のリリース](https://github.com/VOICEVOX/voicevox_core/releases) の `download-linux-x64` を参照）

## 音声対話（assistant）

```bash
pixi run assistant                                # 返答をこの PC のスピーカーで再生
pixi run assistant --speaker g1 -i eth0           # 返答を G1 実機のスピーカーで再生
pixi run assistant --llm-model gemma3:4b          # LLM 変更（事前に `pixi run ollama pull gemma3:4b`）
pixi run assistant --voice 2                      # VOICEVOX の話者変更（3=ずんだもん, 2=四国めたん, 8=春日部つむぎ）
pixi run assistant --system-prompt "あなたは..."   # キャラクター設定の変更
```

- Ollama サーバが起動していなければ自動で `ollama serve` を起動します（手動なら `pixi run ollama-serve`）．
- 直近 5 往復の会話履歴を LLM に渡します（`--history 0` で毎回独立）．
- 返答を再生している間のマイク音声は捨てるので，自分の返答を聞き取って反応することはありません．
- `--speaker g1` は VOICEVOX の音声を 16kHz に変換し，`unitree_sdk2py` の `AudioClient.PlayStream` で G1 に送ります
  （G1 標準の `TtsMaker` は日本語非対応のため）．

## 音声認識のみ（listen）

```bash
pixi run listen                 # 起動（認識結果は stdout，ログは stderr）
pixi run listen -v              # 無視した発話・VAD 区間も表示（調整用）
pixi run listen --model medium  # 精度重視（CPU だと遅くなります）
pixi run listen --json          # {"time": ..., "text": "..."} の JSON Lines で出力
pixi run list-devices           # 入力デバイス一覧
pixi run listen --input-device 6
pixi run test                   # ウェイクワード判定のユニットテスト
```

音声認識の主なオプション（`assistant` でも共通）

| オプション | 既定値 | 説明 |
|---|---|---|
| `--model` | `small` | `tiny` / `base` / `small` / `medium` / `large-v3` |
| `--device` | `auto` | `cpu` / `cuda` |
| `--vad` | `2` | webrtcvad の厳しさ（0〜3，大きいほど雑音に強い） |
| `--silence-ms` | `700` | この長さ無音が続いたら発話終了 |
| `--follow-up` | `5.0` | 「G1」単独発話後の待ち受け秒数 |
| `--min-rms` | `0.01` | これより小さい音量の発話は認識しない |

## 他のプログラムから使う

```python
from speech_recognition.listener import WakeWordListener

def on_command(text: str):
    print("コマンド:", text)   # ここで G1 の TTS / 歩行などを呼び出す

WakeWordListener(on_command=on_command).run()
```

パイプでつなぐ場合（stdout には認識したコマンドのみが 1 行ずつ出力されます）

```bash
pixi run listen | while read -r cmd; do echo "got: $cmd"; done
```

## 仕組み

1. マイクから 16kHz モノラルで取得し，80Hz ハイパスフィルタで DC 成分を除去
2. webrtcvad で発話区間を切り出し
3. faster-whisper（`hotwords="G1"`）で書き起こし．低信頼度区間や定型の幻聴（「ご視聴ありがとうございました」など）は除外
4. 先頭が「G1」かどうかを判定（`G1` / `Ｇ１` / `G-1` / `ジーワン` / `Gワン` などの表記ゆれに対応，`speech_recognition/wake_word.py`）
5. （assistant）Ollama で返答生成（`llm.py`）→ VOICEVOX で合成・再生（`tts.py`）

| ファイル | 内容 |
|---|---|
| `speech_recognition/listener.py` | マイク入力・VAD・Whisper・ウェイクワード処理 |
| `speech_recognition/wake_word.py` | 「G1」判定とコマンド抽出 |
| `speech_recognition/llm.py` | Ollama との対話（履歴管理・サーバ自動起動） |
| `speech_recognition/tts.py` | VOICEVOX 合成，PC / G1 スピーカー再生 |
| `speech_recognition/assistant.py` | 上記をつないだ音声対話 |
