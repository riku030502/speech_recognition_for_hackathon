# speech_recognition

PC のマイク音声を [faster-whisper](https://github.com/SYSTRAN/faster-whisper)（Whisper の高速実装）で認識し，
**「G1，〜」と話しかけられたときだけ「〜」の部分をテキストとして出力** します．
「G1」で始まらない発話はすべて無視します．

さらに `pixi run assistant` では，認識した指示を **LLM（Ollama / Claude API / OpenAI API）** で解析し，
**コマンド信号（JSON）を UDP で送信**したうえで，返事を **VOICEVOX** で発話します．

```
マイク → Whisper → 「G1，〜」判定 → LLM で解析 ─┬→ UDP でコマンド信号を送信（受信側でロボットを動かす）
                                                └→ VOICEVOX で返事を発話（PC / G1 スピーカー）
```

| 発話 | action | target | 返事の例 |
|---|---|---|---|
| G1、Aの箱をとって | `pick` | `A` | わかりました。Aの箱を取りに行きます。 |
| G1、やっぱりBを先にやって | `prioritize` | `B` | 了解です。先にBをやります。 |
| G1、Aはもういいや | `cancel` | `A` | Aは取りやめますね。 |
| G1、止まって | `stop` | | 止まります。（LLM を通さず即送信） |
| G1、続けて | `resume` | | 了解です。続けます。 |
| G1、こんにちは | `none` | | こんにちは。何をしましょうか。（信号は送らない） |

## セットアップ

```bash
# Linux ではシステムの PortAudio を使用します（PulseAudio / PipeWire 経由でマイクを取得）
sudo apt install libportaudio2

cd speech_recognition
pixi install
pixi run pull-model   # ローカル LLM (qwen2.5:3b, 約 2GB) のダウンロード（ollama を使う場合）
```

- 初回起動時に Whisper モデル（`small` で約 500MB）が自動でダウンロードされます．
- VOICEVOX core（モデル・辞書・onnxruntime）は `~/voice_ws/src/voicevox_ros2/voicevox_core` を使います．
  別の場所にある場合は `pixi.toml` の `VOICEVOX_CORE_DIR` か `--voicevox-dir` で指定してください．
  （入手方法は [voicevox_core のリリース](https://github.com/VOICEVOX/voicevox_core/releases) の `download-linux-x64` を参照）

## 音声コマンド（assistant）

```bash
pixi run assistant                  # config.toml の設定で起動
pixi run assistant --speaker g1     # 返事を G1 のスピーカーで（インターフェースは自動検出）
pixi run assistant --llm claude     # LLM を一時的に切り替え（ollama / claude / openai）
pixi run assistant --mute           # 発話せず信号送信のみ
pixi run receive                    # 別ターミナルで受信例を起動（動作確認用）
```

設定はすべて **`config.toml`** にまとまっています．

### LLM の切り替え

`config.toml` の `[llm] backend` を書き換えるだけです．

| backend | 必要なもの | 目安の応答時間 |
|---|---|---|
| `ollama`（既定） | なし（ローカル・オフライン）．`pixi run pull-model` | 約 2 秒（qwen2.5:3b, CPU） |
| `claude` | `ANTHROPIC_API_KEY` | ネットワーク次第 |
| `openai` | `OPENAI_API_KEY`（`base_url` で LM Studio / vLLM 等の OpenAI 互換サーバも可） | ネットワーク次第 |

API キーは `.env.example` を `.env` にコピーして書き込みます（`.env` は git に含まれません）．

```bash
cp .env.example .env
```

どのバックエンドも JSON スキーマで出力を制約しているので，`action` は必ず `[[actions]]` のいずれかになります．

### コマンド信号

`[signal] targets` に書いた宛先（既定 `127.0.0.1:50555`）へ UDP で JSON を送ります．
別 PC で受ける場合はその PC の IP を書いてください（複数可）．

```json
{"type": "command", "id": "5f0c…", "seq": 3, "timestamp": 1795850000.12,
 "action": "prioritize", "target": "B", "text": "Bを先にやって",
 "reply": "了解です。先にBをやります。", "source": "speech_recognition"}
```

- 信号は **返事の発話より先に** 送ります．
- 「止まって」「ストップ」などの `stop_words` は LLM を通さずに即座に `stop` を送ります．
- UDP の取りこぼし対策で同じ信号を 2 回送ります．受信側は `id` で重複を除いてください．
- 受信側の実装例は `examples/receiver.py` です（標準ライブラリのみ，ROS2 ノード等にもそのまま組み込めます）．
- コマンドの種類は `config.toml` の `[[actions]]` を追加・編集するだけで変えられます（LLM の判定も追従します）．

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
5. （assistant）LLM で {action, target, reply} に解析（`llm.py`）→ UDP で信号送信（`publisher.py`）→ VOICEVOX で返事を再生（`tts.py`）

| ファイル | 内容 |
|---|---|
| `speech_recognition/listener.py` | マイク入力・VAD・Whisper・ウェイクワード処理 |
| `speech_recognition/wake_word.py` | 「G1」判定とコマンド抽出 |
| `config.toml` | LLM・信号・発話の設定 |
| `speech_recognition/llm.py` | LLM（Ollama / Claude / OpenAI）で発話を {action, target, reply} に解析 |
| `speech_recognition/publisher.py` | コマンド信号の UDP 送信 |
| `examples/receiver.py` | コマンド信号の受信例 |
| `speech_recognition/tts.py` | VOICEVOX 合成，PC / G1 スピーカー再生 |
| `speech_recognition/assistant.py` | 上記をつないだ音声コマンド |
