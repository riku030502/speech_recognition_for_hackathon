"""「G1，〜」の発話を認識 → ローカル LLM (Ollama) で返答を生成 → VOICEVOX で発話．

使い方:
    pixi run assistant                          # この PC のスピーカーで返答
    pixi run assistant --speaker g1 -i eth0     # G1 実機のスピーカーで返答
    pixi run assistant --llm-model gemma3:4b    # LLM モデル変更
"""

import argparse
import ipaddress
import json
import subprocess
import sys
import time

import sounddevice as sd

from .listener import _device, add_listener_args, listener_from_args
from .llm import DEFAULT_SYSTEM_PROMPT, OllamaChat
from .tts import G1Speaker, PcSpeaker, VoicevoxTTS, clean_for_speech


def log(msg: str):
    print(msg, file=sys.stderr, flush=True)


G1_NETWORK = ipaddress.ip_network("192.168.123.0/24")  # G1 の既定のロボット内ネットワーク


def ipv4_interfaces() -> dict[str, list[str]]:
    """{インターフェース名: [IPv4 アドレス, ...]}"""
    ifaces: dict[str, list[str]] = {}
    out = subprocess.run(["ip", "-o", "-4", "addr", "show"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        cols = line.split()
        ifaces.setdefault(cols[1], []).append(cols[3].split("/")[0])
    return ifaces


def resolve_interface(name: str | None) -> str:
    """-i 未指定なら G1 のネットワーク (192.168.123.x) にいるインターフェースを自動選択．"""
    ifaces = ipv4_interfaces()
    listing = "\n".join(f"    {n}: {', '.join(a)}" for n, a in ifaces.items())
    if name:
        if name not in ifaces:
            raise SystemExit(f"インターフェース '{name}' は存在しないか IPv4 アドレスがありません．利用可能なもの:\n{listing}")
        return name
    found = [n for n, addrs in ifaces.items() if any(ipaddress.ip_address(a) in G1_NETWORK for a in addrs)]
    if not found:
        raise SystemExit(
            f"G1 のネットワーク ({G1_NETWORK}) に接続したインターフェースが見つかりません．"
            f"有線 LAN の接続と IP 設定を確認するか，-i で指定してください．利用可能なもの:\n{listing}"
        )
    return found[0]


def main():
    p = argparse.ArgumentParser(description="G1 音声対話（Whisper → Ollama → VOICEVOX）")
    add_listener_args(p)

    g = p.add_argument_group("LLM (Ollama)")
    g.add_argument("--llm-model", default="qwen2.5:3b", help="Ollama のモデル名")
    g.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    g.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT, help="LLM へのシステムプロンプト")
    g.add_argument("--history", type=int, default=5, help="会話履歴として保持する往復数")
    g.add_argument("--max-tokens", type=int, default=120, help="返答の最大トークン数")

    g = p.add_argument_group("発話")
    g.add_argument("--speaker", choices=["pc", "g1"], default="pc", help="返答を再生するスピーカー")
    g.add_argument("-i", "--interface", help="G1 と接続しているネットワークインターフェース名（省略時は 192.168.123.x のものを自動選択）")
    g.add_argument("--g1-volume", type=int, default=None, help="G1 のスピーカー音量 (0〜100)")
    g.add_argument("--output-device", default=None, help="PC の出力デバイス番号または名前")
    g.add_argument("--voicevox-dir", default=None, help="voicevox_core ディレクトリ（既定: $VOICEVOX_CORE_DIR）")
    g.add_argument("--voice", type=int, default=3, help="VOICEVOX の話者スタイル ID（3=ずんだもん, 2=四国めたん, 8=春日部つむぎ）")
    g.add_argument("--vvm", default="0.vvm", help="話者 ID を含む VOICEVOX モデルファイル")
    g.add_argument("--speed", type=float, default=1.0, help="話速")
    g.add_argument("--json", action="store_true", help="認識結果と返答を JSON Lines で stdout に出力")
    args = p.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return
    if args.speaker == "g1":
        args.interface = resolve_interface(args.interface)

    # --- 初期化 ---------------------------------------------------------
    log("VOICEVOX を初期化中...")
    tts = VoicevoxTTS(args.voicevox_dir, speaker_id=args.voice, vvm=args.vvm, speed=args.speed)
    if args.speaker == "g1":
        log(f"G1 ({args.interface}) に接続中...")
        speaker = G1Speaker(args.interface, volume=args.g1_volume)
    else:
        speaker = PcSpeaker(_device(args.output_device))

    log(f"LLM '{args.llm_model}' を準備中...")
    llm = OllamaChat(
        model=args.llm_model,
        host=args.ollama_host,
        system_prompt=args.system_prompt,
        history_turns=args.history,
        max_tokens=args.max_tokens,
    )
    llm.warmup()

    def say(text: str):
        pcm, sr = tts.synthesize(text)
        speaker.play(pcm, sr)

    # --- 1 回分の対話 -----------------------------------------------------
    def on_command(text: str):
        log(f"[you] {text}")
        t0 = time.monotonic()
        try:
            reply = clean_for_speech(llm.chat(text))
        except Exception as e:  # LLM が落ちていても認識は続ける
            log(f"[llm] エラー: {e}")
            reply = "ごめんなさい、うまく考えられませんでした。"
        t1 = time.monotonic()
        log(f"[G1]  {reply}   (LLM {t1 - t0:.1f}s)")
        if args.json:
            print(json.dumps({"time": time.time(), "text": text, "reply": reply}, ensure_ascii=False), flush=True)
        if reply:
            try:
                say(reply)
            except Exception as e:
                log(f"[tts] エラー: {e}")

    listener = listener_from_args(args, on_command)
    try:
        listener.run()
    except KeyboardInterrupt:
        log("終了します")
    finally:
        llm.close()


if __name__ == "__main__":
    main()
