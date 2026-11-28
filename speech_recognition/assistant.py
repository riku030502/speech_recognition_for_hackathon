"""「G1，〜」の発話を認識 → LLM でコマンド解析 → コマンド信号を UDP 送信 → 返事を VOICEVOX で発話．

使い方:
    pixi run assistant                          # config.toml の設定で起動
    pixi run assistant --llm claude             # LLM を Claude API に切り替え
    pixi run assistant --llm openai --llm-model gpt-4.1
    pixi run assistant --speaker g1             # G1 実機のスピーカーで返事
    pixi run assistant --config my_config.toml  # 別の設定ファイル
"""

import argparse
import ipaddress
import json
import re
import subprocess
import sys
import time
import unicodedata

import sounddevice as sd

from .config import load_config
from .listener import _device, add_listener_args, listener_from_args
from .llm import Intent, create_llm
from .publisher import CommandPublisher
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
    """未指定なら G1 のネットワーク (192.168.123.x) にいるインターフェースを自動選択．"""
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


def is_stop_word(text: str, stop_words: list[str]) -> bool:
    t = unicodedata.normalize("NFKC", text).strip()
    t = re.sub(r"^[\s、。,.!?！？]+", "", t)
    return any(t.startswith(w) for w in stop_words)


def main():
    p = argparse.ArgumentParser(description="G1 音声コマンド（Whisper → LLM → UDP 信号 + VOICEVOX）")
    add_listener_args(p)
    g = p.add_argument_group("設定（未指定なら config.toml の値）")
    g.add_argument("--config", default=None, help="設定ファイル（既定: リポジトリ直下の config.toml）")
    g.add_argument("--llm", choices=["ollama", "claude", "openai"], help="LLM バックエンド")
    g.add_argument("--llm-model", help="LLM のモデル名")
    g.add_argument("--speaker", choices=["pc", "g1"], help="返事を再生するスピーカー")
    g.add_argument("-i", "--interface", help="G1 のネットワークインターフェース（省略時は 192.168.123.x を自動選択）")
    g.add_argument("--voice", type=int, help="VOICEVOX の話者 ID")
    g.add_argument("--output-device", default=None, help="PC の出力デバイス番号または名前")
    g.add_argument("--voicevox-dir", default=None, help="voicevox_core ディレクトリ（既定: $VOICEVOX_CORE_DIR）")
    g.add_argument("--no-signal", action="store_true", help="コマンド信号を送信しない")
    g.add_argument("--mute", action="store_true", help="返事を発話しない（信号送信のみ）")
    g.add_argument("--json", action="store_true", help="送信した信号を stdout にも JSON Lines で出力")
    args = p.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    # --- 設定の読み込み（CLI 引数で上書き） -------------------------------
    cfg = load_config(args.config)
    llm_cfg, tts_cfg, sig_cfg = cfg.get("llm", {}), cfg.get("tts", {}), cfg.get("signal", {})
    actions = cfg.get("actions", [])
    if args.llm:
        llm_cfg["backend"] = args.llm
    if args.llm_model:
        llm_cfg.setdefault(llm_cfg.get("backend", "ollama"), {})["model"] = args.llm_model
    speaker_kind = args.speaker or tts_cfg.get("speaker", "pc")
    stop_words = sig_cfg.get("stop_words", [])

    # --- 初期化 ---------------------------------------------------------
    publisher = None
    if sig_cfg.get("enabled", True) and not args.no_signal:
        publisher = CommandPublisher(sig_cfg.get("targets", ["127.0.0.1:50555"]))
        log(f"コマンド信号の送信先: {', '.join(sig_cfg.get('targets', []))}")

    tts = speaker = None
    if not args.mute:
        log("VOICEVOX を初期化中...")
        tts = VoicevoxTTS(
            args.voicevox_dir,
            speaker_id=args.voice if args.voice is not None else tts_cfg.get("voice", 3),
            vvm=tts_cfg.get("vvm", "0.vvm"),
            speed=tts_cfg.get("speed", 1.0),
        )
        if speaker_kind == "g1":
            iface = resolve_interface(args.interface or tts_cfg.get("interface") or None)
            log(f"G1 ({iface}) に接続中...")
            vol = tts_cfg.get("g1_volume", -1)
            speaker = G1Speaker(iface, volume=vol if vol >= 0 else None)
        else:
            speaker = PcSpeaker(_device(args.output_device))

    backend = llm_cfg.get("backend", "ollama")
    log(f"LLM: {backend} ({llm_cfg.get(backend, {}).get('model', '')}) を準備中...")
    llm = create_llm(llm_cfg, actions)
    llm.warmup()

    def say(text: str):
        if speaker is None or not text:
            return
        try:
            pcm, sr = tts.synthesize(clean_for_speech(text))
            speaker.play(pcm, sr)
        except Exception as e:
            log(f"[tts] エラー: {e}")

    def emit(text: str, intent: Intent):
        if publisher is None or (intent.action == "none" and not sig_cfg.get("send_none", False)):
            return
        msg = publisher.publish(intent.action, intent.target, text, intent.reply)
        log(f"[signal] #{msg['seq']} action={intent.action} target={intent.target!r}")
        if args.json:
            print(json.dumps(msg, ensure_ascii=False), flush=True)

    # --- 1 回分の処理 -----------------------------------------------------
    def on_command(text: str):
        log(f"[you] {text}")

        # 停止は LLM を待たずに即座に送る
        if is_stop_word(text, stop_words):
            intent = Intent("stop", "", "止まります。")
            emit(text, intent)
            say(intent.reply)
            return

        t0 = time.monotonic()
        try:
            intent = llm.interpret(text)
        except Exception as e:  # LLM が使えなくても認識は続ける
            log(f"[llm] エラー: {e}")
            say("ごめんなさい、うまく聞き取れませんでした。")
            return
        log(f"[llm] action={intent.action} target={intent.target!r} ({time.monotonic() - t0:.1f}s)")
        log(f"[G1]  {intent.reply}")

        emit(text, intent)  # 発話より先に信号を送る（ロボット側をすぐ動かせるように）
        say(intent.reply)

    listener = listener_from_args(args, on_command)
    try:
        listener.run()
    except KeyboardInterrupt:
        log("終了します")
    finally:
        llm.close()


if __name__ == "__main__":
    main()
