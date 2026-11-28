"""コマンド信号の受信例（このファイルを受信側プログラムにコピーして使ってください）．

    pixi run receive                 # 0.0.0.0:50555 で待ち受け
    python examples/receiver.py --port 50555

標準ライブラリのみで動くので，pixi 環境外の Python（ROS2 ノードなど）でもそのまま使えます．
"""

import argparse
import json
import socket


def handle(cmd: dict):
    """ここにロボット側の処理を書く．"""
    action, target = cmd["action"], cmd["target"]
    if action == "pick":
        print(f"→ {target} の箱を取りに行く")
    elif action == "prioritize":
        print(f"→ 今の作業を中断して {target} を先にやる")
    elif action == "cancel":
        print(f"→ {target or '今の作業'} を取りやめる")
    elif action == "stop":
        print("→ 即停止")
    elif action == "resume":
        print("→ 作業を再開")
    else:
        print(f"→ 未対応の action: {action}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=50555)
    args = p.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.host, args.port))
    print(f"{args.host}:{args.port} で待ち受け中...")

    seen: list[str] = []  # 送信側は同じ信号を複数回送るので id で重複を除く
    while True:
        data, addr = sock.recvfrom(65535)
        cmd = json.loads(data.decode("utf-8"))
        if cmd.get("type") != "command" or cmd["id"] in seen:
            continue
        seen = (seen + [cmd["id"]])[-100:]
        print(f"[{addr[0]}] #{cmd['seq']} action={cmd['action']} target={cmd['target']!r} text={cmd['text']!r}")
        handle(cmd)


if __name__ == "__main__":
    main()
