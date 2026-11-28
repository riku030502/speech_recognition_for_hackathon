"""認識したコマンドを JSON で UDP 送信する．

送信する JSON の例:
    {
      "type": "command",
      "id": "5f0c...",           # 一意な ID（重複受信の判定用）
      "seq": 3,                  # 起動してからの通し番号
      "timestamp": 1795850000.12,
      "action": "prioritize",    # config.toml の [[actions]] の name
      "target": "B",             # 対象（無ければ ""）
      "text": "Bを先にやって",    # 認識した発話（「G1」は除く）
      "reply": "了解です。先にBをやります。",
      "source": "speech_recognition"
    }
"""

import json
import socket
import sys
import time
import uuid


class CommandPublisher:
    def __init__(self, targets: list[str], repeat: int = 2):
        """
        Args:
            targets: "host:port" のリスト
            repeat: UDP は取りこぼし得るので同じ信号を repeat 回送る（受信側は id で重複を除く）
        """
        self.addrs = []
        for t in targets:
            host, port = t.rsplit(":", 1)
            self.addrs.append((host, int(port)))
        self.repeat = max(1, repeat)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        self.seq = 0

    def publish(self, action: str, target: str = "", text: str = "", reply: str = "") -> dict:
        self.seq += 1
        msg = {
            "type": "command",
            "id": uuid.uuid4().hex,
            "seq": self.seq,
            "timestamp": time.time(),
            "action": action,
            "target": target,
            "text": text,
            "reply": reply,
            "source": "speech_recognition",
        }
        data = json.dumps(msg, ensure_ascii=False).encode("utf-8")
        for _ in range(self.repeat):
            for addr in self.addrs:
                try:
                    self.sock.sendto(data, addr)
                except OSError as e:
                    print(f"[signal] {addr[0]}:{addr[1]} への送信に失敗: {e}", file=sys.stderr, flush=True)
        return msg
