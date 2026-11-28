"""ローカル LLM (Ollama) との対話．"""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

DEFAULT_SYSTEM_PROMPT = (
    "あなたは Unitree 社の人型ロボット「G1」です。"
    "人から話しかけられた内容に、日本語の話し言葉で 1〜2 文の短い返事をしてください。"
    "必ず日本語だけで答え、中国語や英語を混ぜないでください。"
    "返事はそのまま音声で読み上げられるので、絵文字・記号・箇条書き・マークダウンは使わないでください。"
)


class OllamaChat:
    def __init__(
        self,
        model: str = "qwen2.5:3b",
        host: str = "http://127.0.0.1:11434",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        history_turns: int = 5,
        max_tokens: int = 120,
        auto_start: bool = True,
    ):
        """
        Args:
            history_turns: 会話履歴として保持する往復数（0 で毎回独立）
            max_tokens: 返答の最大トークン数（発話が長くなりすぎないように）
            auto_start: Ollama サーバが起動していなければ `ollama serve` を起動する
        """
        self.model = model
        self.host = host.rstrip("/")
        self.system_prompt = system_prompt
        self.history_turns = history_turns
        self.max_tokens = max_tokens
        self.history: list[dict] = []
        self._server_proc = None

        if not self._is_up():
            if not auto_start:
                raise RuntimeError(f"Ollama サーバ ({self.host}) に接続できません．`pixi run ollama-serve` で起動してください")
            self._start_server()
        self._ensure_model()

    # ------------------------------------------------------------------
    def _request(self, path: str, payload=None, timeout: float = 120.0):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.host + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return json.loads(res.read())

    def _is_up(self) -> bool:
        try:
            self._request("/api/version", timeout=2.0)
            return True
        except (urllib.error.URLError, OSError):
            return False

    def _start_server(self):
        exe = shutil.which("ollama")
        if exe is None:
            raise RuntimeError("ollama コマンドが見つかりません（pixi 環境内で実行してください）")
        _log("Ollama サーバを起動します...")
        self._server_proc = subprocess.Popen(
            [exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=os.environ.copy()
        )
        for _ in range(60):
            if self._is_up():
                return
            time.sleep(0.5)
        raise RuntimeError("Ollama サーバの起動がタイムアウトしました")

    def _ensure_model(self):
        names = {m["name"] for m in self._request("/api/tags").get("models", [])}
        if self.model in names or f"{self.model}:latest" in names:
            return
        _log(f"モデル '{self.model}' をダウンロードします（初回のみ）...")
        subprocess.run([shutil.which("ollama") or "ollama", "pull", self.model], check=True)

    def warmup(self):
        """モデルをメモリに載せておく（初回応答の遅延を減らす）．"""
        self._request("/api/generate", {"model": self.model, "prompt": "", "keep_alive": "30m"})

    # ------------------------------------------------------------------
    def chat(self, text: str) -> str:
        messages = [{"role": "system", "content": self.system_prompt}]
        messages += self.history[-2 * self.history_turns :] if self.history_turns > 0 else []
        messages.append({"role": "user", "content": text})

        res = self._request(
            "/api/chat",
            {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "keep_alive": "30m",
                "options": {"num_predict": self.max_tokens, "temperature": 0.7},
            },
        )
        reply = res["message"]["content"].strip()

        self.history += [{"role": "user", "content": text}, {"role": "assistant", "content": reply}]
        self.history = self.history[-2 * max(self.history_turns, 0) :] if self.history_turns > 0 else []
        return reply

    def close(self):
        if self._server_proc is not None:
            self._server_proc.terminate()
            self._server_proc = None


def _log(msg: str):
    print(msg, file=sys.stderr, flush=True)
