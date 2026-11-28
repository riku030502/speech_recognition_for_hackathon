"""発話を LLM で解析し「ロボットへのコマンド」と「読み上げる返事」を得る．

バックエンド: Ollama（ローカル） / Claude API / OpenAI API
どれも同じ JSON スキーマ {action, target, reply} で構造化出力させる．
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass


@dataclass
class Intent:
    action: str  # config の [[actions]] の name のいずれか
    target: str  # 対象（"A" など）．無ければ ""
    reply: str  # 読み上げる返事


# ----------------------------------------------------------------------
# プロンプトとスキーマ（全バックエンド共通）
# ----------------------------------------------------------------------
def build_system_prompt(actions: list[dict]) -> str:
    action_lines = "\n".join(f"- {a['name']}: {a['description']}" for a in actions)
    return f"""あなたは Unitree 社の人型ロボット「G1」の音声インターフェースです。
人がロボットに話しかけた日本語の発話を解析し、次の 3 項目を JSON で返してください。

action: 発話の意図。次のどれか 1 つ。
{action_lines}

target: 指示の対象（箱のラベルなど）。アルファベットのラベルは大文字 1 文字（例: "A"）にする。
        「エー」「ビー」「シー」のようなカタカナ読みもアルファベットに直す。対象が無ければ空文字 ""。

reply: ロボットが声に出して返す短い返事。日本語の話し言葉で 1〜2 文。
       中国語や英語を混ぜない。絵文字・記号・箇条書きは使わない。

例:
「Aの箱をとって」→ {{"action": "pick", "target": "A", "reply": "わかりました。Aの箱を取りに行きます。"}}
「やっぱりBを先にやって」→ {{"action": "prioritize", "target": "B", "reply": "了解です。先にBをやります。"}}
「Cはもういいや」→ {{"action": "cancel", "target": "C", "reply": "Cは取りやめますね。"}}
「止まって」→ {{"action": "stop", "target": "", "reply": "止まります。"}}
「こんにちは」→ {{"action": "none", "target": "", "reply": "こんにちは。何をしましょうか。"}}"""


def build_schema(actions: list[dict]) -> dict:
    return {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": [a["name"] for a in actions]},
            "target": {"type": "string"},
            "reply": {"type": "string"},
        },
        "required": ["action", "target", "reply"],
        "additionalProperties": False,
    }


_KANA_LETTERS = {
    "エー": "A", "ビー": "B", "シー": "C", "ディー": "D", "デー": "D", "イー": "E",
    "エフ": "F", "ジー": "G", "エイチ": "H", "エッチ": "H", "アイ": "I", "ジェー": "J",
    "ケー": "K", "エル": "L", "エム": "M", "エヌ": "N", "オー": "O", "ピー": "P",
}


def normalize_target(target: str) -> str:
    t = unicodedata.normalize("NFKC", target or "").strip()
    t = re.sub(r"(の)?(箱|はこ|ハコ|ボックス|box)$", "", t, flags=re.IGNORECASE).strip()
    t = _KANA_LETTERS.get(t, t)
    if re.fullmatch(r"[a-zA-Z]", t):
        t = t.upper()
    return t


def parse_intent(raw: str, valid_actions: set[str]) -> Intent:
    """LLM の出力 JSON を Intent に変換（不正な値は安全側に倒す）．"""
    m = re.search(r"\{.*\}", raw, re.DOTALL)  # 前後に余計な文字があっても JSON 部分だけ取り出す
    data = json.loads(m.group(0) if m else raw)
    action = str(data.get("action", "none")).strip().lower()
    if action not in valid_actions:
        action = "none"
    return Intent(action=action, target=normalize_target(str(data.get("target", ""))), reply=str(data.get("reply", "")).strip())


# ----------------------------------------------------------------------
# バックエンド共通部分
# ----------------------------------------------------------------------
class IntentLLM:
    def __init__(self, actions: list[dict], history_turns: int = 5):
        self.actions = actions
        self.valid_actions = {a["name"] for a in actions}
        self.system_prompt = build_system_prompt(actions)
        self.schema = build_schema(actions)
        self.history_turns = history_turns
        self.history: list[dict] = []

    def _complete(self, messages: list[dict]) -> str:
        """messages（user/assistant の交互）を受け取り，JSON 文字列を返す．"""
        raise NotImplementedError

    def warmup(self):
        pass

    def close(self):
        pass

    def interpret(self, text: str) -> Intent:
        messages = self.history[-2 * self.history_turns :] if self.history_turns > 0 else []
        messages = messages + [{"role": "user", "content": text}]
        raw = self._complete(messages)
        intent = parse_intent(raw, self.valid_actions)
        if self.history_turns > 0:
            self.history += [
                {"role": "user", "content": text},
                {"role": "assistant", "content": json.dumps(intent.__dict__, ensure_ascii=False)},
            ]
            self.history = self.history[-2 * self.history_turns :]
        return intent


# ----------------------------------------------------------------------
# Ollama（ローカル）
# ----------------------------------------------------------------------
class OllamaLLM(IntentLLM):
    def __init__(self, actions, history_turns=5, model="qwen2.5:3b", host="http://127.0.0.1:11434", auto_start=True):
        super().__init__(actions, history_turns)
        self.model = model
        self.host = host.rstrip("/")
        self._server_proc = None
        if not self._is_up():
            if not auto_start:
                raise RuntimeError(f"Ollama サーバ ({self.host}) に接続できません．`pixi run ollama-serve` で起動してください")
            self._start_server()
        self._ensure_model()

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
        self._server_proc = subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
        self._request("/api/generate", {"model": self.model, "prompt": "", "keep_alive": "30m"})

    def _complete(self, messages):
        res = self._request(
            "/api/chat",
            {
                "model": self.model,
                "messages": [{"role": "system", "content": self.system_prompt}] + messages,
                "stream": False,
                "format": self.schema,  # JSON スキーマで出力を制約
                "keep_alive": "30m",
                "options": {"temperature": 0.2, "num_predict": 200},
            },
        )
        return res["message"]["content"]

    def close(self):
        if self._server_proc is not None:
            self._server_proc.terminate()
            self._server_proc = None


# ----------------------------------------------------------------------
# Claude API
# ----------------------------------------------------------------------
class ClaudeLLM(IntentLLM):
    def __init__(self, actions, history_turns=5, model="claude-opus-5-5", effort="low"):
        super().__init__(actions, history_turns)
        import anthropic

        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
            _log("[claude] ANTHROPIC_API_KEY が未設定です（.env か環境変数で設定してください）")
        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort

    def _complete(self, messages):
        res = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=self.system_prompt,
            messages=messages,
            output_config={
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": self.schema},
            },
            # 安全分類器に断られた場合はサーバ側で別モデルにフォールバック
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if res.stop_reason == "refusal":
            raise RuntimeError("Claude がこのリクエストを拒否しました")
        return next(b.text for b in res.content if b.type == "text")


# ----------------------------------------------------------------------
# OpenAI API（OpenAI 互換サーバも可）
# ----------------------------------------------------------------------
class OpenAILLM(IntentLLM):
    def __init__(self, actions, history_turns=5, model="gpt-4.1-mini", base_url=""):
        super().__init__(actions, history_turns)
        import openai

        if not os.environ.get("OPENAI_API_KEY") and not base_url:
            _log("[openai] OPENAI_API_KEY が未設定です（.env か環境変数で設定してください）")
        self.client = openai.OpenAI(base_url=base_url or None)
        self.model = model

    def _complete(self, messages):
        res = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": self.system_prompt}] + messages,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "g1_command", "strict": True, "schema": self.schema},
            },
        )
        return res.choices[0].message.content


# ----------------------------------------------------------------------
def create_llm(cfg: dict, actions: list[dict]) -> IntentLLM:
    """config.toml の [llm] セクションからバックエンドを生成．"""
    backend = cfg.get("backend", "ollama")
    history = int(cfg.get("history_turns", 5))
    sub = cfg.get(backend, {})
    if backend == "ollama":
        return OllamaLLM(actions, history, model=sub.get("model", "qwen2.5:3b"), host=sub.get("host", "http://127.0.0.1:11434"))
    if backend == "claude":
        return ClaudeLLM(actions, history, model=sub.get("model", "claude-opus-5-5"), effort=sub.get("effort", "low"))
    if backend == "openai":
        return OpenAILLM(actions, history, model=sub.get("model", "gpt-4.1-mini"), base_url=sub.get("base_url", ""))
    raise ValueError(f"未対応の LLM バックエンド: {backend}（ollama / claude / openai）")


def _log(msg: str):
    print(msg, file=sys.stderr, flush=True)
