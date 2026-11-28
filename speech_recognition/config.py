"""config.toml と .env の読み込み．"""

import os
from pathlib import Path

import tomli

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config.toml"


def load_dotenv(path: Path = REPO_ROOT / ".env"):
    """KEY=VALUE 形式の .env を読み込む（既に設定済みの環境変数は上書きしない）．"""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key, value)


def load_config(path: str | Path | None = None) -> dict:
    load_dotenv()
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "rb") as f:
        return tomli.load(f)
