"""ウェイクワード「G1」の検出と，その後に続くコマンド文の抽出．

Whisper は「G1」を "G1" / "Ｇ１" / "G-1" / "ジーワン" / "じーわん" / "Gワン" など
様々な表記で書き起こすため，表記ゆれを吸収する正規表現で判定する．
"""

import re
import unicodedata
from typing import Optional

# 先頭に付きがちなフィラー・呼びかけ（あってもなくてもよい）
_FILLER = r"(?:えー|えっと|あの|ねえ|ねぇ|おい|ヘイ|hey|ok|okay)?"
# 区切り記号・空白
_SEP = r"[\s、。,.!?！？・ー〜~\-]*"
# 「G」の表記ゆれ
_G = r"(?:g|ジー|じー|ジ|じ|爺)"
# 「1」の表記ゆれ
_ONE = r"(?:1|one|ワン|わん|1号)"

_WAKE_RE = re.compile(
    rf"^{_SEP}{_FILLER}{_SEP}{_G}{_SEP}{_ONE}(?P<rest>.*)$",
    re.IGNORECASE | re.DOTALL,
)


def _normalize(text: str) -> str:
    # 全角英数字→半角（Ｇ１→G1）など
    return unicodedata.normalize("NFKC", text).strip()


def extract_command(text: str) -> Optional[str]:
    """発話が「G1」で始まっていれば，その後ろの文を返す．

    Returns:
        None: ウェイクワードが無い（＝無視すべき発話）
        "":   ウェイクワードのみ（「G1」とだけ言った）
        str:  ウェイクワードに続くコマンド文
    """
    m = _WAKE_RE.match(_normalize(text))
    if m is None:
        return None
    rest = m.group("rest")
    # 先頭の区切り記号を除去（「G1、前に進んで」→「前に進んで」）
    rest = re.sub(rf"^{_SEP}", "", rest)
    return rest.strip()
