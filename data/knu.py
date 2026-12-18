"""
data/knu.py
===========
KNU 한국어 감성사전을 내려받아 읽습니다.

출처: 군산대학교 KNU 한국어 감성사전 (https://github.com/park1200656/KnuSentiLex)
      SentiWord_info.json, 14,854개 항목, 극성 -2 ~ +2
"""

import json

from ._download import fetch

URL = "https://raw.githubusercontent.com/park1200656/KnuSentiLex/master/data/SentiWord_info.json"


def load_knu():
    """[(단어, 극성 정수), ...]"""
    path = fetch(URL, "SentiWord_info.json")
    with open(path, encoding="utf-8-sig") as f:
        items = json.load(f)
    return [(it["word"].strip(), int(it["polarity"])) for it in items]
