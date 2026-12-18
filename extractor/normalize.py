"""
extractor/normalize.py
======================
정규표현식으로 찾은 문자열을 비교 가능한 **정규화된 형식**으로 바꿉니다.

    이메일   : 도메인만 소문자로 (로컬 파트는 대소문자를 구분할 수 있으므로 유지)
    전화번호 : 하이픈 구분 통일 형식      +82 10 1234 5678  → 010-1234-5678
    날짜     : ISO 8601 (YYYY-MM-DD)      2024년 3월 5일    → 2024-03-05
    금액     : "통화 정수값" 문자열        1억 2천만원       → KRW 120000000
                                          $1,250.50         → USD 1250.5
    URL      : 스킴/호스트 소문자, 스킴이 없으면 https:// 추가, 끝 문장부호 제거

정규화 함수는 값이 유효하지 않으면 None을 반환합니다(예: 2024-02-30).
정규식은 "모양"만 보고, 의미가 맞는지는 이 단계에서 확인하는 역할 분담입니다.
"""

import datetime

from .patterns import MONEY_TRAILING_NUM, MONEY_UNIT_TOKEN, URL_TRAILING_PUNCT

MONTH_NAMES = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}

BIG_UNITS = {"만": 10**4, "억": 10**8, "조": 10**12}
SMALL_UNITS = {"십": 10, "백": 100, "천": 1000}


def normalize_email(m):
    return f"{m.group('local')}@{m.group('domain').lower()}"


def normalize_phone(m):
    if m.group("rep"):                                   # 대표번호 1588-1234
        return f"{m.group('rep')}-{m.group('rep_last')}"
    area = m.group("area") or "0" + m.group("area_i")    # +82 10 → 010
    mid = m.group("mid")
    # 휴대폰(01x)은 국번이 3~4자리, 서울(02)은 3~4자리, 그 외도 3~4자리이므로
    # 자릿수 자체로 거를 것은 없습니다. 단, 010은 2004년 이후 국번이 항상 4자리입니다.
    if area == "010" and len(mid) != 4:
        return None
    return f"{area}-{mid}-{m.group('last')}"


def _iso_date(y, mo, d):
    try:
        return datetime.date(int(y), int(mo), int(d)).isoformat()
    except ValueError:                                   # 2월 30일, 13월 같은 잘못된 날짜
        return None


def normalize_date(m):
    if m.group("y1"):
        y = m.group("y1")
        if len(y) == 2:                                  # 24년 → 2024년 (두 자리 연도는 2000년대로 가정)
            y = "20" + y
        return _iso_date(y, m.group("m1"), m.group("d1"))
    if m.group("y2"):
        return _iso_date(m.group("y2"), m.group("m2"), m.group("d2"))
    if m.group("y3"):
        return _iso_date(m.group("y3"), MONTH_NAMES[m.group("mon3")[:3].lower()], m.group("d3"))
    return _iso_date(m.group("y4"), MONTH_NAMES[m.group("mon4")[:3].lower()], m.group("d4"))


def _to_number(s):
    s = s.replace(",", "")
    return float(s) if "." in s else int(s)


def parse_korean_amount(text):
    """'1억 2천만', '3만 5000', '천' 같은 한글 단위 표기를 정수로 바꿉니다.

    큰 단위(만/억/조)가 나올 때마다 그때까지 모은 작은 단위(십/백/천) 값을 곱해
    합계에 더합니다.
        1억 2천만  →  1 × 10^8  +  (2 × 1000) × 10^4  =  120,000,000
        3만 5000   →  3 × 10^4  +  5000                =  35,000
        천만       →  (1 × 1000) × 10^4               =  10,000,000
    """
    total, small = 0, 0
    last_end = 0
    for t in MONEY_UNIT_TOKEN.finditer(text):
        num = _to_number(t.group("num")) if t.group("num") else None
        unit = t.group("unit")
        if unit in SMALL_UNITS:
            small += (num if num is not None else 1) * SMALL_UNITS[unit]
        else:
            if num is None and small == 0:               # '만원'처럼 숫자 없이 큰 단위만 → 1만
                num = 1
            total += (small + (num or 0)) * BIG_UNITS[unit]
            small = 0
        last_end = t.end()
    rest = MONEY_TRAILING_NUM.search(text[last_end:])    # 마지막 단위 뒤의 숫자 (3만 5000원의 5000)
    if rest:
        small += _to_number(rest.group("num"))
    return int(round(total + small))


def normalize_money(m):
    if m.group("kor"):
        return f"KRW {parse_korean_amount(m.group('kor'))}"
    krw = m.group("krw") or m.group("krw_sym")
    if krw:
        return f"KRW {int(round(_to_number(krw)))}"
    usd = _to_number(m.group("usd") or m.group("usd_code") or m.group("usd_kor"))
    # 달러는 센트 단위가 흔하므로 정수가 아니면 소수 그대로 둡니다 (1250.50 → 1250.5)
    return f"USD {int(usd) if float(usd).is_integer() else usd}"


def strip_url(raw):
    """URL 끝의 문장부호와 짝이 맞지 않는 닫는 괄호를 제거합니다."""
    while raw:
        if raw[-1] in URL_TRAILING_PUNCT:
            raw = raw[:-1]
        elif raw[-1] == ")" and raw.count(")") > raw.count("("):
            raw = raw[:-1]
        else:
            break
    return raw


def normalize_url(raw_stripped, m):
    scheme = (m.group("scheme") or "https").lower()
    host = m.group("host").lower()
    prefix_len = len(m.group("scheme")) + 3 if m.group("scheme") else 0
    rest = raw_stripped[prefix_len + len(m.group("host")):]
    return f"{scheme}://{host}{rest}"
