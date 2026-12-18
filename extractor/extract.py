"""
extractor/extract.py
====================
패턴 5종을 텍스트에 적용하고, 찾은 결과를 정규화하여 돌려줍니다.

겹침(overlap) 처리
------------------
여러 패턴이 같은 위치를 동시에 매칭할 수 있습니다.
    https://a.com/?tel=01012345678  → URL 안의 숫자가 전화번호로도 매칭됨
    user@www.site.com               → 이메일의 도메인이 URL로도 매칭될 수 있음
그래서 우선순위(URL → 이메일 → 날짜 → 전화번호 → 금액) 순서로 적용하고,
이미 다른 패턴이 차지한 구간과 겹치는 매칭은 버립니다.
"""

from dataclasses import dataclass

from . import normalize as N
from .patterns import PATTERNS

PRIORITY = ["url", "email", "date", "phone", "money"]
KIND_KO = {"email": "이메일", "phone": "전화", "date": "날짜", "money": "금액", "url": "URL"}


@dataclass
class Entity:
    kind: str        # email / phone / date / money / url
    text: str        # 원문에서 매칭된 문자열
    value: str       # 정규화된 값
    start: int
    end: int


def _normalize(kind, m):
    """(정규화 값, 원문 문자열, 끝 위치)를 반환합니다. 유효하지 않으면 값이 None."""
    raw, end = m.group(0), m.end()
    if kind == "url":
        raw = N.strip_url(raw)
        end = m.start() + len(raw)
        return N.normalize_url(raw, m), raw, end
    func = {"email": N.normalize_email, "phone": N.normalize_phone,
            "date": N.normalize_date, "money": N.normalize_money}[kind]
    return func(m), raw.strip(), end


def extract(text, kinds=None):
    """텍스트에서 엔티티를 추출하여 원문 등장 순서대로 정렬한 리스트를 반환합니다."""
    kinds = kinds or PRIORITY
    taken = []                                   # 이미 차지한 (start, end) 구간
    found = []
    for kind in PRIORITY:
        if kind not in kinds:
            continue
        for m in PATTERNS[kind].finditer(text):
            value, raw, end = _normalize(kind, m)
            if value is None:
                continue
            start = m.start()
            if any(start < e and s < end for s, e in taken):
                continue
            taken.append((start, end))
            found.append(Entity(kind, raw, value, start, end))
    return sorted(found, key=lambda e: e.start)


def extract_dict(text, kinds=None):
    """{종류: [정규화 값, ...]} 형태로 반환합니다 (평가 스크립트에서 사용)."""
    out = {k: [] for k in (kinds or PRIORITY)}
    for e in extract(text, kinds):
        out[e.kind].append(e.value)
    return out


def format_result(text):
    """main.py 출력용 문자열."""
    lines = ["=== 정보 추출 결과 ===", f'입력: "{text}"', "", "추출 결과:"]
    entities = extract(text)
    if not entities:
        lines.append("- (추출된 정보 없음)")
    for e in entities:
        note = "" if e.text == e.value else f"   ← '{e.text}' (정규화)"
        lines.append(f"- {KIND_KO[e.kind]}: {e.value}{note}")
    return "\n".join(lines)
