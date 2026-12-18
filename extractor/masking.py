"""
extractor/masking.py
====================
[보너스 1] 개인정보(PII)를 찾아 마스킹합니다.

    주민등록번호  900101-1234567        → 900101-1******     (생년월일·성별만 남김)
    카드번호      1234-5678-9012-3456   → 1234-****-****-3456 (Luhn 체크섬 통과한 것만)
    전화번호      010-1234-5678         → 010-****-5678
    이메일        hong.gildong@a.com    → ho**********@a.com
    주소          서울특별시 강남구 테헤란로 123  → 서울특별시 강남구 ****

주민등록번호·카드번호는 전화번호보다 먼저 처리합니다. 순서를 바꾸면 카드번호
일부가 전화번호로 오인될 수 있기 때문입니다.
"""

import re

from .patterns import EMAIL, PHONE

# 주민등록번호: 생년월일 6자리 + 하이픈(선택) + 성별 코드(1~4) + 6자리
#   (?P<birth>...)의 월(01~12)/일(01~31) 범위를 정규식으로 제한하여 오탐을 줄입니다.
RRN = re.compile(r"""
    (?<!\d)
    (?P<birth>\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01]))   # YYMMDD
    -?
    (?P<gender>[1-4])                                          # 성별/세기 코드
    (?P<rest>\d{6})
    (?!\d)
""", re.VERBOSE)

# 카드번호: 4자리 × 4 묶음, 구분자는 하이픈/공백/없음 (첫 구분자와 같은 것만, 역참조)
CARD = re.compile(r"""
    (?<!\d)
    (?P<g1>\d{4})(?P<sep>[-\s]?)(?P<g2>\d{4})(?P=sep)(?P<g3>\d{4})(?P=sep)(?P<g4>\d{4})
    (?!\d)
""", re.VERBOSE)

# 도로명 주소: 시/도 + 시/군/구 + (읍/면/동 선택) + 도로명(로/길) + 건물번호
ADDRESS = re.compile(r"""
    (?P<head>
        (?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)
        (?:특별시|광역시|특별자치시|특별자치도|도)?           # '서울' 또는 '서울특별시'
        \s+[가-힣]+(?:시|군|구)                              # 강남구, 수원시
        (?:\s+[가-힣]+(?:구|군))?                            # 수원시 영통구 처럼 한 단계 더
    )
    (?P<tail>
        (?:\s+[가-힣]+(?:읍|면|동))?                         # 읍/면/동 (선택)
        \s+[가-힣0-9]+(?:로|길)                              # 도로명: 테헤란로, 세종대로12길
        \s*\d+(?:-\d+)?                                      # 건물번호: 123, 45-6
        (?:\s*,?\s*\d+(?:동|호|층))*                          # 동/호/층 (선택, 여러 개)
    )
""", re.VERBOSE)


def luhn_ok(digits):
    """카드번호 체크섬(Luhn 알고리즘). 임의의 16자리 숫자를 카드번호로 오인하지 않게 합니다."""
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _mask_rrn(m):
    return f"{m.group('birth')}-{m.group('gender')}******"


def _mask_card(m):
    if not luhn_ok(m.group("g1") + m.group("g2") + m.group("g3") + m.group("g4")):
        return None
    sep = m.group("sep") or "-"
    return sep.join([m.group("g1"), "****", "****", m.group("g4")])


def _mask_phone(m):
    raw = m.group(0)
    if m.group("rep"):                       # 대표번호는 개인정보가 아니므로 그대로 둠
        return None
    mid = m.group("mid")
    return raw[:m.start("mid") - m.start()] + "*" * len(mid) + raw[m.end("mid") - m.start():]


def _mask_email(m):
    local = m.group("local")
    keep = 2 if len(local) > 2 else 1
    return local[:keep] + "*" * (len(local) - keep) + "@" + m.group("domain")


def _mask_address(m):
    return m.group("head") + " ****"


MASKERS = [("주민등록번호", RRN, _mask_rrn), ("카드번호", CARD, _mask_card),
           ("전화번호", PHONE, _mask_phone), ("이메일", EMAIL, _mask_email),
           ("주소", ADDRESS, _mask_address)]


def find_pii(text):
    """[(종류, 원문, 마스킹 결과, start, end), ...]. 앞선 종류가 차지한 구간은 건너뜁니다."""
    taken, found = [], []
    for kind, pattern, masker in MASKERS:
        for m in pattern.finditer(text):
            if any(m.start() < e and s < m.end() for s, e in taken):
                continue
            masked = masker(m)
            if masked is None:
                continue
            taken.append((m.start(), m.end()))
            found.append((kind, m.group(0), masked, m.start(), m.end()))
    return sorted(found, key=lambda x: x[3])


def mask_text(text):
    """텍스트 안의 개인정보를 마스킹한 문자열을 반환합니다."""
    out, prev = [], 0
    for _, _, masked, s, e in find_pii(text):
        out.append(text[prev:s])
        out.append(masked)
        prev = e
    out.append(text[prev:])
    return "".join(out)
