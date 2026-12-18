"""
sentiment/aspect.py
===================
[보너스 3] Aspect 기반 감성 분석입니다.

"음식은 맛있는데 가격이 비싸요"처럼 한 문장에 여러 대상(aspect)에 대한 상반된 평가가
있으면, 문장 전체 점수 하나로는 표현할 수 없습니다 (합산하면 0에 가까워짐).
그래서 문장을 절 단위로 나누고, 각 절에 등장한 대상 단어에 그 절의 감성 점수를 붙입니다.

    1. 절 분리  : 문장부호, '하지만/그런데', 어미 '-는데/-지만/-고/-며/-면서'
    2. 대상 탐지: 각 절에서 ASPECTS 사전의 단어로 시작하는 어절을 찾음
    3. 절 점수  : SentimentAnalyzer로 그 절만 분석
    4. 결과     : {대상: 점수}. 같은 대상이 여러 절에 나오면 점수를 더함

한계: 대상 단어가 생략되거나("비싸요"만 있음) 한 절에 대상이 둘이면 둘 다 같은 점수를 받습니다.
"""

import re

from .analyzer import SentimentAnalyzer

ASPECTS = {
    "스토리": ["스토리", "내용", "줄거리", "전개", "결말", "각본", "시나리오", "개연성", "반전"],
    "연기": ["연기", "배우", "캐스팅", "주연", "조연", "주인공"],
    "연출": ["연출", "감독", "편집"],
    "영상·음악": ["영상", "화면", "cg", "음악", "ost", "사운드", "액션"],
    "음식": ["음식", "맛", "요리", "메뉴"],
    "가격": ["가격", "값", "비용", "가성비"],
    "배송": ["배송", "택배", "포장"],
    "서비스": ["서비스", "직원", "응대", "사장"],
}
CLAUSE_SPLIT = re.compile(r"[.,!?;…]+|\s(?:하지만|그러나|그런데|근데|그리고)\s")
CLAUSE_ENDINGS = ("는데", "은데", "지만", "고", "며", "면서")


def split_clauses(text):
    clauses = []
    for chunk in CLAUSE_SPLIT.split(text):
        cur = []
        for word in chunk.split():
            cur.append(word)
            if word.endswith(CLAUSE_ENDINGS) and len(word) > 1:
                clauses.append(" ".join(cur))
                cur = []
        if cur:
            clauses.append(" ".join(cur))
    return clauses


def find_aspects(clause):
    found = []
    for word in clause.lower().split():
        for aspect, keys in ASPECTS.items():
            if any(word.startswith(k) for k in keys) and aspect not in found:
                found.append(aspect)
    return found


def analyze_aspects(text, analyzer=None):
    """[(절, [대상...], 절 점수), ...]와 {대상: 점수}를 반환합니다."""
    analyzer = analyzer or SentimentAnalyzer()
    rows, summary = [], {}
    for clause in split_clauses(text):
        aspects = find_aspects(clause)
        s = analyzer.analyze(clause).score
        rows.append((clause, aspects, s))
        for a in aspects:
            summary[a] = summary.get(a, 0) + s
    return rows, summary


def format_aspects(text, analyzer=None):
    rows, summary = analyze_aspects(text, analyzer)
    lines = ["=== Aspect 기반 감성 분석 ===", f'문장: "{text}"', ""]
    for clause, aspects, s in rows:
        lines.append(f"  절 \"{clause}\" → 대상 {aspects or '(없음)'}, 점수 {s:+.2f}")
    lines.append("")
    if not summary:
        lines.append("결과: 대상 단어를 찾지 못함")
    for a, s in summary.items():
        label = "긍정" if s > 0 else "부정" if s < 0 else "중립"
        lines.append(f"- {a}: {label} ({s:+.2f})")
    return "\n".join(lines)
