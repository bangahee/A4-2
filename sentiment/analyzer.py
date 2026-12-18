"""
sentiment/analyzer.py
=====================
감성 사전 기반 감성 분석기입니다. 처리 순서는 다음과 같습니다.

    1. 정규화   : 반복 문자 축약(ㅋㅋㅋㅋ→ㅋㅋ, !!!!→!!), 문장부호 분리, 영어 소문자화
    2. 토큰화   : 어절(띄어쓰기) 단위로 나눈 뒤, 사전과 최장 일치하는 어간을 떼어 냄
                  '맛있지' → [맛있, 지],  '개노잼' → [개, 노잼],  '안좋다' → [안, 좋, 다]
    3. 감성 단어 탐지 : 사전 점수 부여
    4. 부정어   : 감성 단어의 부호를 뒤집음  (+2) × (-1)
                  · 앞 부정 '안/못' → 바로 다음 어절의 감성 단어
                  · 뒤 부정 '않다/없다/아니다/못하다' → 3어절 이내 앞쪽의 가장 가까운 감성 단어
    5. 이중부정 : 한 감성 단어에 부정어가 2개 걸리면 서로 상쇄 (부정 횟수의 홀짝으로 판단)
                  '좋지 않은 건 아니다' → (+2) × (-1) × (-1) = +2
                  '감동하지 않을 수 없다' → (+2) × (-1) × (-1) = +2
                  한계: 부정어 개수만 세므로 무엇을 부정하는지는 모름 (README 4-3 표)
                  · 범위 밖 부정어   '좋지 않다고 말할 수는 없다' → 없다(4어절 뒤) 누락 → -2
                  · 반어적 의문문    '좋지 않은 건 아닌가?' → +2 (실제 의미는 부정)
                  · 대조 구문       '좋지 않은 게 아니라 최악이다' → '아니라'까지 세어 +2로 복원
                  · 강도 손실       '나쁘지 않다' → +2 ('좋다'와 같음, 실제로는 약한 긍정)
    6. 강조어   : 2어절 이내 뒤의 감성 단어 점수에 가중치를 곱함  '정말 좋다' → (+2) × 1.5
    7. 합산     : 모든 감성 단어의 최종 점수를 더함
    8. 판정     : 아래 "판정 정책" 참고

판정 정책 (중립과 혼합을 구분)
------------------------------
점수 0에는 성격이 다른 두 경우가 섞여 있으므로 따로 표시합니다.
    중립 : 감성 단어를 하나도 찾지 못함        "책상 위에 연필이 있습니다"   → 판단 근거 없음
    혼합 : 감성 단어는 있지만 긍정·부정이 상쇄  "음식은 맛있는데 가격이 비싸요" (+2 −2 = 0)
    긍정 / 부정 : 합계의 부호. 긍정·부정 단어가 함께 있으면 Result.mixed = True로 표시
                  ("연기는 좋은데 너무 지루하다" → 부정, 혼합 감성 포함)
혼합은 "판단할 수 없음"이 아니라 "한 점수로 표현할 수 없음"이므로, Aspect 분석
(sentiment/aspect.py, main.py --aspect)으로 대상별 감성을 보는 것이 적절합니다.
이진 분류 평가(predict)에서는 중립과 혼합 모두 neutral_as 값(기본 부정)으로 처리합니다.

절 경계('지만', '는데', '하지만', 문장부호)를 넘어서는 부정어·강조어가 적용되지 않습니다.

(선택) 역접 가중치: use_contrast=True이면 '지만/하지만' 뒤 절의 점수에 ×1.5를 곱합니다.
dev 데이터에서 정확도 변화가 없어(73.8% → 73.8%) 기본값은 꺼 두었습니다.

각 규칙은 생성자 인자로 켜고 끌 수 있어서, 규칙 적용 전후의 성능을 비교할 수 있습니다.
    SentimentAnalyzer(use_negation=False, use_intensifier=False)   # 사전 점수 합산만
"""

import re
from dataclasses import dataclass, field

from .lexicon import (BOUNDARY_ENDINGS, BOUNDARY_WORDS, CONTRAST_ENDINGS, CONTRAST_WEIGHT,
                      CONTRAST_WORDS, DIMINISHERS, INLINE_NEG_PATTERNS,
                      INTENSIFIER_PREFIXES, INTENSIFIERS, NEG_PREFIXES, NPI_ADVERBS,
                      POST_NEGATOR_STARTS, PRE_NEGATORS, Lexicon)

REPEAT = re.compile(r"(\D)\1{2,}")                 # 같은 문자가 3번 이상 반복 (숫자 000은 제외)
PUNCT = re.compile(r"([.,!?;…]+)")                 # 절 경계로 쓰는 문장부호
# 문장부호를 떼어 낼 때, 영문/숫자 사이의 부호(50,000 / a.com / 3.5)는 그대로 둡니다.
PUNCT_SPLIT = re.compile(r"(?<![A-Za-z0-9])([.,!?;…]+)|([.,!?;…]+)(?![A-Za-z0-9])")
POST_NEG_WINDOW = 3                                # 뒤 부정어가 거슬러 올라가는 최대 어절 수
INT_WINDOW = 2                                     # 강조어가 미치는 최대 어절 수
PRE_NEG_WINDOW = 1                                 # 앞 부정어가 미치는 최대 어절 수


@dataclass
class Unit:
    kind: str          # SENT / INT / NEG_PRE / NEG_POST / BOUND / OTHER
    text: str
    idx: int           # 몇 번째 어절인지
    value: float = 0.0


@dataclass
class Item:
    word: str
    score: float
    idx: int
    weight: float = 1.0
    intensifiers: list = field(default_factory=list)
    negators: list = field(default_factory=list)
    sign: int = 1
    final: float = 0.0
    npi: bool = False      # '별로/전혀' 같은 부정 극성 부사
    contrast: bool = False # 역접('지만', '하지만') 뒤에 나온 단어


@dataclass
class Result:
    text: str
    tokens: list
    items: list
    score: float
    label: str         # 긍정 / 부정 / 혼합 / 중립
    pos: float = 0.0   # 긍정 단어 점수의 합
    neg: float = 0.0   # 부정 단어 점수의 합 (음수)

    @property
    def mixed(self):
        """긍정 단어와 부정 단어가 모두 있는지 (합계와 무관)."""
        return self.pos > 0 and self.neg < 0


def normalize(text):
    text = REPEAT.sub(r"\1\1", text.lower())
    return PUNCT_SPLIT.sub(lambda m: f" {m.group(0)} ", text)


class SentimentAnalyzer:
    def __init__(self, use_negation=True, use_intensifier=True, use_double_negation=True,
                 use_contrast=False, lexicon=None):
        self.use_contrast = use_contrast
        self.use_negation = use_negation
        self.use_intensifier = use_intensifier
        self.use_double_negation = use_double_negation
        self.lex = lexicon or Lexicon()

    # ------------------------------------------------------------ 토큰화
    def _units(self, word, i):
        """어절 하나를 Unit 목록으로 나눕니다."""
        if PUNCT.fullmatch(word):
            return [Unit("BOUND", word, i)]
        if word in BOUNDARY_WORDS:
            return [Unit("BOUND", word, i, 1.0 if word in CONTRAST_WORDS else 0.0)]
        if word in INTENSIFIERS:
            return [Unit("INT", word, i, INTENSIFIERS[word])]
        if word in DIMINISHERS:
            return [Unit("INT", word, i, DIMINISHERS[word])]
        if word in PRE_NEGATORS:
            return [Unit("NEG_PRE", word, i)]

        units = []
        if word.startswith(POST_NEGATOR_STARTS):
            units.append(Unit("NEG_POST", word, i))
        else:
            body = word
            # 강조 접두어: '개노잼' → 개 + 노잼 (나머지가 사전에 있을 때만 분리)
            for p in INTENSIFIER_PREFIXES:
                if body.startswith(p) and len(body) > len(p) and self.lex.match_prefix(body[len(p):]):
                    units.append(Unit("INT", p, i, INTENSIFIERS.get(p, 1.5)))
                    body = body[len(p):]
                    break
            # 부정 접두어: '안좋다' → 안 + 좋다 (어절 전체로는 사전에 없을 때만 분리, '안정' 보호)
            if self.lex.match_prefix(body) is None:
                for p in NEG_PREFIXES:
                    if body.startswith(p) and self.lex.match_prefix(body[len(p):]):
                        units.append(Unit("NEG_PRE", p, i))
                        body = body[len(p):]
                        break
            m = self.lex.match_prefix(body)
            if m:
                key, score = m
                units.append(Unit("SENT", key, i, score))
                rest = body[len(key):]
                if rest:
                    neg = any(pat in rest for pat in INLINE_NEG_PATTERNS)
                    units.append(Unit("NEG_POST" if neg else "OTHER", rest, i))
            else:
                units.append(Unit("OTHER", body, i))
        if word.endswith(BOUNDARY_ENDINGS):
            units.append(Unit("BOUND", "", i, 1.0 if word.endswith(CONTRAST_ENDINGS) else 0.0))
        return units

    def tokenize(self, text):
        units = []
        for i, word in enumerate(normalize(text).split()):
            units.extend(self._units(word, i))
        return units

    # ------------------------------------------------------------ 점수 계산
    def analyze(self, text):
        units = self.tokenize(text)
        items = []
        pending_int, pending_neg, last = None, None, None
        clause_start = 0
        after_contrast = False
        # '별로였다', '별로임'처럼 어미가 붙은 경우는 서술어이므로 부정 극성 부사로 보지 않음
        suffixed = {u.idx for u in units if u.kind in ("OTHER", "NEG_POST")
                    and any(v.idx == u.idx and v.kind == "SENT" for v in units)}
        for u in units:
            if u.kind == "BOUND":
                pending_int = pending_neg = last = None
                clause_start = u.idx + 1
                if u.value:                                # 역접 경계: 이후 감성 단어에 가중치
                    after_contrast = True
            elif u.kind == "INT":
                pending_int = u
            elif u.kind == "NEG_PRE":
                pending_neg = u
            elif u.kind == "NEG_POST":
                if self.use_negation and last is not None and last.npi and not last.negators:
                    # '재미가 별로 없다': 별로를 지우고, 부정어를 그 앞 감성 단어에 적용
                    items.remove(last)
                    prev = items[-1] if items and items[-1].idx >= clause_start else None
                    last = prev if prev is not None and u.idx - prev.idx <= POST_NEG_WINDOW else None
                if last is not None and u.idx - last.idx <= POST_NEG_WINDOW:
                    last.negators.append(u.text)
            elif u.kind == "SENT":
                it = Item(u.text, u.value, u.idx, npi=u.text in NPI_ADVERBS and u.idx not in suffixed,
                          contrast=after_contrast)
                if pending_int is not None and u.idx - pending_int.idx <= INT_WINDOW:
                    it.weight *= pending_int.value
                    it.intensifiers.append(pending_int.text)
                    pending_int = None
                if pending_neg is not None and u.idx - pending_neg.idx <= PRE_NEG_WINDOW:
                    it.negators.insert(0, pending_neg.text)
                    pending_neg = None
                items.append(it)
                last = it

        total = 0.0
        for it in items:
            if not self.use_intensifier:
                it.weight, it.intensifiers = 1.0, []
            n_neg = len(it.negators) if self.use_negation else 0
            if not self.use_negation:
                it.negators = []
            if self.use_double_negation:
                it.sign = -1 if n_neg % 2 == 1 else 1      # 홀수 번 부정 → 반전, 짝수 번 → 상쇄
            else:
                it.sign = -1 if n_neg >= 1 else 1          # 이중부정 규칙 없음: 부정어가 있으면 무조건 반전
            if not self.use_contrast:
                it.contrast = False
            it.final = it.score * it.sign * it.weight * (CONTRAST_WEIGHT if it.contrast else 1.0)
            total += it.final

        total = round(total, 4)
        pos = round(sum(it.final for it in items if it.final > 0), 4)
        neg = round(sum(it.final for it in items if it.final < 0), 4)
        if total > 0:
            label = "긍정"
        elif total < 0:
            label = "부정"
        else:
            label = "혼합" if items else "중립"            # 상쇄된 0과 근거 없는 0을 구분
        tokens = [u.text for u in units if u.text and u.kind != "BOUND" or PUNCT.fullmatch(u.text or " ")]
        return Result(text, tokens, items, total, label, pos, neg)

    def predict(self, text, neutral_as=0):
        """이진 분류용: 긍정 1 / 부정 0. 점수 0(중립)은 neutral_as로 처리합니다."""
        s = self.analyze(text).score
        return 1 if s > 0 else 0 if s < 0 else neutral_as


def _fmt(x):
    x = round(x, 2)
    return f"{int(x):+d}" if float(x).is_integer() else f"{x:+.2f}"


def format_trace(res):
    """main.py 출력용: 미션 예시와 같은 단계별 분석 과정."""
    lines = ["=== 감성 분석 과정 ===", f'문장: "{res.text}"', "",
             f"1. 토큰화: [{', '.join(res.tokens)}]"]
    if not res.items:
        lines += ["2. 감성 단어 탐지: (없음)", "", "계산: 0",
                  f"최종 판정: {res.label} (감성 단어 없음)"]
        return "\n".join(lines)
    lines.append("2. 감성 단어 탐지: " + ", ".join(f"{it.word}({_fmt(it.score)})" for it in res.items))
    neg_lines, int_lines = [], []
    for it in res.items:
        if it.negators:
            if len(it.negators) % 2 == 0 and len(it.negators) >= 2:
                neg_lines.append(f"{' + '.join(repr(n) for n in it.negators)} → '{it.word}' 이중부정 (상쇄, 부호 유지)")
            else:
                neg_lines.append(f"{', '.join(repr(n) for n in it.negators)} → '{it.word}' 감성 반전")
        if it.intensifiers:
            int_lines.append(f"'{it.intensifiers[0]}' → '{it.word}' 강도 ×{it.weight:g}")
    lines.append("3. 부정어 탐지: " + ("; ".join(neg_lines) if neg_lines else "(없음)"))
    lines.append("4. 강조어 탐지: " + ("; ".join(int_lines) if int_lines else "(없음)"))
    lines.append("")
    terms = []
    for it in res.items:
        t = f"({_fmt(it.score)})"
        if it.sign == -1:
            t += " × (-1)"
        if it.weight != 1.0:
            t += f" × {it.weight:g}"
        terms.append(t)
    calc = " + ".join(f"[{t}]" if len(res.items) > 1 else t for t in terms)
    lines.append(f"계산: {calc} = {_fmt(res.score) if res.score else '0'}")
    if res.label == "혼합":
        lines.append(f"최종 판정: 혼합 (긍정 {_fmt(res.pos)}와 부정 {_fmt(res.neg)}가 상쇄"
                     " → 대상별 감성은 --aspect로 확인)")
    elif res.mixed:
        lines.append(f"최종 판정: {res.label} (혼합 감성 포함: 긍정 {_fmt(res.pos)} / 부정 {_fmt(res.neg)})")
    else:
        lines.append(f"최종 판정: {res.label}")
    return "\n".join(lines)
