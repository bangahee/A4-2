"""
sentiment/lexicon.py
====================
감성 사전, 강조어 사전, 부정어 규칙을 정의하고 하나의 조회 함수로 묶습니다.

감성 사전 구성
--------------
1) KNU 한국어 감성사전 (출처: https://github.com/park1200656/KnuSentiLex, 극성 -2 ~ +2)
   * 띄어쓰기가 없는 한 단어 항목만 사용합니다 ("가난한 사람" 같은 구 항목 제외).
   * 형태소 분석기 없이 활용형을 매칭하기 위해 "어간" 키를 만듭니다.
        좋다       → 좋          (좋은/좋아/좋네 모두 '좋'으로 시작)
        지루하다   → 지루하, 지루 (지루해/지루함도 매칭)
        아름답다   → 아름답, 아름다 (ㅂ 불규칙: 아름다운/아름다워)
   * 같은 키가 여러 번 나오면 극성의 평균을 씁니다.
2) 영화 리뷰 도메인 단어 (sentiment/domain_lexicon.py, 직접 구축) → KNU보다 우선
   (조회할 때도 도메인 사전을 먼저 찾습니다)

조회 방식 (최장 일치)
---------------------
어절(띄어쓰기 단위)의 **앞부분**과 일치하는 키 중 가장 긴 것을 고릅니다.
    '재미없었다' → 후보 '재미'(+2), '재미없'(-3) → 더 긴 '재미없'(-3) 선택
"""

from data import load_knu

from .domain_lexicon import DOMAIN_LEXICON, EXACT_ONLY, EXACT_ONLY_SUFFIX

# ---------------------------------------------------------------- 강조어 / 약화어
# 다음에 오는 감성 단어의 점수에 곱합니다.
INTENSIFIERS = {
    "정말": 1.5, "정말로": 1.5, "진짜": 1.5, "진짜로": 1.5, "너무": 1.5, "너무나": 1.5, "넘": 1.5,
    "매우": 1.5, "아주": 1.5, "완전": 1.5, "완전히": 1.5, "엄청": 1.5, "엄청나게": 1.5,
    "굉장히": 1.5, "무척": 1.5, "몹시": 1.5, "대단히": 1.5, "되게": 1.5, "참": 1.5,
    "진심": 1.5, "레알": 1.5, "겁나": 1.5, "존나": 1.5, "졸라": 1.5, "개": 1.5, "핵": 1.5,
    "가장": 1.5, "제일": 1.5, "정말정말": 2.0, "너무너무": 2.0, "진짜진짜": 2.0,
}
DIMINISHERS = {"좀": 0.5, "조금": 0.5, "약간": 0.5, "다소": 0.5, "살짝": 0.5, "그나마": 0.5}

# 어절 앞에 붙어서 쓰는 강조 접두어: '개노잼', '핵꿀잼', '너무좋다', '완전재밌음'
INTENSIFIER_PREFIXES = ["정말", "진짜", "너무", "완전", "엄청", "개", "핵", "존", "졸", "킹", "넘"]

# ---------------------------------------------------------------- 부정어
# (1) 앞 부정: 다음 감성 단어를 부정 ('안 좋다', '못 봤다'), 어절에 붙어도 됨 ('안좋다')
PRE_NEGATORS = {"안", "못", "안됨", "안돼"}
NEG_PREFIXES = ["안", "못"]
# (2) 뒤 부정: 앞의 감성 단어를 부정 ('좋지 않다', '재미 없다', '최고는 아니다')
#     어절이 이 문자열로 시작하면 부정어로 봅니다.
POST_NEGATOR_STARTS = ("않", "아니", "아닌", "아님", "아냐", "없", "못하", "못했", "못한", "못해", "못함")
# (3) 감성 단어와 붙어 있는 부정 어미: '좋지않다', '재밌진않음', '감동없음'
INLINE_NEG_PATTERNS = ("지않", "진않", "지는않", "지도않", "지못", "진못", "않", "없", "아니", "아닌")

# ---------------------------------------------------------------- 절 경계
# 경계를 넘어서는 부정어/강조어가 적용되지 않습니다.
# '재밌는데 / 길다', '연기는 좋지만 / 스토리가 별로'
BOUNDARY_WORDS = {"하지만", "그러나", "그런데", "근데", "그래도", "그치만", "그렇지만", "but", "그렇지만은"}
BOUNDARY_ENDINGS = ("지만", "는데", "은데", "던데", "인데", "한데", "으나", "더니", "는대", "지마는")
# 역접 경계: 뒤 절이 글쓴이의 최종 평가인 경우가 많음 ('연기는 좋지만 지루하다' → 지루하다가 결론)
CONTRAST_WORDS = {"하지만", "그러나", "그런데", "근데", "그치만", "그렇지만", "but"}
CONTRAST_ENDINGS = ("지만", "지마는", "으나")
CONTRAST_WEIGHT = 1.5

# KNU 키 중 영화 리뷰에서 감성과 무관하게 자주 등장하여 오탐을 만드는 것 (dev 데이터 분석으로 추가)
#   예: '배우'(+1), '친구'(+1), '이야기'(-1)는 영화 리뷰에서 거의 항상 중립적인 명사이고,
#       '기대'는 "기대 이하"(부정)와 "기대 안 했는데 재밌다"(긍정)에 모두 쓰여 방향이 정해지지 않음
STOP_KEYS = {"배우", "친구", "이야기", "그리", "진정", "전문가", "인기", "괴물", "모르는", "이상", "기대"}

# 부정 극성 부사: 뒤에 부정어가 오면 "그다지/전혀"의 뜻이라 그 자체로는 감성이 없음
#   '재미가 별로 없다' → '없다'는 '별로'가 아니라 '재미'를 부정해야 함
#   (이 규칙이 없으면 별로(-2)가 뒤집혀 +2, 재미(+2)는 그대로 → 긍정으로 오분류)
#   뒤에 부정어가 없으면 '별로'는 그대로 부정 단어(-2)로 셉니다: '영화가 별로임'
NPI_ADVERBS = {"별로", "별루", "그다지", "전혀", "딱히"}

# ㅂ 불규칙 어간을 만들 때 다른 흔한 단어와 겹치는 것 (아깝→아까: '아까' 부사와 겹침)
IRREGULAR_STOP = {"아까", "어려", "가까", "더러"}

MIN_KEY_LEN = 2
ONE_CHAR_KEYS = {"좋", "싫"} | EXACT_ONLY


def _is_hangul(ch):
    return "가" <= ch <= "힣"


def _drop_final_b(syl):
    """받침 ㅂ을 뗀 음절을 반환합니다 (답 → 다). 받침이 ㅂ이 아니면 None."""
    if not _is_hangul(syl):
        return None
    code = ord(syl) - 0xAC00
    if code % 28 != 17:                      # 17 = 종성 ㅂ
        return None
    return chr(ord(syl) - 17)


def _knu_keys(word):
    """KNU 단어 하나에서 조회 키(어간)들을 만듭니다."""
    keys = [word]
    if len(word) >= 2 and word.endswith("다") and _is_hangul(word[0]):
        stem = word[:-1]
        keys = [stem]
        if stem.endswith("하") and len(stem) >= 3:          # 지루하 → 지루
            keys.append(stem[:-1])
        no_b = _drop_final_b(stem[-1])
        if no_b and len(stem) >= 2:                        # 아름답 → 아름다
            alt = stem[:-1] + no_b
            if alt not in IRREGULAR_STOP:
                keys.append(alt)
    return keys


def build_lexicon(use_knu=True, use_domain=True):
    """{키: 점수} 사전을 만듭니다."""
    acc = {}
    if use_knu:
        for word, pol in load_knu():
            if pol == 0 or " " in word or not word:
                continue
            for k in _knu_keys(word):
                if len(k) < MIN_KEY_LEN and k not in ONE_CHAR_KEYS:
                    continue
                acc.setdefault(k, []).append(pol)
    lex = {k: sum(v) / len(v) for k, v in acc.items() if k not in STOP_KEYS}
    lex = {k: v for k, v in lex.items() if v != 0}
    if use_domain:
        lex.update(DOMAIN_LEXICON)
    return lex


class Lexicon:
    def __init__(self, use_knu=True, use_domain=True):
        self.use_domain = use_domain
        self.scores = build_lexicon(use_knu, use_domain)
        self.max_len = max(len(k) for k in self.scores)

    def __len__(self):
        return len(self.scores)

    def match_prefix(self, word):
        """word의 앞부분과 일치하는 가장 긴 키를 (키, 점수)로 반환합니다. 없으면 None.

        도메인 사전을 먼저 찾고, 없을 때만 KNU 사전을 찾습니다. 그래야 '지루해'가
        KNU의 '지루하'(-1)가 아니라 도메인 사전의 '지루'(-2)로 매칭됩니다.
        """
        if self.use_domain:
            m = self._longest(word, DOMAIN_LEXICON)
            if m:
                return m
        return self._longest(word, self.scores)

    def _longest(self, word, table):
        for n in range(min(len(word), self.max_len), 0, -1):
            key = word[:n]
            if key not in table:
                continue
            if n < MIN_KEY_LEN and key not in ONE_CHAR_KEYS:
                continue
            if key in EXACT_ONLY and not set(word[n:]) <= EXACT_ONLY_SUFFIX:
                continue                                    # '굳이'의 '굳'은 매칭하지 않음
            return key, table[key]
        return None
