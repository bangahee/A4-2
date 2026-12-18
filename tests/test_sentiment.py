"""
감성 분석기 단위 테스트입니다. 부정어, 이중부정, 강조어, 절 경계 규칙과 중립/혼합 판정 정책을 확인합니다.
실행 방법:  python -m unittest discover tests -v
(KNU 감성사전이 datasets/ 폴더에 없으면 첫 실행 때 다운로드합니다)
"""

import unittest

from sentiment import Lexicon, SentimentAnalyzer

LEX = Lexicon()


def score(text, **kw):
    return SentimentAnalyzer(lexicon=LEX, **kw).analyze(text).score


class TestLexicon(unittest.TestCase):
    def test_size_and_domain_priority(self):
        self.assertGreaterEqual(len(LEX), 200)
        self.assertEqual(LEX.match_prefix("지루해요"), ("지루", -2))    # 도메인 사전이 KNU보다 우선
        self.assertEqual(LEX.match_prefix("재미없었다")[0], "재미없")    # 최장 일치

    def test_one_char_key_guard(self):
        self.assertIsNone(LEX.match_prefix("굳이"))                     # '굳이'의 '굳'은 감성 단어 아님
        self.assertEqual(LEX.match_prefix("굳굳")[0], "굳")


class TestRules(unittest.TestCase):
    def test_mission_example(self):
        # 미션 예시: (+2) × (-1) × 1.5 = -3
        self.assertEqual(score("이 식당은 정말 맛있지 않았어요"), -3)

    def test_negation(self):
        self.assertLess(score("좋지 않다"), 0)
        self.assertLess(score("재미 없다"), 0)
        self.assertLess(score("안좋아요"), 0)
        self.assertGreater(score("나쁘지 않네요"), 0)
        self.assertLess(score("재미가 별로 없다"), 0)                  # 부정 극성 부사

    def test_negation_off_keeps_raw_sign(self):
        self.assertGreater(score("좋지 않다", use_negation=False), 0)

    def test_double_negation(self):
        self.assertGreater(score("좋지 않은 건 아니다"), 0)
        self.assertGreater(score("감동하지 않을 수 없다"), 0)
        # 이중부정 규칙을 끄면 부정어가 있다는 이유만으로 반전됨
        self.assertLess(score("좋지 않은 건 아니다", use_double_negation=False), 0)

    def test_intensifier(self):
        self.assertEqual(score("정말 좋다"), 1.5 * score("좋다"))
        self.assertEqual(score("조금 아쉽다"), 0.5 * score("아쉽다"))
        self.assertLess(score("개노잼"), score("노잼"))                  # 접두 강조어

    def test_clause_boundary_blocks_negation(self):
        # '않지만'의 부정은 앞 절의 '나쁘'에만 적용되고 뒤 절에는 넘어가지 않음
        r = SentimentAnalyzer(lexicon=LEX).analyze("나쁘진 않지만 지루하다")
        self.assertEqual([(i.word, i.sign) for i in r.items], [("나쁘", -1), ("지루", 1)])


class TestLabelPolicy(unittest.TestCase):
    """점수 0을 '중립'(근거 없음)과 '혼합'(상쇄)으로 구분하는지 확인합니다."""

    def analyze(self, text):
        return SentimentAnalyzer(lexicon=LEX).analyze(text)

    def test_neutral_has_no_sentiment_words(self):
        r = self.analyze("책상 위에 연필이 있습니다")
        self.assertEqual((r.score, r.label, r.items), (0, "중립", []))

    def test_cancelled_scores_are_mixed_not_neutral(self):
        r = self.analyze("음식은 맛있는데 가격이 비싸요")
        self.assertEqual((r.score, r.label), (0, "혼합"))
        self.assertTrue(r.mixed)
        self.assertEqual((r.pos, r.neg), (2, -2))

    def test_decided_label_keeps_mixed_flag(self):
        r = self.analyze("연기는 좋은데 스토리가 너무 지루하다")
        self.assertEqual(r.label, "부정")
        self.assertTrue(r.mixed)
        self.assertFalse(self.analyze("정말 좋다").mixed)


if __name__ == "__main__":
    unittest.main()
