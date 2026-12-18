"""
정보 추출 모듈 단위 테스트입니다. 패턴마다 3가지 이상의 변형과, 매칭하면 안 되는 경우를 확인합니다.
실행 방법:  python -m unittest discover tests -v
"""

import unittest

from extractor import extract_dict, mask_text
from extractor.normalize import parse_korean_amount


def values(text, kind):
    return extract_dict(text)[kind]


class TestEmail(unittest.TestCase):
    def test_variants(self):
        self.assertEqual(values("문의: user@domain.com", "email"), ["user@domain.com"])
        self.assertEqual(values("a.b+tag@sub.domain.co.kr", "email"), ["a.b+tag@sub.domain.co.kr"])
        self.assertEqual(values("X@My-Site.IO", "email"), ["X@my-site.io"])

    def test_korean_suffix_is_not_swallowed(self):
        # \w를 썼다면 'kr입니다'까지 매칭되는 버그가 생김
        self.assertEqual(values("메일은 test@a.co.kr입니다", "email"), ["test@a.co.kr"])

    def test_rejects(self):
        self.assertEqual(values("@handle, user@localhost", "email"), [])


class TestPhone(unittest.TestCase):
    def test_variants_normalized_to_hyphen(self):
        self.assertEqual(values("010.1234.5678 / 01012345678 / 010 1234 5678", "phone"),
                         ["010-1234-5678"] * 3)
        self.assertEqual(values("02-123-4567, (031) 1234-5678", "phone"), ["02-123-4567", "031-1234-5678"])
        self.assertEqual(values("+82 10 2222 3333", "phone"), ["010-2222-3333"])
        self.assertEqual(values("대표번호 1588-1234", "phone"), ["1588-1234"])

    def test_rejects_account_and_long_numbers(self):
        self.assertEqual(values("계좌 110-123-456789, 주문 2024031512345", "phone"), [])


class TestDate(unittest.TestCase):
    def test_variants_to_iso(self):
        self.assertEqual(values("2024년 1월 15일, 2024/01/15, 2024.1.15", "date"), ["2024-01-15"] * 3)
        self.assertEqual(values("March 5, 2024 / 5 Mar 2024", "date"), ["2024-03-05"] * 2)

    def test_invalid_or_mixed_separator(self):
        self.assertEqual(values("2024-02-30, 2024-01/15", "date"), [])


class TestMoney(unittest.TestCase):
    def test_korean_units(self):
        self.assertEqual(parse_korean_amount("1억 2천만"), 120_000_000)
        self.assertEqual(parse_korean_amount("3만 5000"), 35_000)
        self.assertEqual(parse_korean_amount("천만"), 10_000_000)
        self.assertEqual(parse_korean_amount("1.5억"), 150_000_000)

    def test_variants(self):
        self.assertEqual(values("10,000원, 1억 2천만원, $100", "money"),
                         ["KRW 10000", "KRW 120000000", "USD 100"])
        self.assertEqual(values("₩25,900 / 200달러 / $9.99", "money"), ["KRW 25900", "USD 200", "USD 9.99"])

    def test_number_without_currency_is_ignored(self):
        self.assertEqual(values("15,000개 판매", "money"), [])


class TestUrl(unittest.TestCase):
    def test_variants(self):
        self.assertEqual(values("<https://www.example.com/path?q=1>", "url"), ["https://www.example.com/path?q=1"])
        self.assertEqual(values("사이트(www.naver.com)에서", "url"), ["https://www.naver.com"])
        self.assertEqual(values("HTTP://LOCALHOST:8080/api", "url"), ["http://localhost:8080/api"])

    def test_trailing_korean_and_punct(self):
        self.assertEqual(values("https://a.com/post입니다.", "url"), ["https://a.com/post"])

    def test_overlap_priority(self):
        # URL 안의 전화번호는 따로 추출되지 않아야 함
        d = extract_dict("https://shop.com/?tel=01012345678")
        self.assertEqual(d["phone"], [])
        self.assertEqual(len(d["url"]), 1)


class TestMasking(unittest.TestCase):
    def test_masks(self):
        self.assertEqual(mask_text("010-1234-5678"), "010-****-5678")
        self.assertEqual(mask_text("900101-1234567"), "900101-1******")
        self.assertEqual(mask_text("4111 1111 1111 1111"), "4111 **** **** 1111")

    def test_card_requires_luhn(self):
        self.assertEqual(mask_text("1234-5678-9012-3456"), "1234-5678-9012-3456")


if __name__ == "__main__":
    unittest.main()
