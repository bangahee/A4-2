"""
회귀 테스트: reports/regression_baseline.json에 기록된 "맞히던 사례"가 지금도 맞는지 확인합니다.
직접 작성한 두 점검 데이터(정보 추출 64문장, 감성 규칙 40문장)만 검사하며,
NSMC dev 비교는 python check_regression.py 로 합니다.
실행 방법:  python -m unittest discover tests -v
"""

import json
import os
import unittest

from check_regression import BASELINE, snapshot


@unittest.skipUnless(os.path.exists(BASELINE), "기준선이 없음: python check_regression.py --update 로 생성")
class TestNoRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(BASELINE, encoding="utf-8") as f:
            cls.old = json.load(f)
        cls.new = snapshot()

    def assert_still_passing(self, section):
        old, new = self.old[section], self.new[section]
        broken = [k for k, v in old.items() if v["ok"] and not new.get(k, {"ok": False})["ok"]]
        self.assertEqual(broken, [], f"기존에 맞던 사례가 깨짐: {broken}")

    def test_extraction_cases(self):
        self.assert_still_passing("extraction")

    def test_sentiment_rule_cases(self):
        self.assert_still_passing("sentiment_rules")


if __name__ == "__main__":
    unittest.main()
