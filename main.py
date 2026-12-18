"""
main.py
=======
고객 문의·리뷰 텍스트에서 핵심 정보(이메일/전화/날짜/금액/URL)를 추출하고,
같은 텍스트의 감성(긍정/부정)을 판단하는 통합 파이프라인입니다.

사용법:
    python main.py --text "문의: support@company.co.kr, 전화 02-1234-5678 일시: 2024년 3월 15일"
    python main.py --text "이 식당은 정말 맛있지 않았어요" --mode sentiment
    python main.py --text "연락처 010-1234-5678, 주민번호 900101-1234567" --mask
    python main.py --text "음식은 맛있는데 가격이 비싸요" --aspect
    python main.py                      (--text 없이 실행하면 예시 문장들로 데모)

옵션:
    --mode   all(기본) | extract | sentiment
    --mask   [보너스 1] 개인정보 마스킹 결과도 출력
    --aspect [보너스 3] Aspect 기반 감성 분석 결과도 출력
"""

import argparse

DEMO = [
    "문의: support@company.co.kr, 전화 02-1234-5678 일시: 2024년 3월 15일, 참가비: 50,000원",
    "이 식당은 정말 맛있지 않았어요",
    "2024/05/01까지 https://event.shop.kr/apply 에서 신청하세요. 총 1억 2천만원 규모, 문의 010-5555-6666. 정말 기대되고 좋네요!",
]


def run(text, mode, mask, aspect, analyzer):
    from extractor import format_result, find_pii, mask_text
    from sentiment import format_trace

    if mode in ("all", "extract"):
        print(format_result(text))
        print()
    if mode in ("all", "sentiment"):
        print(format_trace(analyzer.analyze(text)))
        print()
    if mask:
        print("=== 개인정보 마스킹 ===")
        print(f"결과: {mask_text(text)}")
        for kind, raw, masked, _, _ in find_pii(text):
            print(f"- {kind}: {raw} → {masked}")
        print()
    if aspect:
        from sentiment.aspect import format_aspects
        print(format_aspects(text, analyzer))
        print()


def main():
    parser = argparse.ArgumentParser(description="규칙 기반 정보 추출 + 감성 분석")
    parser.add_argument("--text", help="분석할 문장 (생략하면 예시 문장으로 데모)")
    parser.add_argument("--mode", choices=["all", "extract", "sentiment"], default="all")
    parser.add_argument("--mask", action="store_true", help="개인정보 마스킹 결과 출력 (보너스)")
    parser.add_argument("--aspect", action="store_true", help="Aspect 기반 감성 분석 출력 (보너스)")
    args = parser.parse_args()

    analyzer = None
    if args.mode != "extract" or args.aspect:
        from sentiment import SentimentAnalyzer
        analyzer = SentimentAnalyzer()            # 감성 사전 로드 (첫 실행 시 KNU 사전 다운로드)

    for text in ([args.text] if args.text else DEMO):
        run(text, args.mode, args.mask, args.aspect, analyzer)


if __name__ == "__main__":
    main()
