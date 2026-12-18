"""
check_regression.py
===================
규칙을 추가·수정할 때 **이미 맞히던 사례가 깨지지 않았는지**(회귀, regression) 확인합니다.

규칙 기반 시스템은 규칙 하나를 고치면 다른 곳이 깨지기 쉽습니다 (README 7장의 유지보수 한계).
그래서 "규칙 변경 전" 결과를 기준선(baseline)으로 저장해 두고, 변경 후 결과를 사례 단위로
비교하여 새로 깨진 사례(맞았다 → 틀림)와 새로 고쳐진 사례(틀렸다 → 맞음)를 모두 보여 줍니다.

비교 대상 (NSMC test는 최종 보고용이므로 여기서 보지 않습니다)
    정보 추출   : data/extraction_testset.json 64문장 × 5패턴   (문장·패턴 단위 정답 여부)
    감성 규칙   : data/sentiment_rule_testset.tsv 40문장          (문장 단위 정답 여부 + 판정)
    감성 dev    : NSMC dev 1,000개                              (리뷰 단위 정답 여부)

통과 조건 (하나라도 어기면 종료 코드 1)
    1. 직접 작성한 두 점검 데이터(정보 추출, 감성 규칙)에서 새로 깨진 사례가 0개
       → 이 사례들은 각 규칙의 "명세"이므로 하나라도 깨지면 안 됨
    2. NSMC dev 정확도가 기준선보다 낮아지지 않음
       → 실제 리뷰에서는 고치는 사례와 깨지는 사례가 함께 생기므로, 목록을 검토하고 순이익만 요구

사용법:
    python check_regression.py            규칙 수정 후 기준선과 비교 (변경 사항 확인)
    python check_regression.py --update   비교 결과를 검토하고 변경을 받아들일 때 기준선 갱신
                                          (reports/regression_baseline.json, 규칙 변경과 함께 커밋)
"""

import argparse
import csv
import json
import os
import sys
from collections import Counter

from data import make_splits
from extractor import extract_dict
from extractor.extract import PRIORITY
from sentiment import Lexicon, SentimentAnalyzer

ROOT = os.path.dirname(os.path.abspath(__file__))
BASELINE = os.path.join(ROOT, "reports", "regression_baseline.json")
EXTRACTION_SET = os.path.join(ROOT, "data", "extraction_testset.json")
RULE_SET = os.path.join(ROOT, "data", "sentiment_rule_testset.tsv")
KINDS = ["email", "phone", "date", "money", "url"]


def snapshot():
    """현재 규칙으로 모든 점검 사례를 실행한 결과를 사전으로 반환합니다."""
    snap = {"extraction": {}, "sentiment_rules": {}, "nsmc_dev": {}}

    with open(EXTRACTION_SET, encoding="utf-8") as f:
        samples = json.load(f)
    for s in samples:
        pred = extract_dict(s["text"], PRIORITY)
        for k in KINDS:
            gold = sorted(s["gold"].get(k, []))
            got = sorted(pred.get(k, []))
            if gold or got:                                  # 정답도 예측도 없는 칸은 생략
                snap["extraction"][f"{s['id']}/{k}"] = {"ok": Counter(gold) == Counter(got), "pred": got}

    analyzer = SentimentAnalyzer(lexicon=Lexicon())
    with open(RULE_SET, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            res = analyzer.analyze(r["text"])
            pred = analyzer.predict(r["text"])
            snap["sentiment_rules"][r["text"]] = {"ok": pred == int(r["label"]), "label": res.label,
                                                  "score": res.score}

    dev, _, _ = make_splits()
    for rid, text, y in dev:
        snap["nsmc_dev"][rid] = {"ok": analyzer.predict(text) == y, "text": text}
    return snap


def accuracy(section):
    return sum(v["ok"] for v in section.values()) / len(section)


def compare(old, new):
    """(통과 여부, 출력 줄 목록)"""
    lines, passed = [], True
    names = {"extraction": "정보 추출 (문장×패턴)", "sentiment_rules": "감성 규칙 점검 문장",
             "nsmc_dev": "NSMC dev"}
    lines.append(f"{'데이터':<22}{'기준선':>8}{'현재':>8}{'변화':>9}{'새로 깨짐':>10}{'새로 고침':>10}")
    details = []
    for sec, name in names.items():
        o, n = old[sec], new[sec]
        broken = [k for k in n if k in o and o[k]["ok"] and not n[k]["ok"]]
        fixed = [k for k in n if k in o and not o[k]["ok"] and n[k]["ok"]]
        added = [k for k in n if k not in o and not n[k]["ok"]]   # 새로 생긴 예측 칸에서 틀린 것 (오탐)
        broken += added
        acc_o, acc_n = accuracy(o), accuracy(n)
        lines.append(f"{name:<22}{acc_o:>9.3f}{acc_n:>8.3f}{acc_n - acc_o:>+9.3f}{len(broken):>10}{len(fixed):>10}")

        if sec == "nsmc_dev":
            if acc_n < acc_o:
                passed = False
                details.append(f"[실패] NSMC dev 정확도 하락 ({acc_o:.3f} → {acc_n:.3f})")
        elif broken:
            passed = False
            details.append(f"[실패] {name}: 기존에 맞던 사례 {len(broken)}개가 깨짐")

        def show(key, tag):
            if sec == "nsmc_dev":
                return f"    {tag} {key}: \"{n[key]['text'][:50]}\""
            if sec == "sentiment_rules":
                before = f"{o[key]['label']} {o[key]['score']:+.2f}" if key in o else "-"
                return f"    {tag} \"{key}\": {before} → {n[key]['label']} {n[key]['score']:+.2f}"
            return f"    {tag} {key}: {o[key]['pred'] if key in o else []} → {n[key]['pred']}"

        if broken or fixed:
            details.append(f"--- {name}")
            details += [show(k, "깨짐") for k in broken[:15]]
            details += [show(k, "고침") for k in fixed[:15]]
            if len(broken) > 15 or len(fixed) > 15:
                details.append("    (각각 15개까지만 표시)")
    return passed, lines + [""] + (details or ["변화 없음: 모든 사례의 결과가 기준선과 같습니다."])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--update", action="store_true", help="현재 결과를 새 기준선으로 저장")
    args = parser.parse_args()

    new = snapshot()
    if args.update or not os.path.exists(BASELINE):
        os.makedirs(os.path.dirname(BASELINE), exist_ok=True)
        saved = dict(new, nsmc_dev={k: {"ok": v["ok"]} for k, v in new["nsmc_dev"].items()})  # 리뷰 원문은 저장하지 않음
        with open(BASELINE, "w", encoding="utf-8") as f:
            json.dump(saved, f, ensure_ascii=False, indent=1, sort_keys=True)
        print(f"기준선 저장: {os.path.relpath(BASELINE, ROOT)}")
        for sec in new:
            print(f"  {sec:<16} {len(new[sec]):>5}개 사례, 정답률 {accuracy(new[sec]):.3f}")
        return

    with open(BASELINE, encoding="utf-8") as f:
        old = json.load(f)
    passed, lines = compare(old, new)
    print("=== 회귀 검사: 기준선 대비 변화 ===")
    print("\n".join(lines))
    print()
    if passed:
        print("통과: 기존에 맞던 점검 사례가 깨지지 않았고 dev 정확도도 떨어지지 않았습니다.")
        print("변경을 받아들이려면: python check_regression.py --update  (기준선을 규칙 변경과 함께 커밋)")
    else:
        print("실패: 위의 깨진 사례를 확인하고 규칙을 고치거나, 의도한 변화라면 근거를 남긴 뒤 --update 하세요.")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
