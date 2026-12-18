"""
evaluate_extraction.py
======================
직접 작성한 테스트 문장(data/extraction_testset.json, 64문장)으로 정보 추출 성능을
패턴별 정밀도(Precision)·재현율(Recall)·F1로 평가합니다.

채점 방식
---------
문장마다 패턴별로 "정규화된 값의 다중집합(multiset)"을 비교합니다.
    TP : 예측 값이 정답에도 있음 (같은 값이 두 번 나오면 두 번 모두 맞혀야 함)
    FP : 예측했지만 정답에 없음   → 정밀도를 떨어뜨림 (잘못 뽑음)
    FN : 정답에 있지만 예측 못함  → 재현율을 떨어뜨림 (놓침)

    Precision = TP / (TP + FP)     "뽑은 것 중 맞은 비율"
    Recall    = TP / (TP + FN)     "뽑아야 할 것 중 뽑은 비율"

값이 정규화까지 맞아야 TP입니다. 예를 들어 위치는 맞게 찾았지만 금액을 잘못 계산하면
FP 1개 + FN 1개로 계산됩니다.

사용법:
    python evaluate_extraction.py     (결과: reports/extraction_eval_log.txt,
                                             figures/extraction_scores.png)
"""

import json
import os
from collections import Counter

from extractor import extract_dict
from extractor.extract import KIND_KO, PRIORITY

ROOT = os.path.dirname(os.path.abspath(__file__))
TESTSET = os.path.join(ROOT, "data", "extraction_testset.json")
LOG_PATH = os.path.join(ROOT, "reports", "extraction_eval_log.txt")
FIG_PATH = os.path.join(ROOT, "figures", "extraction_scores.png")
ORDER = ["email", "phone", "date", "money", "url"]
LOG_LINES = []


def log(msg=""):
    print(msg)
    LOG_LINES.append(msg)


def safe_div(a, b):
    return a / b if b else 0.0


def evaluate(samples):
    stats = {k: Counter() for k in ORDER}
    failures = []
    for s in samples:
        pred = extract_dict(s["text"], PRIORITY)
        for k in ORDER:
            g, p = Counter(s["gold"].get(k, [])), Counter(pred.get(k, []))
            tp = sum((g & p).values())
            fp = sum((p - g).values())
            fn = sum((g - p).values())
            stats[k].update(tp=tp, fp=fp, fn=fn)
            if fp or fn:
                failures.append((s["id"], k, s["text"], sorted((g - p).elements()),
                                 sorted((p - g).elements()), s.get("note", "")))
    return stats, failures


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_style import use_korean_font
    use_korean_font()

    labels = [KIND_KO[k] for k, *_ in rows]
    p = [r[1] for r in rows]
    r = [r[2] for r in rows]
    x = range(len(rows))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    b1 = ax.bar([i - 0.2 for i in x], p, width=0.4, label="정밀도 (Precision)", color="#4C72B0")
    b2 = ax.bar([i + 0.2 for i in x], r, width=0.4, label="재현율 (Recall)", color="#DD8452")
    ax.bar_label(b1, fmt="%.2f", fontsize=8)
    ax.bar_label(b2, fmt="%.2f", fontsize=8)
    ax.set_xticks(list(x), labels)
    ax.set_ylim(0, 1.15)
    ax.set_title("패턴별 정보 추출 성능 (테스트 문장 64개)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(FIG_PATH), exist_ok=True)
    fig.savefig(FIG_PATH, dpi=150)


def main():
    with open(TESTSET, encoding="utf-8") as f:
        samples = json.load(f)
    stats, failures = evaluate(samples)

    log(f"=== 정보 추출 평가 (테스트 문장 {len(samples)}개) ===")
    log(f"{'패턴':<8}{'정답 수':>6}{'TP':>5}{'FP':>5}{'FN':>5}{'정밀도':>9}{'재현율':>9}{'F1':>8}")
    rows, total = [], Counter()
    for k in ORDER:
        c = stats[k]
        total.update(c)
        p = safe_div(c["tp"], c["tp"] + c["fp"])
        r = safe_div(c["tp"], c["tp"] + c["fn"])
        f1 = safe_div(2 * p * r, p + r)
        rows.append((k, p, r, f1))
        log(f"{KIND_KO[k]:<8}{c['tp'] + c['fn']:>8}{c['tp']:>5}{c['fp']:>5}{c['fn']:>5}"
            f"{p:>10.3f}{r:>10.3f}{f1:>9.3f}")
    p = safe_div(total["tp"], total["tp"] + total["fp"])
    r = safe_div(total["tp"], total["tp"] + total["fn"])
    log(f"{'전체':<8}{total['tp'] + total['fn']:>8}{total['tp']:>5}{total['fp']:>5}{total['fn']:>5}"
        f"{p:>10.3f}{r:>10.3f}{safe_div(2 * p * r, p + r):>9.3f}   (micro 평균)")

    log()
    log(f"=== 실패 사례 ({len(failures)}건) ===")
    for sid, k, text, missed, wrong, note in failures:
        log(f"[{sid}] {KIND_KO[k]}  \"{text}\"")
        if missed:
            log(f"      놓침(FN): {missed}")
        if wrong:
            log(f"      오탐(FP): {wrong}")
        if note:
            log(f"      참고: {note}")

    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES) + "\n")
    plot(rows)
    print(f"\n로그 저장: {os.path.relpath(LOG_PATH, ROOT)}, 그래프 저장: {os.path.relpath(FIG_PATH, ROOT)}")


if __name__ == "__main__":
    main()
