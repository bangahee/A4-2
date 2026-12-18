"""
bonus_rule_vs_tfidf.py
======================
[보너스 2] 같은 NSMC test 1,000개에서 규칙 기반 분석기와 TF-IDF + 로지스틱 회귀
분류기(통계 기반, NLP Mission 1의 접근법)를 비교하고, 학습 데이터 양에 따른 변화를 봅니다.

    규칙 기반 : 학습 데이터가 필요 없음 → 데이터 양과 무관하게 일정
    TF-IDF    : pool(평가 데이터와 겹치지 않음)에서 10 / 100 / 1,000 / 10,000개를 뽑아 학습
                한국어는 띄어쓰기가 불규칙하고 어미 변화가 많아 문자 n-gram(1~3)을 사용
                데이터가 적을수록 뽑힌 샘플에 따라 결과가 크게 달라지므로 시드 5개의 평균과 범위를 보고

사용법:
    python bonus_rule_vs_tfidf.py                 (결과: reports/bonus_rule_vs_tfidf_log.txt,
                                                         figures/bonus_rule_vs_tfidf.png)
    python bonus_rule_vs_tfidf.py --seed 7        (학습 샘플 시드 7~11 사용)
"""

import argparse
import os
import random

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from data import make_splits
from evaluate_sentiment import metrics
from sentiment import SentimentAnalyzer

ROOT = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(ROOT, "reports", "bonus_rule_vs_tfidf_log.txt")
FIG_PATH = os.path.join(ROOT, "figures", "bonus_rule_vs_tfidf.png")
SIZES = [10, 100, 1000, 10000]
LOG_LINES = []


def log(msg=""):
    print(msg)
    LOG_LINES.append(msg)


def balanced_sample(pool, n, rng):
    pos = [r for r in pool if r[2] == 1]
    neg = [r for r in pool if r[2] == 0]
    return rng.sample(pos, n // 2) + rng.sample(neg, n - n // 2)


def tfidf_score(train, test):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), sublinear_tf=True)
    X = vec.fit_transform([t for _, t, _ in train])
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, [y for _, _, y in train])
    pred = clf.predict(vec.transform([t for _, t, _ in test]))
    return metrics([y for _, _, y in test], list(pred))


def plot(rule_m, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_style import use_korean_font
    use_korean_font()

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for key, label, color in [("acc", "TF-IDF 정확도", "#4C72B0"), ("macro_f1", "TF-IDF Macro F1", "#55A868")]:
        mean = [sum(r[key] for r in results[n]) / len(results[n]) for n in SIZES]
        lo = [min(r[key] for r in results[n]) for n in SIZES]
        hi = [max(r[key] for r in results[n]) for n in SIZES]
        ax.plot(SIZES, mean, marker="o", label=label, color=color)
        ax.fill_between(SIZES, lo, hi, alpha=0.15, color=color)
    ax.axhline(rule_m["acc"], color="#C44E52", linestyle="--", label=f"규칙 기반 정확도 ({rule_m['acc']:.3f})")
    ax.set_xscale("log")
    ax.set_xticks(SIZES, [f"{n:,}" for n in SIZES])
    ax.set_xlabel("TF-IDF 학습 데이터 수 (로그 스케일)")
    ax.set_ylabel("NSMC test 1,000개 성능")
    ax.set_ylim(0.3, 0.9)
    ax.set_title("규칙 기반 vs TF-IDF: 학습 데이터 양에 따른 성능")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(FIG_PATH), exist_ok=True)
    fig.savefig(FIG_PATH, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="학습 샘플 시드 시작값 (기본 0, 시드 5개 사용)")
    parser.add_argument("--n-seeds", type=int, default=5)
    args = parser.parse_args()

    _, test, pool = make_splits()
    analyzer = SentimentAnalyzer()
    rule_pred = [analyzer.predict(t, 0) for _, t, _ in test]
    rule_m = metrics([y for _, _, y in test], rule_pred)

    log(f"평가: NSMC test {len(test)}개 (규칙 기반 분석기와 동일), 학습 pool {len(pool):,}개")
    log(f"{'방법':<26}{'정확도(평균)':>12}{'범위':>16}{'MacroF1(평균)':>15}")
    log(f"{'규칙 기반 (학습 없음)':<26}{rule_m['acc']:>12.3f}{'-':>16}{rule_m['macro_f1']:>15.3f}")
    results = {}
    for n in SIZES:
        runs = []
        for s in range(args.seed, args.seed + args.n_seeds):
            train = balanced_sample(pool, n, random.Random(s))
            runs.append(tfidf_score(train, test))
        results[n] = runs
        accs = [r["acc"] for r in runs]
        f1 = sum(r["macro_f1"] for r in runs) / len(runs)
        log(f"{'TF-IDF, 학습 ' + format(n, ',') + '개':<26}{sum(accs) / len(accs):>12.3f}"
            f"{f'{min(accs):.3f}~{max(accs):.3f}':>16}{f1:>15.3f}")

    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES) + "\n")
    plot(rule_m, results)
    print(f"로그 저장: {os.path.relpath(LOG_PATH, ROOT)}, 그래프 저장: {os.path.relpath(FIG_PATH, ROOT)}")


if __name__ == "__main__":
    main()
