"""
evaluate_sentiment.py
=====================
감성 분석기를 레이블 데이터로 평가하고, 규칙 적용 전후의 성능을 비교합니다.

평가 데이터
-----------
1) NSMC test 1,000개 (긍정 500 / 부정 500, data/nsmc.py 참고)
   규칙과 사전은 별도의 dev 1,000개만 보고 다듬었고, 이 test 데이터는 보고에만 사용했습니다.
2) 규칙 점검용 문장 40개 (data/sentiment_rule_testset.tsv, 직접 작성)
   부정어·이중부정·강조어가 들어간 문장만 모은 것이라 규칙의 효과가 잘 드러납니다.
   단, 규칙을 만든 사람이 직접 쓴 문장이므로 실제 성능보다 높게 나오는 것이 당연합니다.

비교하는 설정 (ablation)
------------------------
    A. 사전 합산만            : 부정어 X, 강조어 X
    B. + 부정어 (단순 반전)   : 부정어가 있으면 무조건 반전, 이중부정 규칙 X
    C. + 부정어 + 이중부정    : 부정 횟수의 홀짝으로 판단
    D. + 강조어               : 강조어만 추가 (부정어 X)
    E. 전체 (C + 강조어)      : 최종 분석기
    F. 전체 + 역접 가중치     : (선택 규칙)

지표
----
    정확도 Accuracy = 맞힌 수 / 전체
    F1 (긍정/부정 각각) = 2PR / (P + R),  Macro F1 = 두 클래스 F1의 평균
    커버리지 = 감성 단어를 하나라도 찾은 문장의 비율 (규칙 설정과 무관하게 같음)
    상쇄     = 감성 단어는 있지만 합계가 0인(혼합) 문장의 비율 (규칙 설정에 따라 달라짐)
점수가 0인 문장(중립)은 이진 분류를 위해 부정으로 처리합니다. dev 데이터에서
점수 0인 문장 304개 중 59%가 부정이었기 때문입니다 (dev 정확도: 중립→부정 73.8%, 중립→긍정 68.2%).

사용법:
    python evaluate_sentiment.py      (결과: reports/sentiment_eval_log.txt,
                                             reports/sentiment_errors.txt,
                                             figures/sentiment_ablation.png)
    python evaluate_sentiment.py --seed 7    (다른 시드로 dev/test를 다시 뽑기)
"""

import argparse
import csv
import os

from data import make_splits
from sentiment import Lexicon, SentimentAnalyzer, format_trace

ROOT = os.path.dirname(os.path.abspath(__file__))
RULE_SET = os.path.join(ROOT, "data", "sentiment_rule_testset.tsv")
LOG_PATH = os.path.join(ROOT, "reports", "sentiment_eval_log.txt")
ERR_PATH = os.path.join(ROOT, "reports", "sentiment_errors.txt")
FIG_PATH = os.path.join(ROOT, "figures", "sentiment_ablation.png")
NEUTRAL_AS = 0

SETTINGS = [
    ("A. 사전 합산만", dict(use_negation=False, use_intensifier=False)),
    ("B. + 부정어(단순 반전)", dict(use_negation=True, use_intensifier=False, use_double_negation=False)),
    ("C. + 부정어 + 이중부정", dict(use_negation=True, use_intensifier=False)),
    ("D. + 강조어만", dict(use_negation=False, use_intensifier=True)),
    ("E. 전체 (부정어+이중부정+강조어)", dict()),
    ("F. 전체 + 역접 가중치(선택)", dict(use_contrast=True)),
]
LOG_LINES = []


def log(msg=""):
    print(msg)
    LOG_LINES.append(msg)


def metrics(y_true, y_pred):
    n = len(y_true)
    acc = sum(t == p for t, p in zip(y_true, y_pred)) / n
    f1s = []
    for c in (1, 0):
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return {"acc": acc, "f1_pos": f1s[0], "f1_neg": f1s[1], "macro_f1": sum(f1s) / 2}


def run(analyzer, data):
    results = [analyzer.analyze(t) for t, _ in data]
    preds = [1 if r.score > 0 else 0 if r.score < 0 else NEUTRAL_AS for r in results]
    m = metrics([y for _, y in data], preds)
    m["coverage"] = sum(bool(r.items) for r in results) / len(results)
    m["cancelled"] = sum(r.label == "혼합" for r in results) / len(results)
    return m, preds, results


def load_rule_set():
    with open(RULE_SET, encoding="utf-8") as f:
        return [(r["text"], int(r["label"]), r["rule"]) for r in csv.DictReader(f, delimiter="\t")]


def plot(names, nsmc_rows, rule_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_style import use_korean_font
    use_korean_font()

    short = [n.split(" ", 1)[0].rstrip(".") for n in names]
    x = range(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, rows, title in [(axes[0], nsmc_rows, "NSMC test 1,000개"),
                            (axes[1], rule_rows, "규칙 점검용 문장 40개")]:
        acc = [r["acc"] for r in rows]
        f1 = [r["macro_f1"] for r in rows]
        b1 = ax.bar([i - 0.2 for i in x], acc, width=0.4, label="정확도", color="#4C72B0")
        b2 = ax.bar([i + 0.2 for i in x], f1, width=0.4, label="Macro F1", color="#55A868")
        ax.bar_label(b1, fmt="%.2f", fontsize=7)
        ax.bar_label(b2, fmt="%.2f", fontsize=7)
        ax.set_xticks(list(x), short)
        ax.set_title(title)
        ax.set_ylim(0, 1.1)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("규칙 적용 전후 감성 분석 성능 (A: 사전만 → E: 전체 규칙)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(FIG_PATH), exist_ok=True)
    fig.savefig(FIG_PATH, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42, help="dev/test 분할 시드 (기본 42)")
    args = parser.parse_args()

    _, test, _ = make_splits(seed=args.seed)
    nsmc = [(t, y) for _, t, y in test]
    rule = load_rule_set()
    lex = Lexicon()                                   # 사전은 한 번만 만들어 모든 설정에서 공유

    log(f"감성 사전 크기: {len(lex):,}개 키 (KNU 어간 + 도메인 단어)")
    log(f"NSMC test {len(nsmc)}개 (긍정 {sum(y for _, y in nsmc)}), 규칙 점검용 {len(rule)}개, "
        f"시드 {args.seed}, 점수 0 → {'부정' if NEUTRAL_AS == 0 else '긍정'}")
    log()
    header = f"{'설정':<26}{'정확도':>8}{'F1(긍정)':>10}{'F1(부정)':>10}{'MacroF1':>9}{'커버리지':>9}{'상쇄':>7}"
    nsmc_rows, rule_rows = [], []
    for title, data, rows in [("NSMC test", nsmc, nsmc_rows),
                              ("규칙 점검용 문장", [(t, y) for t, y, _ in rule], rule_rows)]:
        log(f"=== {title} ===")
        log(header)
        for name, kw in SETTINGS:
            m, _, _ = run(SentimentAnalyzer(lexicon=lex, **kw), data)
            rows.append(m)
            log(f"{name:<26}{m['acc']:>9.3f}{m['f1_pos']:>10.3f}{m['f1_neg']:>10.3f}"
                f"{m['macro_f1']:>9.3f}{m['coverage']:>9.3f}{m['cancelled']:>8.3f}")
        log()

    # 규칙별 점검 문장 결과 (최종 분석기)
    final = SentimentAnalyzer(lexicon=lex)
    log("=== 규칙 점검용 문장: 최종 분석기 결과 ===")
    for text, y, rule_name in rule:
        r = final.analyze(text)
        pred = 1 if r.score > 0 else 0 if r.score < 0 else NEUTRAL_AS
        mark = "O" if pred == y else "X"
        log(f"[{mark}] {rule_name:<16} 점수 {r.score:+6.2f}  정답 {'긍정' if y else '부정'}  \"{text}\"")

    # NSMC 판정 유형별 분포 (중립 / 혼합 / 혼합 감성 포함 / 단일 극성)
    _, preds, results = run(final, nsmc)
    log()
    log("=== NSMC test: 최종 분석기 판정 유형별 분포 ===")
    groups = [("중립 (감성 단어 없음, 점수 0)", lambda r: not r.items),
              ("혼합 (긍정·부정 상쇄, 점수 0)", lambda r: r.label == "혼합"),
              ("긍정/부정 판정 + 혼합 감성 포함", lambda r: r.score != 0 and r.mixed),
              ("긍정/부정 판정, 한쪽 극성만", lambda r: r.score != 0 and not r.mixed)]
    for name, cond in groups:
        idx = [i for i, r in enumerate(results) if cond(r)]
        acc = sum(preds[i] == nsmc[i][1] for i in idx) / len(idx) if idx else 0.0
        log(f"{name:<30}{len(idx):>5}개 ({len(idx) / len(nsmc):5.1%})   이진 분류 정확도 {acc:.3f}")

    # NSMC 오분류 사례 (최종 분석기): 처음 30개를 분석 과정과 함께 저장
    errors = [(t, y) for (t, y), p in zip(nsmc, preds) if p != y]
    log()
    log(f"NSMC 오분류 {len(errors)}건 중 30건의 분석 과정을 {os.path.relpath(ERR_PATH, ROOT)}에 저장")
    with open(ERR_PATH, "w", encoding="utf-8") as f:
        for i, (t, y) in enumerate(errors[:30], 1):
            f.write(f"#{i}  정답: {'긍정' if y else '부정'}\n{format_trace(final.analyze(t))}\n\n")

    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(LOG_LINES) + "\n")
    plot([n for n, _ in SETTINGS], nsmc_rows, rule_rows)
    print(f"로그 저장: {os.path.relpath(LOG_PATH, ROOT)}, 그래프 저장: {os.path.relpath(FIG_PATH, ROOT)}")


if __name__ == "__main__":
    main()
