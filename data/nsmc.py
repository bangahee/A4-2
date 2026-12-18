"""
data/nsmc.py
============
네이버 영화 리뷰 감성 데이터(NSMC)를 내려받고, 평가용 데이터를 나눕니다.

출처: https://github.com/e9t/nsmc  (ratings_test.txt, 50,000개, 긍정 1 / 부정 0)

데이터 분할 (모두 ratings_test.txt에서 겹치지 않게 뽑음, 기본 시드 42)
    dev  : 1,000개 (긍정 500 / 부정 500)  규칙과 감성 사전을 다듬을 때만 사용
    test : 1,000개 (긍정 500 / 부정 500)  최종 성능 보고에만 사용 (규칙 수정에 사용하지 않음)
    pool : 나머지                          보너스 실험(TF-IDF 학습 데이터)에서 사용

규칙 기반 방법도 "사람이 데이터를 보고 규칙을 고치는 학습"을 하므로, 규칙을 고칠 때
본 데이터(dev)와 성능을 보고하는 데이터(test)를 분리해야 과대평가를 막을 수 있습니다.
"""

import random

from ._download import fetch

URL = "https://raw.githubusercontent.com/e9t/nsmc/master/ratings_test.txt"


def load_nsmc():
    """[(id, 문장, 레이블), ...]. 내용이 비어 있는 리뷰는 제외합니다."""
    path = fetch(URL, "ratings_test.txt")
    rows = []
    with open(path, encoding="utf-8") as f:
        next(f)                                       # 헤더: id  document  label
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3 or not parts[1].strip():
                continue
            rows.append((parts[0], parts[1].strip(), int(parts[2])))
    return rows


def make_splits(seed=42, n_dev=1000, n_test=1000):
    """긍정/부정이 같은 수가 되도록 dev, test를 뽑고 나머지를 pool로 반환합니다."""
    rows = load_nsmc()
    rng = random.Random(seed)
    pos = [r for r in rows if r[2] == 1]
    neg = [r for r in rows if r[2] == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    hd, ht = n_dev // 2, n_test // 2
    dev = pos[:hd] + neg[:hd]
    test = pos[hd:hd + ht] + neg[hd:hd + ht]
    pool = pos[hd + ht:] + neg[hd + ht:]
    for part in (dev, test, pool):
        rng.shuffle(part)
    return dev, test, pool
