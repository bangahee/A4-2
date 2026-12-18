"""
data/_download.py
=================
데이터 파일을 datasets/ 폴더에 내려받는 공통 함수입니다. 이미 있으면 건너뜁니다.
"""

import os
import urllib.request

DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets")


def fetch(url, fname, root=DATASET_DIR):
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, fname)
    if not os.path.exists(path):
        print(f"{fname} 다운로드 중 ... ({url})")
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as e:
            if os.path.exists(path):
                os.remove(path)
            raise RuntimeError(f"{fname} 다운로드 실패: {e}") from e
    return path
