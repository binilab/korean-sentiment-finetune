"""파인튜닝과 비교할 기준선: 글자 n-gram TF-IDF + 로지스틱 회귀."""

import argparse
import json
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from common import DATA_DIR, RESULTS_DIR, load_splits, score


def run(data_dir: Path = DATA_DIR, results_dir: Path = RESULTS_DIR, train_size: int | None = None) -> dict:
    train, valid, test = load_splits(data_dir, train_size)

    # 띄어쓰기가 엉망인 리뷰가 많아서 단어보다 글자 단위가 낫다.
    model = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=2, sublinear_tf=True),
        # C는 따로 튜닝하지 않고 기본값(1.0)보다 규제를 조금 약하게만 줬다.
        LogisticRegression(max_iter=1000, C=2.0),
    )
    started = time.perf_counter()
    model.fit(train["document"], train["label"])
    train_seconds = time.perf_counter() - started

    result = {
        "model": "TF-IDF(char 1~3gram) + LogisticRegression",
        "train_count": len(train),
        "train_seconds": round(train_seconds, 1),
        "valid": score(valid["label"], model.predict(valid["document"])),
        "test": score(test["label"], model.predict(test["document"])),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    # 파인튜닝과 같은 데이터 크기로도 비교하려고 크기별로 파일을 나눈다.
    name = f"baseline_train{train_size}.json" if train_size else "baseline_full.json"
    (results_dir / name).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, help="학습 데이터 일부만 쓸 때 문장 수")
    args = parser.parse_args()
    result = run(train_size=args.train_size)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
