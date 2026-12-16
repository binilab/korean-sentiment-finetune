"""NSMC 데이터 읽기, 데이터 나누기, 채점에 같이 쓰는 함수."""

from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def load_nsmc(name: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """ratings_train.txt, ratings_test.txt를 읽는다. 빈 리뷰는 뺀다."""
    path = data_dir / f"ratings_{name}.txt"
    # 리뷰에 따옴표가 섞여 있어서 quoting=3(QUOTE_NONE)으로 읽어야 줄이 안 밀린다.
    df = pd.read_csv(path, sep="\t", quoting=3, dtype={"document": str})
    df["document"] = df["document"].fillna("").str.strip()
    df = df[df["document"] != ""]
    return df.reset_index(drop=True)


def load_splits(data_dir: Path = DATA_DIR, train_size: int | None = None, seed: int = SEED):
    """학습 데이터를 학습 90%와 검증 10%로 나누고, 테스트 데이터는 그대로 둔다.

    학습 데이터 안에서 같은 문장이 반복되면 하나만 남긴다.
    검증 점수로 에폭을 고르고, 테스트는 마지막에 한 번만 본다.
    """
    train = load_nsmc("train", data_dir).drop_duplicates("document")
    test = load_nsmc("test", data_dir)
    if train_size is not None and train_size < len(train):
        train = train.sample(n=train_size, random_state=seed)
    train, valid = train_test_split(
        train, test_size=0.1, random_state=seed, stratify=train["label"]
    )
    return train.reset_index(drop=True), valid.reset_index(drop=True), test


def score(labels, preds) -> dict:
    labels, preds = list(labels), list(preds)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
        "count": len(labels),
        # 행: 정답(부정, 긍정), 열: 예측(부정, 긍정)
        "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }
