"""모델을 내려받지 않고 아주 작은 모델로 학습·채점 흐름만 확인한다."""

import json

import pandas as pd
from transformers import BertTokenizerFast, ElectraConfig, ElectraForSequenceClassification

import analyze
import baseline
import train
from common import load_nsmc, load_splits, score

REVIEWS = [
    ("최고의 영화 강력 추천", 1),
    ("배우 연기가 너무 좋았다", 1),
    ("또 보고 싶다 재밌어요", 1),
    ("시간 아깝다 별로", 0),
    ("지루하고 재미없음", 0),
    ("돈 아까운 최악의 영화", 0),
]


def write_nsmc(data_dir, repeat: int) -> None:
    # 학습 데이터의 중복 문장은 지워지므로 번호를 붙여 모두 다른 문장으로 만든다.
    rows = [(i, f"{text} {i}", label) for i, (text, label) in enumerate(REVIEWS * repeat)]
    # 실제 파일처럼 빈 리뷰와 따옴표가 들어간 줄도 넣는다.
    rows += [(9998, "", 1), (9999, '"따옴표 리뷰', 0)]
    for name in ("train", "test"):
        lines = ["id\tdocument\tlabel"] + [f"{i}\t{text}\t{label}" for i, text, label in rows]
        (data_dir / f"ratings_{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_tiny_model(model_dir) -> None:
    chars = sorted({c for text, _ in REVIEWS for c in text if c != " "} | {'"', "따", "옴", "표"})
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + chars + [f"##{c}" for c in chars]
    vocab_file = model_dir / "vocab.txt"
    model_dir.mkdir(parents=True)
    vocab_file.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(vocab_file), do_lower_case=False).save_pretrained(model_dir)
    config = ElectraConfig(
        vocab_size=len(vocab),
        embedding_size=16,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        num_labels=2,
    )
    ElectraForSequenceClassification(config).save_pretrained(model_dir)


def test_load_nsmc_drops_empty_and_keeps_quotes(tmp_path):
    write_nsmc(tmp_path, repeat=1)
    df = load_nsmc("train", tmp_path)
    assert "" not in set(df["document"])
    assert '"따옴표 리뷰' in set(df["document"])


def test_splits_do_not_overlap(tmp_path):
    write_nsmc(tmp_path, repeat=5)
    train_df, valid_df, _ = load_splits(tmp_path)
    assert not set(train_df["document"]) & set(valid_df["document"])


def test_score_counts_confusion():
    result = score([0, 0, 1, 1], [0, 1, 1, 1])
    assert result["accuracy"] == 0.75
    assert result["confusion"] == [[1, 1], [0, 2]]


def test_baseline_runs(tmp_path):
    write_nsmc(tmp_path, repeat=5)
    result = baseline.run(data_dir=tmp_path, results_dir=tmp_path / "results")
    assert result["test"]["count"] == len(REVIEWS) * 5 + 1
    assert (tmp_path / "results" / "baseline_full.json").exists()


def test_train_and_analyze_with_tiny_model(tmp_path):
    write_nsmc(tmp_path, repeat=5)
    make_tiny_model(tmp_path / "tiny")
    results_dir = tmp_path / "results"

    result = train.train(
        model_name=str(tmp_path / "tiny"),
        data_dir=tmp_path,
        results_dir=results_dir,
        output_dir=tmp_path / "out",
        epochs=1,
        batch_size=4,
        log_every=1,
    )

    assert result["best_epoch"] == 1
    assert result["test"]["count"] == len(REVIEWS) * 5 + 1
    saved = json.loads((results_dir / "finetune.json").read_text())
    assert saved["settings"]["max_length"] == 64
    predictions = pd.read_csv(results_dir / "test_predictions.csv")
    assert set(predictions.columns) == {"id", "document", "label", "pred", "prob_positive"}

    report = analyze.write_report(results_dir)
    assert "테스트 오답 분석" in report.read_text(encoding="utf-8")
