"""KoELECTRA-small을 NSMC 영화 리뷰 감성 분류(부정 0 / 긍정 1)로 파인튜닝한다.

Trainer를 쓰지 않고 학습 루프를 직접 작성했다. 에폭마다 검증 정확도를 보고
가장 좋은 체크포인트로 테스트 데이터를 한 번 채점한다.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from common import DATA_DIR, RESULTS_DIR, ROOT, SEED, load_splits, score, set_seed

MODEL_NAME = "monologg/koelectra-small-v3-discriminator"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_loader(tokenizer, texts, labels, max_length: int, batch_size: int, shuffle: bool) -> DataLoader:
    # 배치마다 그 배치에서 가장 긴 문장 길이로만 패딩한다(전부 max_length로 채우는 것보다 빠름).
    def collate(batch):
        batch_texts, batch_labels = zip(*batch, strict=True)
        encoded = tokenizer(
            list(batch_texts), truncation=True, max_length=max_length, padding=True, return_tensors="pt"
        )
        encoded["labels"] = torch.tensor(batch_labels)
        return encoded

    pairs = list(zip(texts, labels, strict=True))
    generator = torch.Generator().manual_seed(SEED)
    return DataLoader(pairs, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=generator)


@torch.no_grad()
def predict(model, loader, device) -> tuple[list[int], list[float]]:
    model.eval()
    preds, probs = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        logits = model(**batch).logits
        positive = torch.softmax(logits, dim=-1)[:, 1]
        preds += logits.argmax(dim=-1).tolist()
        probs += positive.tolist()
    return preds, probs


def train(
    model_name: str = MODEL_NAME,
    data_dir: Path = DATA_DIR,
    results_dir: Path = RESULTS_DIR,
    output_dir: Path = ROOT / "outputs" / "koelectra-small-nsmc",
    train_size: int | None = None,
    epochs: int = 2,
    batch_size: int = 32,
    lr: float = 1e-4,
    max_length: int = 64,
    log_every: int = 200,
    model_label: str | None = None,
) -> dict:
    set_seed(SEED)
    device = pick_device()

    train_df, valid_df, test_df = load_splits(data_dir, train_size)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)

    train_loader = make_loader(tokenizer, train_df["document"], train_df["label"], max_length, batch_size, True)
    valid_loader = make_loader(tokenizer, valid_df["document"], valid_df["label"], max_length, batch_size * 2, False)
    test_loader = make_loader(tokenizer, test_df["document"], test_df["label"], max_length, batch_size * 2, False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)

    history = []
    best_acc = -1.0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            running += loss.item()
            if step % log_every == 0:
                elapsed = time.perf_counter() - started
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss {running / log_every:.4f} ({elapsed:.0f}s)")
                running = 0.0

        valid_preds, _ = predict(model, valid_loader, device)
        valid_score = score(valid_df["label"], valid_preds)
        history.append({"epoch": epoch, "valid": valid_score, "elapsed_seconds": round(time.perf_counter() - started)})
        print(f"epoch {epoch} 검증 정확도 {valid_score['accuracy']:.4f}")

        if valid_score["accuracy"] > best_acc:
            best_acc = valid_score["accuracy"]
            output_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
    train_seconds = time.perf_counter() - started

    # 검증 정확도가 가장 높았던 체크포인트로 테스트를 한 번만 채점한다.
    model = AutoModelForSequenceClassification.from_pretrained(output_dir).to(device)
    test_started = time.perf_counter()
    test_preds, test_probs = predict(model, test_loader, device)
    test_seconds = time.perf_counter() - test_started

    best_epoch = max(history, key=lambda h: h["valid"]["accuracy"])["epoch"]
    result = {
        # 모델을 로컬 폴더에서 읽었을 때도 결과에는 Hugging Face 이름을 남긴다.
        "model": model_label or model_name,
        "device": device.type,
        "threads": torch.get_num_threads() if device.type == "cpu" else None,
        "params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
        "train_count": len(train_df),
        "settings": {"epochs": epochs, "batch_size": batch_size, "lr": lr, "max_length": max_length, "seed": SEED},
        "history": history,
        "best_epoch": best_epoch,
        "train_seconds": round(train_seconds),
        "test": score(test_df["label"], test_preds),
        "test_sentences_per_second": round(len(test_df) / test_seconds, 1),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "finetune.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    pd.DataFrame(
        {
            "id": test_df["id"],
            "document": test_df["document"],
            "label": test_df["label"],
            "pred": test_preds,
            "prob_positive": [round(p, 4) for p in test_probs],
        }
    ).to_csv(results_dir / "test_predictions.csv", index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_NAME, help="Hugging Face 모델 이름 또는 내려받은 폴더")
    parser.add_argument("--model-label", help="--model에 폴더를 줬을 때 결과에 남길 모델 이름")
    parser.add_argument("--train-size", type=int, help="학습 데이터 일부만 쓸 때 문장 수")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=64)
    args = parser.parse_args()
    result = train(
        model_name=args.model,
        model_label=args.model_label,
        train_size=args.train_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_length=args.max_length,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
