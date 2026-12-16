"""테스트 예측 결과에서 틀린 문장을 뽑아 정리한다.

train.py가 만든 results/test_predictions.csv를 읽어서 results/오답-분석.md를 쓴다.
"""

import re
from pathlib import Path

import pandas as pd

from common import RESULTS_DIR, score

LENGTH_BINS = [(1, 10), (11, 30), (31, 60), (61, 1000)]
# 리뷰 원문에 욕설이 섞여 있어서 보고서에 옮길 때만 가린다.
PROFANITY = re.compile(r"존나|졸라|씨발|시발|ㅅㅂ|개새끼|병신")


def length_table(df: pd.DataFrame) -> list[str]:
    lines = ["| 리뷰 길이(글자) | 문장 수 | 정확도 |", "| --- | ---: | ---: |"]
    lengths = df["document"].str.len()
    for low, high in LENGTH_BINS:
        part = df[(lengths >= low) & (lengths <= high)]
        label = f"{low}자 이상" if high >= 1000 else f"{low}~{high}자"
        if part.empty:
            continue
        acc = (part["label"] == part["pred"]).mean()
        lines.append(f"| {label} | {len(part):,} | {acc:.1%} |")
    return lines


def example_table(rows: pd.DataFrame) -> list[str]:
    lines = ["| 리뷰 | 정답 | 긍정 확률 |", "| --- | --- | ---: |"]
    for row in rows.itertuples():
        text = PROFANITY.sub(lambda m: "\\*" * len(m.group()), row.document).replace("|", "\\|")
        lines.append(f"| {text} | {'긍정' if row.label else '부정'} | {row.prob_positive:.2f} |")
    return lines


def write_report(results_dir: Path = RESULTS_DIR, examples: int = 10) -> Path:
    df = pd.read_csv(results_dir / "test_predictions.csv")
    wrong = df[df["label"] != df["pred"]]
    result = score(df["label"], df["pred"])
    (tn, fp), (fn, tp) = result["confusion"]

    # 모델이 가장 확신했는데 틀린 문장부터 본다.
    false_pos = wrong[wrong["label"] == 0].sort_values("prob_positive", ascending=False).head(examples)
    false_neg = wrong[wrong["label"] == 1].sort_values("prob_positive").head(examples)

    lines = [
        "# 테스트 오답 분석",
        "",
        f"테스트 {len(df):,}문장 중 {len(wrong):,}문장을 틀렸습니다(정확도 {result['accuracy']:.1%}).",
        "",
        "| | 부정으로 예측 | 긍정으로 예측 |",
        "| --- | ---: | ---: |",
        f"| 정답 부정 | {tn:,} | {fp:,} |",
        f"| 정답 긍정 | {fn:,} | {tp:,} |",
        "",
        "## 리뷰 길이별 정확도",
        "",
        *length_table(df),
        "",
        f"## 부정 리뷰를 긍정으로 강하게 예측한 {len(false_pos)}개",
        "",
        *example_table(false_pos),
        "",
        f"## 긍정 리뷰를 부정으로 강하게 예측한 {len(false_neg)}개",
        "",
        *example_table(false_neg),
        "",
    ]
    path = results_dir / "오답-분석.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(write_report())
