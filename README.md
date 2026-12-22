# 한국어 영화 리뷰 감성 분류

네이버 영화 리뷰([NSMC](https://github.com/e9t/nsmc))로 [KoELECTRA-small](https://huggingface.co/monologg/koelectra-small-v3-discriminator)을 파인튜닝해서 긍정과 부정을 나눴습니다. Hugging Face Trainer 없이 PyTorch로 학습 루프를 짰고, 간단한 방법(TF-IDF + 로지스틱 회귀)보다 얼마나 나은지 비교했습니다.

| 방법 | 학습 문장 | 정확도 | 학습 시간 |
| --- | ---: | ---: | ---: |
| TF-IDF + 로지스틱 회귀 | 36,000 | 85.0% | 3초 |
| TF-IDF + 로지스틱 회귀 | 131,563 | 86.8% | 13초 |
| KoELECTRA-small 2에폭 | 36,000 | 86.7% | 35분 |

같은 데이터로는 파인튜닝이 1.7%p 높았습니다. 그런데 TF-IDF에 전체 데이터를 다 주니 거의 같아졌습니다. GPU가 없어서 CPU로 돌리느라 데이터를 줄여서 썼는데, 전체 데이터로 학습하면 차이가 날지는 아직 확인하지 못했습니다.

## 틀린 문장

모델이 확신했는데 틀린 문장을 보니 정답이 이상한 경우가 많았습니다. "완전 재밌어요"가 부정으로, "잼없다"가 긍정으로 되어 있었습니다. NSMC는 별점으로 정답을 붙여서 글과 별점이 안 맞는 리뷰가 섞인 것 같습니다.

모델이 진짜로 틀린 것도 있습니다. "돈이 하나도 안 아까움"을 부정이라고 했고, 다른 사람의 나쁜 평가에 반박하는 리뷰도 부정으로 봤습니다. [틀린 문장 모음](results/오답-분석.md)

## 실행

```sh
uv sync
uv run python download_data.py                       # NSMC 받기
uv run python baseline.py --train-size 40000         # TF-IDF
uv run python train.py --train-size 40000 --epochs 2 # 파인튜닝
uv run python analyze.py                             # 틀린 문장 보기
uv run pytest -q
```

학습 설정과 데이터 처리는 [자세한 기록](docs/자세한-기록.md)에 있습니다.
