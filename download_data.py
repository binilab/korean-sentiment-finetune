"""NSMC(네이버 영화 리뷰 감성 데이터)를 data/에 내려받는다. 출처: https://github.com/e9t/nsmc (CC0)"""

from pathlib import Path
from urllib.request import urlretrieve

from common import DATA_DIR

BASE_URL = "https://raw.githubusercontent.com/e9t/nsmc/master/"


def main(data_dir: Path = DATA_DIR) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in ("ratings_train.txt", "ratings_test.txt"):
        path = data_dir / name
        if path.exists():
            print(f"{path} 이미 있음")
            continue
        urlretrieve(BASE_URL + name, path)
        print(f"{path} 받음")


if __name__ == "__main__":
    main()
