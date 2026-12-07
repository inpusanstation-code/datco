"""공개 데이터 받기: `uv run python scripts/download_data.py`"""

from mqc.data import ai4i

if __name__ == "__main__":
    path = ai4i.download()
    df = ai4i.load(path)
    print(f"saved {path} sha256={ai4i.sha256(path)}")
    print(ai4i.label_quirks(df))
