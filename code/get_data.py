"""Download the ULB and PaySim datasets, verify their checksums and save them as parquet in data/."""
import hashlib
import io
import urllib.request

import pandas as pd

from common import DATA_DIR

SOURCES = {
    "creditcard": ("https://api.openml.org/data/v1/download/1673544",
                   "fdaf12730dc1fc426f318b71349f24f5c5fd00aa1152940be7e7509ae3d89d2a"),
    "paysim": ("https://huggingface.co/datasets/vitaliy-sharandin/synthetic-fraud-detection/resolve/main/"
               "PS_20174392719_1491204439457_log.csv",
               "16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b"),
}


def download(name):
    url, sha256 = SOURCES[name]
    raw = DATA_DIR / ("creditcard.arff" if name == "creditcard" else "paysim.csv")
    if not raw.exists():
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, raw)
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"{raw.name}: checksum {digest} does not match {sha256}")
    return raw


def read_arff(path):
    header, body = path.read_text().split("@data", 1)
    cols = [line.split()[1] for line in header.splitlines() if line.lower().startswith("@attribute")]
    df = pd.read_csv(io.StringIO(body), header=None, names=cols, quotechar="'", float_precision="round_trip")
    df["Class"] = df["Class"].astype(int)
    return df


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    read_arff(download("creditcard")).to_parquet(DATA_DIR / "creditcard.parquet")
    pd.read_csv(download("paysim")).to_parquet(DATA_DIR / "paysim.parquet")
    print(f"Data written to {DATA_DIR}")
