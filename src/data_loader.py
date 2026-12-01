"""Download and load the UCI SMS Spam Collection dataset."""
import io
import os
import urllib.request
import zipfile

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DATA_PATH = os.path.join(DATA_DIR, "SMSSpamCollection.tsv")

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
MIRROR_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"


def download_dataset() -> None:
    """Download the dataset from UCI, falling back to a GitHub mirror."""
    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        print(f"Downloading from UCI: {UCI_ZIP_URL}")
        with urllib.request.urlopen(UCI_ZIP_URL, timeout=30) as resp:
            with zipfile.ZipFile(io.BytesIO(resp.read())) as zf:
                raw = zf.read("SMSSpamCollection")
        with open(DATA_PATH, "wb") as f:
            f.write(raw)
    except Exception as exc:  # noqa: BLE001
        print(f"UCI download failed ({exc}); using GitHub mirror.")
        urllib.request.urlretrieve(MIRROR_URL, DATA_PATH)
    print(f"Saved dataset to {DATA_PATH}")


def load_dataset() -> pd.DataFrame:
    """Return a DataFrame with columns: label (ham/spam), message, target (0/1)."""
    if not os.path.exists(DATA_PATH):
        download_dataset()
    df = pd.read_csv(DATA_PATH, sep="\t", header=None, names=["label", "message"],
                     quoting=3, encoding="utf-8")
    df = df.dropna().drop_duplicates(subset="message").reset_index(drop=True)
    df["target"] = (df["label"] == "spam").astype(int)
    return df
