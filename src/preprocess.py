"""Text cleaning for SMS messages."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
CURRENCY_RE = re.compile(r"[£$€₹]")
PHONE_RE = re.compile(r"\b\d{5,}\b")
NUM_RE = re.compile(r"\d+")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")


def clean_text(text: str) -> str:
    """Lowercase, normalise URLs/currency/phones/numbers, drop punctuation and stopwords."""
    text = str(text).lower()
    text = URL_RE.sub(" urltoken ", text)
    text = CURRENCY_RE.sub(" currencytoken ", text)
    text = PHONE_RE.sub(" phonetoken ", text)
    text = NUM_RE.sub(" numtoken ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    tokens = [t for t in text.split() if t not in ENGLISH_STOP_WORDS and len(t) > 1]
    return " ".join(tokens)
