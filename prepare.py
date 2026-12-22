"""Optional rebuild of the anonymized English modelling table from the public CSV."""
import re
import sys
from pathlib import Path

import pandas as pd
from nltk.tokenize import RegexpTokenizer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "tickets.csv.gz"
QUEUES = {
    "Technical Support": "Technical", "IT Support": "Technical",
    "Product Support": "Technical", "Customer Service": "Customer care",
    "General Inquiry": "Customer care", "Billing and Payments": "Billing",
    "Service Outages and Maintenance": "Outages",
    "Returns and Exchanges": "Returns", "Sales and Pre-Sales": "Sales",
    "Human Resources": "HR",
}
# Keep negations and urgency words. No downloaded NLTK resources are needed.
STOP = set("""
a an and are as at be been by can could dear for from has have hello hi hope
i in is it its kind me my of on or our please regards sincerely team thank
thanks that the their this to us was we were will with would you your
""".split())
TOKENIZER = RegexpTokenizer(r"[a-z]{2,}")
MASK = r"https?://\S+|\S+@\S+|<[^>]*>|\\[nrt]|\b[a-z]*\d[\da-z-]*\b"


def clean(text):
    """Remove common placeholders, identifiers and function words before vectorizing."""
    text = re.sub(MASK, " ", str(text).lower())
    return " ".join(word for word in TOKENIZER.tokenize(text) if word not in STOP)


def prepare(source):
    fields = ["language", "subject", "body", "queue", "priority"]
    raw = pd.read_csv(source, usecols=fields, keep_default_na=False)
    en = raw.loc[raw.language == "en"].copy()
    en["text"] = (en.subject + " " + en.body).map(clean)
    en["category"] = en.queue.map(QUEUES)
    if en.category.isna().any() or not en.priority.isin(["high", "medium", "low"]).all():
        raise ValueError("Unexpected labels. Inspect the source version first.")
    # Drop all copies of ambiguous duplicate inputs before splitting.
    table = en.loc[en.text.str.len() > 0, ["text", "category", "priority"]]
    table = table.drop_duplicates("text", keep=False).reset_index(drop=True)
    print(f"{len(raw):,} source rows, {len(en):,} English, {len(table):,} retained")
    table.to_csv(DATA, index=False, compression={"method": "gzip", "mtime": 0})
    return table


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python prepare.py "path/to/original.csv"')
    prepare(sys.argv[1])
