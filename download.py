"""Download one snapshot of BTC options from the public Deribit API."""
import json
import sys
import time
import urllib.request
from pathlib import Path

RAW = Path(__file__).parent / "data" / "raw"
BASE = "https://www.deribit.com/api/v2/public/"


def get(method, **params):
    query = "&".join(f"{k}={v}" for k, v in params.items())
    req = urllib.request.Request(BASE + method + "?" + query, headers={"User-Agent": "vol-surface-check"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    if (RAW / "book_summary.json").exists() and "--refresh" not in sys.argv:
        print("snapshot already in data/raw, keeping it (use --refresh to download a new one)")
    else:
        book = get("get_book_summary_by_currency", currency="BTC", kind="option")
        time.sleep(1)
        inst = get("get_instruments", currency="BTC", kind="option", expired="false")
        json.dump(book, open(RAW / "book_summary.json", "w"))
        json.dump(inst, open(RAW / "instruments.json", "w"))
        print(len(book["result"]), "book rows,", len(inst["result"]), "instruments")
