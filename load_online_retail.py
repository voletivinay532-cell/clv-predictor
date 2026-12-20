"""Download and clean the UCI Online Retail dataset into this app's transaction schema.

    python load_online_retail.py            # downloads, cleans, writes data/online_retail_transactions.csv
    python load_online_retail.py --zip path/to/online+retail.zip   # use a file you already have

The dataset is the UCI Machine Learning Repository's "Online Retail" set: every
transaction line from a UK online gift retailer between 01/12/2010 and 09/12/2011.
Source: https://archive.ics.uci.edu/dataset/352/online+retail (4,338 customers,
541,909 lines, 23 MB as .xlsx inside the zip).

Cleaning, and why:
  * rows without a Customer ID are dropped - they cannot be attributed to a customer
  * cancelled invoices (InvoiceNo starting with "C") are dropped - they are refunds
  * Quantity <= 0 and UnitPrice <= 0 are dropped - returns, write-offs and errors
  * amount = Quantity x UnitPrice, per line
  * exact duplicate rows are dropped

The output has exactly the columns the app and the evaluation use:
customer_id, transaction_date, amount.
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATASET_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
XLSX_NAME = "Online Retail.xlsx"
OUT_PATH = Path("data/online_retail_transactions.csv")


def download_zip(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 1_000_000:
        print(f"using cached download: {destination}")
        return destination
    print(f"downloading {DATASET_URL}")
    with urllib.request.urlopen(DATASET_URL, timeout=120) as response, destination.open("wb") as handle:
        handle.write(response.read())
    print(f"saved {destination} ({destination.stat().st_size / 1e6:.1f} MB)")
    return destination


def read_raw(zip_path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as archive:
        name = next((n for n in archive.namelist() if n.lower().endswith(".xlsx")), None)
        if name is None:
            raise SystemExit(f"no .xlsx inside {zip_path}")
        with archive.open(name) as handle:
            payload = handle.read()
    print(f"reading {name} ({len(payload) / 1e6:.1f} MB)")
    return pd.read_excel(io.BytesIO(payload), dtype={"InvoiceNo": str, "StockCode": str})


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    required = {"InvoiceNo", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID"}
    missing = required - set(raw.columns)
    if missing:
        raise SystemExit(f"unexpected columns, missing {sorted(missing)}")

    frame = raw.dropna(subset=["CustomerID"]).copy()
    dropped_no_customer = len(raw) - len(frame)

    frame["InvoiceNo"] = frame["InvoiceNo"].astype(str)
    cancelled = frame["InvoiceNo"].str.upper().str.startswith("C")
    dropped_cancelled = int(cancelled.sum())
    frame = frame[~cancelled]

    bad_quantity = frame["Quantity"] <= 0
    bad_price = frame["UnitPrice"] <= 0
    dropped_quantity = int(bad_quantity.sum())
    dropped_price = int(bad_price.sum())
    frame = frame[~(bad_quantity | bad_price)]

    frame["customer_id"] = frame["CustomerID"].astype(int).astype(str)
    frame["transaction_date"] = pd.to_datetime(frame["InvoiceDate"])
    frame["amount"] = (frame["Quantity"] * frame["UnitPrice"]).round(2)

    clean_frame = frame[["customer_id", "transaction_date", "amount"]].drop_duplicates()
    clean_frame = clean_frame.sort_values("transaction_date").reset_index(drop=True)

    print(
        "dropped: "
        f"{dropped_no_customer:,} lines without a customer id, "
        f"{dropped_cancelled:,} cancelled invoices, "
        f"{dropped_quantity:,} non-positive quantities, "
        f"{dropped_price:,} non-positive prices"
    )
    return clean_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", help="use this zip instead of downloading")
    parser.add_argument("--out", default=str(OUT_PATH), help=f"output CSV (default {OUT_PATH})")
    args = parser.parse_args()

    zip_path = Path(args.zip) if args.zip else download_zip(Path("data/cache/online_retail.zip"))
    raw = read_raw(zip_path)
    clean_frame = clean(raw)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    clean_frame.to_csv(out, index=False, date_format="%Y-%m-%d %H:%M:%S")

    span = clean_frame["transaction_date"]
    print()
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"  {len(clean_frame):,} transactions, {clean_frame['customer_id'].nunique():,} customers")
    print(f"  {span.min():%d %b %Y} to {span.max():%d %b %Y}, total revenue {clean_frame['amount'].sum():,.0f}")
    print()
    print("next:")
    print(f"  python evaluation.py --csv {out}")
    print("  or upload it in the app: streamlit run app.py -> Upload CSV")


if __name__ == "__main__":
    sys.exit(main())
