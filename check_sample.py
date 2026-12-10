import csv
from itertools import islice
from pathlib import Path
from src.data_loader import load_calendar, load_sales, load_prices


def print_rows(path: Path, rows: int = 15, columns: int = 10) -> None:
    print(f"\n--- {path.name} ---")
    with path.open(encoding="utf-8", newline="") as file:
        for row in islice(csv.reader(file), rows + 1):  # +1 for header
            print(", ".join(row[:columns]))


sample = Path("data/sample")
calendar_file = sample / "calendar.csv"
sales_file = next(sample.glob("sales*.csv"))
prices_file = sample / "sell_prices.csv"

for path in (calendar_file, sales_file, prices_file):
    print_rows(path)

calendar = load_calendar(calendar_file)
sales = load_sales(sales_file)
prices = load_prices(prices_file, [(s.store_id, s.item_id) for s in sales])
print(len(calendar), "days,", len(sales), "series,", len(prices), "prices")