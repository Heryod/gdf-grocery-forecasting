# Using the data loader

Start with `data/sample/` for quick tests; switch to
`data/raw/` to verify against the full dataset.

```python
from pathlib import Path

from src import CalendarDay, ProductSeries, load_calendar, load_prices, load_sales

data_dir: Path = Path("data") / "sample"  # Use Path("data") / "raw" for full data.
store_id: str = "CA_1"

calendar: tuple[CalendarDay, ...] = load_calendar(data_dir / "calendar.csv")
products: dict[str, ProductSeries] = load_sales(
    data_dir / "sales_train_evaluation.csv",
    store_id,
)
item_ids: set[str] = {product.item_id for product in products.values()}
prices: dict[tuple[str, str, int], float] = load_prices(
    data_dir / "sell_prices.csv",
    store_id,
    item_ids,
)

assert calendar and products and prices
print(f"{len(calendar)} days, {len(products)} products, {len(prices)} prices")
```

`calendar` is a tuple of `CalendarDay` records, `products` maps sales~series IDs to
`ProductSeries`, and `prices` maps `(store_id, item_id, week_id)` to a price. Sales are
filtered to the chosen store and `FOODS_*` departments; prices are filtered to that store
and the selected products.

Run the tests:

```bash
python3 -m unittest discover -s tests
```