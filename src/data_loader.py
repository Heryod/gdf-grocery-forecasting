
import csv
from collections.abc import Collection
from dataclasses import dataclass
from datetime import date
from pathlib import Path

FOOD_DEPTS: frozenset[str] = frozenset({"FOODS_1", "FOODS_2", "FOODS_3"})

PriceKey = tuple[str, str, int]  # (store_id, item_id, wm_yr_wk)


@dataclass(frozen=True)
class CalendarDay:
    d: str
    date: date
    wm_yr_wk: int
    events: tuple[tuple[str, str], ...]  # (event_name, event_type)
    snap: dict[str, bool]  # state code -> SNAP day


@dataclass(frozen=True)
class SalesSeries:
    item_id: str
    dept_id: str
    store_id: str
    sales: list[int]  # sales[0] is d_1


def load_calendar(path: Path) -> dict[str, CalendarDay]:
    """Return calendar days keyed by day label (d_1, d_2, ...)."""
    calendar: dict[str, CalendarDay] = {}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            events: tuple[tuple[str, str], ...] = tuple(
                (row[f"event_name_{i}"], row[f"event_type_{i}"])
                for i in (1, 2)
                if row.get(f"event_name_{i}")
            )
            calendar[row["d"]] = CalendarDay(
                d=row["d"],
                date=date.fromisoformat(row["date"]),
                wm_yr_wk=int(row["wm_yr_wk"]),
                events=events,
                snap={s: row[f"snap_{s}"] == "1" for s in ("CA", "TX", "WI")},
            )
    return calendar


def load_sales(
    path: Path,
    stores: Collection[str] | None = None,
    depts: Collection[str] = FOOD_DEPTS,
) -> list[SalesSeries]:
    """Return daily sales for the chosen stores (None = all) and departments."""
    result: list[SalesSeries] = []
    with path.open(encoding="utf-8", newline="") as file:
        reader: csv.DictReader[str] = csv.DictReader(file)
        day_columns: list[str] = sorted(
            (c for c in reader.fieldnames or [] if c.startswith("d_")),
            key=lambda c: int(c[2:]),
        )
        for row in reader:
            if row["dept_id"] not in depts:
                continue
            if stores is not None and row["store_id"] not in stores:
                continue
            result.append(
                SalesSeries(
                    item_id=row["item_id"],
                    dept_id=row["dept_id"],
                    store_id=row["store_id"],
                    sales=[int(row[c]) for c in day_columns],
                )
            )
    return result


def load_prices(
    path: Path, products: Collection[tuple[str, str]]
) -> dict[PriceKey, float]:
    """Return weekly prices for the given (store_id, item_id) pairs.

    Weeks without a price are absent from the result (not zero).
    """
    wanted: set[tuple[str, str]] = set(products)
    prices: dict[PriceKey, float] = {}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if (row["store_id"], row["item_id"]) in wanted:
                key: PriceKey = (
                    row["store_id"],
                    row["item_id"],
                    int(row["wm_yr_wk"]),
                )
                prices[key] = float(row["sell_price"])
    return prices