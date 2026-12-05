"""Load M5 calendar, sales, and price records from CSV files."""

import csv
from collections.abc import Iterator
from datetime import date
from pathlib import Path

from .models import CalendarDay, ProductSeries

FOOD_DEPARTMENT_PREFIX: str = "FOODS_"


def _optional_text(value: str) -> str | None:
    """Return non-empty CSV text, or None for an empty cell."""
    return value or None


def load_calendar(calendar_path: Path) -> tuple[CalendarDay, ...]:
    """Load calendar days and their event fields."""
    calendar_days: list[CalendarDay] = []

    with calendar_path.open(mode="r", encoding="utf-8", newline="") as csv_file:
        reader: Iterator[list[str]] = csv.reader(csv_file)
        header: list[str] = next(reader)

        date_index: int = header.index("date")
        week_index: int = header.index("wm_yr_wk")
        weekday_index: int = header.index("weekday")
        weekday_number_index: int = header.index("wday")
        month_index: int = header.index("month")
        year_index: int = header.index("year")
        day_id_index: int = header.index("d")
        event_name_index: int = header.index("event_name_1")
        event_type_index: int = header.index("event_type_1")
        event_name_2_index: int = header.index("event_name_2")
        event_type_2_index: int = header.index("event_type_2")

        for row in reader:
            day_id: str = row[day_id_index]
            day_index: int = int(day_id.removeprefix("d_"))
            calendar_date: date = date.fromisoformat(row[date_index])
            calendar_day: CalendarDay = CalendarDay(
                day_index=day_index,
                day_id=day_id,
                calendar_date=calendar_date,
                wm_yr_wk=int(row[week_index]),
                week_day_n=int(row[weekday_number_index]),
                weekday=row[weekday_index],
                month=int(row[month_index]),
                year=int(row[year_index]),
                event_name_1=_optional_text(row[event_name_index]),
                event_type_1=_optional_text(row[event_type_index]),
                event_name_2=_optional_text(row[event_name_2_index]),
                event_type_2=_optional_text(row[event_type_2_index]),
            )
            calendar_days.append(calendar_day)

    return tuple(calendar_days)


def load_sales(sales_path: Path, store_id: str) -> dict[str, ProductSeries]:
    """Load FOODS department sales for one store, keyed by sales series ID."""
    products: dict[str, ProductSeries] = {}

    with sales_path.open(mode="r", encoding="utf-8", newline="") as csv_file:
        reader: Iterator[list[str]] = csv.reader(csv_file)
        header: list[str] = next(reader)

        series_id_index: int = header.index("id")
        item_id_index: int = header.index("item_id")
        department_id_index: int = header.index("dept_id")
        store_id_index: int = header.index("store_id")
        state_id_index: int = header.index("state_id")
        day_indices: list[int] = [
            index for index, column in enumerate(header) if column.startswith("d_")
        ]

        if not day_indices:
            raise ValueError(f"No daily sales columns found in {sales_path}")

        for row in reader:
            if row[store_id_index] != store_id:
                continue
            department_id: str = row[department_id_index]
            if not department_id.startswith(FOOD_DEPARTMENT_PREFIX):
                continue

            series_id: str = row[series_id_index]
            product: ProductSeries = ProductSeries(
                series_id=series_id,
                item_id=row[item_id_index],
                dept_id=department_id,
                store_id=row[store_id_index],
                state_id=row[state_id_index],
                daily_sales=tuple(int(row[index]) for index in day_indices),
            )
            products[series_id] = product

    return products


def load_prices(
    prices_path: Path,
    store_id: str,
    item_ids: set[str],
) -> dict[tuple[str, str, int], float]:
    """Load weekly prices for selected items at one store."""
    prices: dict[tuple[str, str, int], float] = {}

    with prices_path.open(mode="r", encoding="utf-8", newline="") as csv_file:
        reader: Iterator[list[str]] = csv.reader(csv_file)
        header: list[str] = next(reader)

        store_id_index: int = header.index("store_id")
        item_id_index: int = header.index("item_id")
        week_index: int = header.index("wm_yr_wk")
        sell_price_index: int = header.index("sell_price")

        for row in reader:
            item_id: str = row[item_id_index]
            if row[store_id_index] != store_id or item_id not in item_ids:
                continue

            price_key: tuple[str, str, int] = (
                row[store_id_index],
                item_id,
                int(row[week_index]),
            )
            prices[price_key] = float(row[sell_price_index])

    return prices
