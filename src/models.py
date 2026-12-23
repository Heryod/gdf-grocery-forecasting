"""Core data structures (data contract) shared across the application."""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True, slots=True)
class CalendarDay:
    """Single calendar day loaded from M5 calendar.csv."""

    day_index: int
    day_id: str
    calendar_date: date
    wm_yr_wk: int  #! id important for assigning value to calendar.csv
    week_day_n: int  # ? 1 - saturday due to how walmart data is stored
    """number of day 1-7 (1 ~ saturday)"""
    weekday: str
    month: int
    year: int
    event_name_1: str | None
    event_type_1: str | None
    event_name_2: str | None
    event_type_2: str | None

    #!SNAP fields ~ intentionally excluded (for now)
    # snap_ca: bool
    # snap_tx: bool
    # snap_wi: bool

    def is_holiday(self) -> bool:
        """Return True if at least one calendar event occurs on this day."""
        has_event: bool = self.event_name_1 is not None or self.event_name_2 is not None
        return has_event


@dataclass(frozen=True, slots=True)
class ProductSeries:
    """Daily sales time series for a single product in a specific store."""

    series_id: str
    item_id: str
    dept_id: str
    store_id: str
    state_id: str
    daily_sales: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class GroceryDataset:
    """Container holding aligned calendar, sales, and weekly price records."""

    calendar: tuple[CalendarDay, ...]
    products: dict[str, ProductSeries]
    prices: dict[tuple[str, str, int], float]

    def get_price(self, store_id: str, item_id: str, wm_yr_wk: int) -> float | None:
        """Return the weekly sell price, or None if the item was not yet sold."""
        price_key: tuple[str, str, int] = (store_id, item_id, wm_yr_wk)
        return self.prices.get(price_key)

@dataclass(frozen=True, slots=True)
class ForecastResult:
    """Output contract produced by src/forecasting.py for a single product."""

    series_id: str
    model_name: str
    start_day_index: int
    predicted_sales: tuple[float, ...]
    history_days_used: int
    mae: float | None = None
    rmse: float | None = None
    wape: float | None = None
    mape: float | None = None