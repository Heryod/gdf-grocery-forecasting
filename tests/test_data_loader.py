"""Tests for loading M5 calendar, sales, and price CSV data."""

import csv
import logging
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import CalendarDay, ProductSeries, load_calendar, load_prices, load_sales

TEST_LOGGER: logging.Logger = logging.getLogger(f"{__name__}.console")
TEST_LOGGER.setLevel(logging.INFO)
TEST_LOGGER.propagate = False
LOG_HANDLER: logging.StreamHandler = logging.StreamHandler()
LOG_HANDLER.setFormatter(
    logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
)
TEST_LOGGER.addHandler(LOG_HANDLER)


class TestDataLoader(unittest.TestCase):
    """Verify CSV parsing and filtering for each loader."""

    def setUp(self) -> None:
        self.temp_dir: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        self.data_dir: Path = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def write_csv(self, filename: str, rows: list[list[str]]) -> Path:
        """Write fixture rows to a UTF-8 CSV and return its path."""
        file_path: Path = self.data_dir / filename
        with file_path.open(mode="w", encoding="utf-8", newline="") as csv_file:
            csv.writer(csv_file).writerows(rows)
        return file_path

    def test_load_sample_then_raw_data(self) -> None:
        """Load and validate both bundled datasets, logging each check."""
        project_root: Path = Path(__file__).resolve().parents[1]
        data_dirs: tuple[Path, ...] = (
            project_root / "data" / "sample",
            project_root / "data" / "raw",
        )
        store_id: str = "CA_1"
        load_summaries: list[str] = []

        for data_dir in data_dirs:
            TEST_LOGGER.info("Loading dataset from %s for store %s", data_dir, store_id)
            calendar_days: tuple[CalendarDay, ...] = load_calendar(
                data_dir / "calendar.csv"
            )
            TEST_LOGGER.info("Loaded %d calendar days", len(calendar_days))
            products: dict[str, ProductSeries] = load_sales(
                data_dir / "sales_train_evaluation.csv",
                store_id,
            )
            TEST_LOGGER.info("Loaded %d matching sales products", len(products))
            item_ids: set[str] = {product.item_id for product in products.values()}
            prices: dict[tuple[str, str, int], float] = load_prices(
                data_dir / "sell_prices.csv",
                store_id,
                item_ids,
            )
            TEST_LOGGER.info("Loaded %d prices for selected items", len(prices))

            self.assertTrue(calendar_days, f"No calendar rows loaded from {data_dir}")
            self.assertTrue(products, f"No products loaded from {data_dir}")
            self.assertTrue(prices, f"No prices loaded from {data_dir}")
            self.assertTrue(
                all(product.store_id == store_id for product in products.values())
            )
            self.assertTrue(
                all(
                    product.dept_id.startswith("FOODS_")
                    for product in products.values()
                )
            )
            self.assertTrue(
                all(
                    price_key[0] == store_id and price_key[1] in item_ids
                    for price_key in prices
                )
            )
            load_summary: str = (
                f"{data_dir.name}: {len(calendar_days)} calendar days, "
                f"{len(products)} products, {len(prices)} prices"
            )
            load_summaries.append(load_summary)
            TEST_LOGGER.info("Validation passed: %s", load_summary)

        TEST_LOGGER.info(
            "All sample and raw dataset checks passed: %s",
            "; ".join(load_summaries),
        )

    def test_load_calendar_includes_events(self) -> None:
        calendar_path: Path = self.write_csv(
            "calendar.csv",
            [
                [
                    "date",
                    "wm_yr_wk",
                    "weekday",
                    "wday",
                    "month",
                    "year",
                    "d",
                    "event_name_1",
                    "event_type_1",
                    "event_name_2",
                    "event_type_2",
                ],
                [
                    "2011-01-29",
                    "11101",
                    "Saturday",
                    "1",
                    "1",
                    "2011",
                    "d_1",
                    "NewYear",
                    "National",
                    "",
                    "",
                ],
            ],
        )

        calendar_days: tuple[CalendarDay, ...] = load_calendar(calendar_path)

        self.assertEqual(len(calendar_days), 1)
        self.assertEqual(calendar_days[0].day_id, "d_1")
        self.assertEqual(calendar_days[0].calendar_date.isoformat(), "2011-01-29")
        self.assertEqual(calendar_days[0].event_name_1, "NewYear")
        self.assertIsNone(calendar_days[0].event_name_2)
        TEST_LOGGER.info("Calendar event parsing check passed")

    def test_load_sales_filters_store_and_food_departments(self) -> None:
        sales_path: Path = self.write_csv(
            "sales.csv",
            [
                ["id", "item_id", "dept_id", "store_id", "state_id", "d_1", "d_2"],
                ["FOODS_1_A_CA_1", "FOODS_1_A", "FOODS_1", "CA_1", "CA", "2", "0"],
                [
                    "HOBBIES_1_A_CA_1",
                    "HOBBIES_1_A",
                    "HOBBIES_1",
                    "CA_1",
                    "CA",
                    "1",
                    "1",
                ],
                ["FOODS_1_A_CA_2", "FOODS_1_A", "FOODS_1", "CA_2", "CA", "9", "9"],
            ],
        )

        products: dict[str, ProductSeries] = load_sales(sales_path, "CA_1")

        self.assertEqual(list(products), ["FOODS_1_A_CA_1"])
        self.assertEqual(products["FOODS_1_A_CA_1"].daily_sales, (2, 0))
        TEST_LOGGER.info("Store and department sales filtering check passed")

    def test_load_prices_filters_store_and_selected_items(self) -> None:
        prices_path: Path = self.write_csv(
            "prices.csv",
            [
                ["store_id", "item_id", "wm_yr_wk", "sell_price"],
                ["CA_1", "FOODS_1_A", "11101", "2.50"],
                ["CA_1", "FOODS_1_B", "11101", "3.00"],
                ["CA_2", "FOODS_1_A", "11101", "4.00"],
            ],
        )

        prices: dict[tuple[str, str, int], float] = load_prices(
            prices_path, "CA_1", {"FOODS_1_A"}
        )

        self.assertEqual(prices, {("CA_1", "FOODS_1_A", 11101): 2.5})
        TEST_LOGGER.info("Store and selected-item price filtering check passed")


if __name__ == "__main__":
    unittest.main()
