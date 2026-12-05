import sys
import unittest
from datetime import date
from pathlib import Path
import logging

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import CalendarDay, GroceryDataset

TEST_LOGGER: logging.Logger = logging.getLogger(f"{__name__}.console")
TEST_LOGGER.setLevel(logging.INFO)
TEST_LOGGER.propagate = False
LOG_HANDLER: logging.StreamHandler = logging.StreamHandler()
LOG_HANDLER.setFormatter(
    logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
)
TEST_LOGGER.addHandler(LOG_HANDLER)

# TEST_LOGGER.info("Loading dataset from %s for store %s", data_dir, store_id)


def make_calendar_day(
    event_name_1: str | None = None,
    event_name_2: str | None = None,
) -> CalendarDay:
    return CalendarDay(
        day_index=1,
        day_id="d_1",
        calendar_date=date(2011, 1, 29),
        wm_yr_wk=11101,
        week_day_n=1,
        weekday="Saturday",
        month=1,
        year=2011,
        event_name_1=event_name_1,
        event_type_1="National" if event_name_1 else None,
        event_name_2=event_name_2,
        event_type_2="Cultural" if event_name_2 else None,
    )


class TestCalendarDay(unittest.TestCase):
    def test_is_holiday_is_false_when_there_are_no_events(self) -> None:
        day = make_calendar_day()

        self.assertFalse(day.is_holiday())

    def test_is_holiday_is_true_when_first_event_is_present(self) -> None:
        day = make_calendar_day(event_name_1="SuperBowl")

        self.assertTrue(day.is_holiday())

    def test_is_holiday_is_true_when_only_second_event_is_present(self) -> None:
        day = make_calendar_day(event_name_2="LunarNewYear")

        self.assertTrue(day.is_holiday())


class TestGroceryDataset(unittest.TestCase):
    def test_get_price_returns_price_for_matching_store_item_and_week(self) -> None:
        dataset = GroceryDataset(
            calendar=(),
            products={},
            prices={("CA_1", "ITEM_1", 11101): 2.5},
        )

        self.assertEqual(dataset.get_price("CA_1", "ITEM_1", 11101), 2.5)

    def test_get_price_returns_none_when_price_is_missing(self) -> None:
        dataset = GroceryDataset(
            calendar=(),
            products={},
            prices={("CA_1", "ITEM_1", 11101): 2.5},
        )

        self.assertIsNone(dataset.get_price("CA_1", "ITEM_1", 11102))


if __name__ == "__main__":
    unittest.main()
