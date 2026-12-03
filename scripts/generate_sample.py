"""Generate a lightweight, consistent Walmart M5 sample in data/sample/"""

import csv
from pathlib import Path
import shutil

RAW_DATA_DIR: Path = Path("data") / "raw"
SAMPLE_DATA_DIR: Path = Path("data") / "sample"

CALENDAR_FILENAME: str = "calendar.csv"
SALES_FILENAME: str = "sales_train_evaluation.csv"
PRICES_FILENAME: str = "sell_prices.csv"

DEFAULT_STORE_ID: str = "CA_1"
DEFAULT_FOOD_DEPTS: tuple[str, ...] = ("FOODS_1", "FOODS_2", "FOODS_3")
ITEMS_PER_DEPT: int = 10
BYTES_PER_KILOBYTE: int = 1024


def copy_calendar(raw_calendar_path: Path, sample_calendar_path: Path) -> None:
    """Copy the full calendar.csv file into the sample directory."""
    shutil.copyfile(raw_calendar_path, sample_calendar_path)


def generate_sales_sample(
    raw_sales_path: Path,
    sample_sales_path: Path,
    target_store: str,
    target_depts: tuple[str, ...],
    items_per_dept: int,
) -> set[str]:
    """
    Extract a fixed number of products per department for one store

    Returns the set of selected item_ids used to filter sell_prices.csv
    """
    counts_by_dept: dict[str, int] = {dept: 0 for dept in target_depts}
    selected_item_ids: set[str] = set()
    target_total: int = len(target_depts) * items_per_dept

    with (
        raw_sales_path.open(mode="r", encoding="utf-8", newline="") as src_file,
        sample_sales_path.open(mode="w", encoding="utf-8", newline="") as dst_file,
    ):
        reader = csv.reader(src_file)
        writer = csv.writer(dst_file)

        header: list[str] = next(reader)
        writer.writerow(header)

        item_idx: int = header.index("item_id")
        dept_idx: int = header.index("dept_id")
        store_idx: int = header.index("store_id")

        for row in reader:
            store_id: str = row[store_idx]
            dept_id: str = row[dept_idx]
            if store_id != target_store or dept_id not in counts_by_dept:
                continue
            if counts_by_dept[dept_id] >= items_per_dept:
                continue

            writer.writerow(row)
            counts_by_dept[dept_id] += 1
            selected_item_ids.add(row[item_idx])

            if len(selected_item_ids) >= target_total:
                break

    return selected_item_ids


def generate_prices_sample(
    raw_prices_path: Path,
    sample_prices_path: Path,
    target_store: str,
    selected_item_ids: set[str],
) -> int:
    """
    Copy weekly price rows matching the target store and selected items

    Returns the number of written price rows
    """
    written_rows: int = 0

    with (
        raw_prices_path.open(mode="r", encoding="utf-8", newline="") as src_file,
        sample_prices_path.open(mode="w", encoding="utf-8", newline="") as dst_file,
    ):
        reader = csv.reader(src_file)
        writer = csv.writer(dst_file)

        header: list[str] = next(reader)
        writer.writerow(header)

        store_idx: int = header.index("store_id")
        item_idx: int = header.index("item_id")

        for row in reader:
            if row[store_idx] != target_store:
                continue
            if row[item_idx] not in selected_item_ids:
                continue

            writer.writerow(row)
            written_rows += 1

    return written_rows


def get_files_size_kb(file_paths: tuple[Path, ...]) -> float:
    """Return the combined size of the given files in kilobytes"""
    total_bytes: int = sum(path.stat().st_size for path in file_paths)
    size_kb: float = total_bytes / BYTES_PER_KILOBYTE
    return size_kb


def generate_sample_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    sample_dir: Path = SAMPLE_DATA_DIR,
    target_store: str = DEFAULT_STORE_ID,
    target_depts: tuple[str, ...] = DEFAULT_FOOD_DEPTS,
    items_per_dept: int = ITEMS_PER_DEPT,
) -> None:
    """Create a lightweight, consistent M5 sample dataset in `sample_dir`"""
    raw_calendar: Path = raw_dir / CALENDAR_FILENAME
    raw_sales: Path = raw_dir / SALES_FILENAME
    raw_prices: Path = raw_dir / PRICES_FILENAME

    for required_file in (raw_calendar, raw_sales, raw_prices):
        if not required_file.is_file():
            raise FileNotFoundError(f"Missing raw M5 file: {required_file}")

    sample_dir.mkdir(parents=True, exist_ok=True)
    sample_calendar: Path = sample_dir / CALENDAR_FILENAME
    sample_sales: Path = sample_dir / SALES_FILENAME
    sample_prices: Path = sample_dir / PRICES_FILENAME

    copy_calendar(raw_calendar, sample_calendar)
    selected_items: set[str] = generate_sales_sample(
        raw_sales_path=raw_sales,
        sample_sales_path=sample_sales,
        target_store=target_store,
        target_depts=target_depts,
        items_per_dept=items_per_dept,
    )
    price_rows: int = generate_prices_sample(
        raw_prices_path=raw_prices,
        sample_prices_path=sample_prices,
        target_store=target_store,
        selected_item_ids=selected_items,
    )

    total_kb: float = get_files_size_kb((sample_calendar, sample_sales, sample_prices))
    print(f"Sample generated in: {sample_dir}")
    print(
        f"Store: {target_store} | Products: {len(selected_items)} | Price rows: {price_rows}"
    )
    print(f"Total sample size: {total_kb:.1f} KB")


if __name__ == "__main__":
    generate_sample_dataset()
