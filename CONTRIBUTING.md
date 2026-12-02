# Contributing & Coding Conventions

This document defines the coding standards, project rules, and Git workflow for the **GDF (Grocery Demand Forecasting)** repository. Following these guidelines keeps our codebase clean, portable across operating systems, and easy to evaluate during the final code review.

---

## 1. Libraries & Dependencies Policy

Per course requirements, our implementation must rely primarily on **custom Python code and the Python Standard Library** (e.g., `csv`, `math`, `statistics`, `datetime`, `pathlib`, `collections`, `unittest`).

- **Do not add external libraries or frameworks** without team agreement first.
- If an external package is approved (e.g., for plotting), document it clearly.
- **Golden rule:** Never import a module, class, or function that you cannot explain line-by-line during the project defense.

---

## 2. Python Code Style (PEP 8)

### Language

- Write **all** code, file names, variable names, function names, comments, docstrings, and commit messages in **English**.

### Naming Conventions

| Element               | Convention         | Good Example                 | Bad Example                 |
| :-------------------- | :----------------- | :--------------------------- | :-------------------------- |
| Modules / files       | `snake_case`       | `data_loader.py`             | `DataLoader.py`, `plik1.py` |
| Functions & variables | `snake_case`       | `calculate_spoilage_risk()`  | `calcRisk()`, `x2`          |
| Classes               | `PascalCase`       | `InventorySimulator`         | `inventory_simulator`       |
| Constants             | `UPPER_SNAKE_CASE` | `FORECAST_HORIZON_DAYS = 28` | `days = 28`                 |

### Formatting & Readability

- **Line length:** Keep lines up to ~**100 characters**.
- **No magic numbers:** Define named constants for key parameters (e.g., `DEFAULT_LEAD_TIME_DAYS = 2`, `FORECAST_HORIZON_DAYS = 28`) instead of scattering raw numbers across formulas.
- **Imports order:** Place all imports at the top of the file, grouped in this order:
  1. Python standard library (`csv`, `pathlib`, `datetime`)
  2. Approved third-party libraries (if any)
  3. Local project modules (`from src.data_loader import load_sales`)
- **Runnable scripts:** Always protect executable code with `if __name__ == "__main__":` so importing a module never triggers accidental execution.

---

## 3. Functions, Type Hints & Documentation

- **Single responsibility:** One function should do one clear task. If a function exceeds ~40–50 lines, split it into smaller helper functions.
- **Strict Type Hints (mandatory everywhere):** Always explicitly annotate types for **variables**, **function parameters**, and **function return values**:
  - **Variables & constants:** `variable_name: int = 0`, `prices: list[float] = []`, `shelf_life_by_category: dict[str, int] = {}`
  - **Function parameters & return types:** Always specify parameter types and the return type with `->` (use `-> None` if the function does not return a value, and `| None` if a value may be `None`).

  ```python
  FORECAST_HORIZON_DAYS: int = 28


  def compute_moving_average(sales: list[float], window: int) -> float:
      """Return the simple moving average over the last `window` days."""

      recent_sales: list[float] = sales[-window:]
      total_units: float = sum(recent_sales)
      average_demand: float = total_units / window

      return average_demand


  def print_forecast_summary(product_id: str, forecast: float) -> None:
      """Print a single-line summary of the predicted demand."""

      message: str = f"{product_id}: {forecast:.2f} units"
      print(message)
  ```
