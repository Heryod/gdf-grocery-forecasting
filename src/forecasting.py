from models import CalendarDay, GroceryDataset, ProductSeries, ForecastResult
from math import sqrt

'''Jeśli chodzi o input, wywołujesz load_dataset(Path("data/sample")) z src/data_loader.py i dostajesz główny obiekt GroceryDataset, w którym masz:
dataset.products: dict[str, ProductSeries] ~ każdy produkt ma product.daily_sales: tuple[int, ...] (dzienna sprzedaż, indeks 0 to dzień 1; łącznie 1941 dni)
dataset.calendar: tuple[CalendarDay, ...] ~ dni wyrównane indeksami z daily_sales, czyli dataset.calendar[i] to dokładnie ten sam dzień co product.daily_sales[i] (kalendarz ma 1969 dni, więc ostatnie 28 dni to już daty i święta pod przyszłą prognozę)
dataset.get_price(store_id, item_id, wm_yr_wk) ~ jeśli będziesz potrzebował cen'''

'''czyli przewidywaną sprzedaż dzień po dniu na 28 dni do przodu'''
'''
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
'''

#input -> GroceryDataset

def find_same_day_of_year_indexes(
    calendar: tuple[CalendarDay],
    target_day: CalendarDay,
) -> list[int]:
    """Return indexes in dataset.calendar matching target_day's month and day. 
    Problem with Feb 29 as it occurs every 4 years"""
    target_md = (target_day.calendar_date.month, target_day.calendar_date.day)
    return [
        idx
        for idx, cal_day in enumerate(calendar)
        if (cal_day.calendar_date.month, cal_day.calendar_date.day) == target_md
    ]

def forecast_naive(history:tuple[int], horizon:int = 28) -> tuple[float]:
    """returns the last value in history over the horizon period"""
    if (len(history) == 0): return [0.0] * horizon
    return [history[-1]] * horizon

def forecast_season_naive(history:tuple[int], window:int = 7, horizon:int = 28) -> tuple[float, ...]:
    """returns the tuple[int] of predicted AMOUNTS. Calculation is based on taking the slice of the history of length window
      and repeating it over the horizon period"""
    if (horizon < 0): 
        raise ValueError("Horizon cannot be negative")
    if (horizon == 0):
        return []

    if (window < 0): 
        raise ValueError("Window cannot be negative")
    if (window == 0 or not history):
        return [0.0 for i in range(horizon)]

    period = []

    if (len(history) < window):
        period = [0.0 for _ in range(window - len(history))] + history
    else:
        period = history[:-window]

    return [float(period[i % window]) for i in range(horizon)]

def forecast_date_naive(history:tuple[int], calendar:tuple[CalendarDay], limit:int = 0, horizon:int = 28) -> tuple[float, ...]:
    """returns the tuple[int] of predicted AMOUNTS. Calculation is based on taking 
    the average of amounts from the occurences of the same day in history"""

    if (horizon < 0): 
        raise ValueError("Horizon cannot be negative")
    if (horizon == 0):
        return []

    if (not history or not calendar):
        return [0.0 for i in range(horizon)]

    prediction = []

    for day in range(horizon, 0, -1):
        #because the calendar already has added days for horizon, i can use them for search
        idxs = find_same_day_of_year_indexes(calendar, calendar[-day]).reverse()
        
        if (limit == 0): pass
        else: idxs = idxs[:limit]

        if (len(idxs) == 0): 
            prediction.append(0.0)
            continue
        amountSum = sum([history[i] for i in idxs])
        prediction.append(float(amountSum) / float(len(idxs)))

    return prediction

def forecast_static_avg(history:tuple[int], window:int = 7, horizon:int = 28) -> tuple[float, ...]:
    """returns the tuple[int] of predicted AMOUNTS. Calculation is based on taking the slice of the history of length window
      and repeating its average over the horizon period.
      If the window is bigegr then history length, then average of whole history is taken into consideration,
        not history extended with leading zeros"""
    if (horizon < 0): 
        raise ValueError("Horizon cannot be negative")
    if (horizon == 0):
        return []

    if (window < 0): 
        raise ValueError("Window cannot be negative")
    if (window == 0 or not history):
        return [0.0 for i in range(horizon)]

    period = []

    if (len(history) < window):
        period = history
    else:
        period = history[-window:]

    return [float(sum(period)) / float(len(period)) for _ in range(horizon)]

def forecast_SMA(history:tuple[int], window:int = 7, horizon:int = 28) -> tuple[float]:
    """returns the forecast based on Simple Moving Average
        - calculates the last window average and appends it to the output"""
    if (horizon < 0): 
        raise ValueError("Horizon cannot be negative")
    if (horizon == 0):
        return []

    if (window < 0): 
        raise ValueError("Window cannot be negative")
    if (window == 0 or not history):
        return [0.0 for i in range(horizon)]

    period = []

    if (len(history) < window):
        period = history
    else:
        period = history[:-window]

    for i in range(horizon):
        s = 0.0

        if (len(period) < window): s = float(sum(period)) / float(len(period))
        else: s = float(sum(period[-window:])) / float(window)

        period.append(s)

    return period[-horizon:]

def forecast_SES(history:tuple[int], alpha:float = 0.5, horizon:int = 28) -> tuple[float, ...]:
    """returns the forecast of Single Exponential Smoothing - simmilar to forecast_naive
    - doesnt take trends and seasonality into account (for that use DES or TES)"""
    if not history:
        return [0.0] * horizon
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    if horizon < 0:
        raise ValueError("horizon cannot be negative")

    level = float(history[0])
    for y in history[1:]:
        level = alpha * float(y) + (1.0 - alpha) * level

    return [level] * horizon

def forecast_DES(history:tuple[int], alpha: float = 0.3, beta: float = 0.1, phi: float = 0.9, horizon: int = 28) -> list[float]:
    """returns the forecast of Double Exponential Smoothing 
        - doesnt take seasonality into account (for that use TES)"""    
    if len(history) < 2:
        raise ValueError("history must contain at least 2 observations")
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    if not (0.0 < beta <= 1.0):
        raise ValueError("beta must be in (0, 1]")
    if not (0.0 < phi <= 1.0):
        raise ValueError("phi must be in (0, 1]")
    if horizon < 0:
        raise ValueError("horizon must be >= 0")

    level = float(history[0])
    trend = float(history[1]) - float(history[0])

    for y in history[1:]:
        val = float(y)
        prev_level = level
        damped_trend = phi * trend
        level = alpha * val + (1.0 - alpha) * (prev_level + damped_trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * damped_trend

    forecasts: list[float] = []
    damped_sum = 0.0
    phi_power = 1.0
    for _ in range(horizon):
        phi_power *= phi
        damped_sum += phi_power
        forecasts.append(level + damped_sum * trend)

    return forecasts

def forecast_TES(history:tuple[int], alpha:float = 0.5, beta:float = 0.5, gamma:float = 0.5, season_length:int = 7,  horizon:int = 28) -> tuple[float]:
    """returns the forecast of Triple Exponential Smoothing"""
    m = season_length
    if m < 2:
        raise ValueError("season_length must be >= 2")
    if len(history) < 2 * m:
        raise ValueError("history must contain at least 2 full seasonal cycles")
    if not (0.0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    if not (0.0 < beta <= 1.0):
        raise ValueError("beta must be in (0, 1]")
    if not (0.0 < gamma <= 1.0):
        raise ValueError("gamma must be in (0, 1]")
    if horizon < 0:
        raise ValueError("horizon must be >= 0")
    if season_length < 0:
        raise ValueError("window cannot be negative")

    vals = [float(x) for x in history]

    # Initial level and trend from the first two full cycles
    first_cycle_mean = sum(vals[:m]) / m
    second_cycle_mean = sum(vals[m : 2 * m]) / m
    level = second_cycle_mean
    trend = (second_cycle_mean - first_cycle_mean) / m

    # Initial seasonal indices over the first cycle
    seasonals = [vals[i] - first_cycle_mean for i in range(m)]

    for t in range(len(vals)):
        y = vals[t]
        s_prev = seasonals[t % m]
        prev_level = level

        level = alpha * (y - s_prev) + (1.0 - alpha) * (prev_level + trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * trend
        seasonals[t % m] = gamma * (y - level) + (1.0 - gamma) * s_prev

    forecasts: list[float] = []
    start_idx = len(vals)
    for h in range(1, horizon + 1):
        # index within the rolling seasonals buffer matching target day (start_idx + h - 1) % m
        s_val = seasonals[(start_idx + h - 1) % m]
        forecasts.append(level + h * trend + s_val)

    return forecasts    


#Seasonal Decomposition + Smoothing (np. klasyczny / kroczący rozkład addytywny lub ilorazowy)

def MAE(actual:tuple[float], predicted:tuple[float]) -> float:
    """return mean absolute error
      - sum(|actual - predicted|) / n"""
    s = 0.0
    for i in range(min(len(actual), len(predicted))):
        s += abs(actual - predicted)
    
    return s / float(min(len(actual), len(predicted)))

def RMSE(actual:tuple[float], predicted:tuple[float]) -> float: 
    """return root mean square error
      - sqrt(sum((actual - predicted) ** 2) / n)"""
    s = 0.0
    for i in range(min(len(actual), len(predicted))):
        s += (actual - predicted) ** 2
    
    return sqrt(s / float(min(len(actual), len(predicted))))

def WAPE(actual:tuple[float], predicted:tuple[float]) -> float:
    """return weighted absolute percentage error 
    - (MAE * n) / sum(actual)"""
    return (MAE(actual, predicted) * min(len(actual), len(predicted))) / sum(actual[:min(len(actual), len(predicted))])


# def createForecastResults(dataset:GroceryDataset, option) -> tuple[ForecastResult]:
#     predictions = []

#     for s in dataset.products:
#         pass

#     return predictions