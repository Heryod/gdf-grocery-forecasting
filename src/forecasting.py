from models import GroceryDataset, ForecastResult# , CalendarDay
from math import sqrt#, ceil
from collections.abc import Sequence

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

# def find_same_day_of_year_indexes(calendar: tuple[CalendarDay], target_day: CalendarDay) -> list[int]:
#     """Return indexes in dataset.calendar matching target_day's month and day. 
#     Problem with Feb 29 as it occurs every 4 years"""
#     target_md = (target_day.calendar_date.month, target_day.calendar_date.day)
#     return [
#         idx
#         for idx, cal_day in enumerate(calendar)
#         if (cal_day.calendar_date.month, cal_day.calendar_date.day) == target_md
#     ]

# def forecast_date_naive(history:tuple[int], calendar:tuple[CalendarDay], limit:int = 0, horizon:int = 28) -> tuple[float, ...]:
#     """returns the tuple[int] of predicted AMOUNTS. Calculation is based on taking 
#     the average of amounts from the occurences of the same day in history"""

#     if horizon < 0:
#         raise ValueError("Horizon cannot be negative")
#     if horizon == 0:
#         return ()
#     if not history or not calendar:
#         return (0.0,) * horizon

#     n_hist = len(history)
#     horizon_start = n_hist
#     predictions: list[float] = []

#     for h in range(horizon):
#         target_idx = horizon_start + h
#         if target_idx >= len(calendar):
#             predictions.append(0.0)
#             continue

#         target_day = calendar[target_idx]
#         target_md = (target_day.calendar_date.month, target_day.calendar_date.day)

#         matches = [
#             idx
#             for idx in range(n_hist)
#             if (calendar[idx].calendar_date.month, calendar[idx].calendar_date.day) == target_md
#         ]
#         matches.reverse()  # most recent prior years first
#         if limit > 0:
#             matches = matches[:limit]

#         if not matches:
#             predictions.append(0.0)
#         else:
#             predictions.append(sum(history[i] for i in matches) / len(matches))

#     return tuple(predictions)

# SOURCE - https://www.youtube.com/playlist?list=PLKmQjl_R9bYd32uHImJxQSFZU5LPuXfQe


#BASIC FORECASTING - NAIVE ====================================================================================================================================

def forecast_all_average(history:Sequence[int | float], horizon:int = 28) -> tuple[float, ...]:
    """naive forcast. returns the repeated overall mean of all observed history."""
    mean = 0.0
    if (len(history) == 0): mean = 0.0
    if (horizon < 0): raise ValueError("Horizon cannot be negative")
    if (horizon == 0): return ()

    mean = sum(history) / len(history)

    return tuple([mean for _ in range(horizon)])

def forecast_last_val(history:Sequence[int | float], horizon:int = 28) -> tuple[float, ...]:
    """naive forecast. returns the predicted sequence of repeated last observed value"""
    if (horizon < 0): raise ValueError("Horizon cannot be negative")
    if (horizon == 0): return ()
    if (len(history) == 0): return tuple([0.0 for _ in range(horizon)])

    return tuple([history[-1] for _ in range(horizon)])

def forecast_seaonal_naive(history:Sequence[int | float], window:int = 7, horizon:int = 28) -> tuple[float, ...]:
    """returns the seasonal repetition of the last WINDOW elements. If window is bigger than history lenght the sequence starts with leading zeros"""
    if (window < 0): raise ValueError("Window cannot be negative")
    if (window == 0): return tuple([0.0 for _ in range(horizon)])
    if (horizon < 0): raise ValueError("Horizon cannot be negative")
    if (horizon == 0): return ()

    windowVals = [0.0 for _ in range(len(history) - window)] + [history[len(history) - 1 - i] for i in range(min(len(history), window))]

    return tuple([windowVals[i % window] for i in range(horizon)])

def forecast_drift(history:Sequence[int | float], horizon:int = 28) -> tuple[float, ...]:
    """returns the linear prediction based overall trend (last - first)x + last"""
    if (horizon < 0): raise ValueError("Horizon cannot be negative")
    if (horizon == 0): return ()
    if (len(history) == 0): return tuple([0.0 for _ in range(horizon)])

    const = (history[-1] - history[0]) / (float(len(history)) - 1.0)

    return tuple([history[-1] + (i * const) for i in range(1, horizon + 1)])


# INTERMEDIATE FORECASTING SES, DES, TES ====================================================================================================================================

def forecast_SES(history:Sequence[int | float], horizon:int = 28, alpha:float = 0.5) -> tuple[float, ...]:
    """The single exponential smoothing model. takes into account only level. Returns the predicted sequence based on 
    provided history"""
    if (horizon < 0): raise ValueError("Horizon cannot be negative")
    if (horizon == 0): return ()
    if (len(history) == 0): return tuple([0.0 for _ in range(horizon)])
    if (not (0 < alpha <= 1)): raise ValueError("Alpha has to be in (0, 1] range")
    # if (alpha is not None) and (not (0 < alpha <= 1)): raise ValueError("Alpha has to be in (0, 1] range")
    # if (alpha == None):
    #     if (len(history) < 2): alpha = 0.2
    #     else: alpha = 0.5

    level = float(history[0])
    for i in range(1, len(history)):
        level = alpha * history[i] + (1 - alpha) * level

    return tuple([level for _ in range(1, horizon + 1)])

def forecast_DES(history: Sequence[int | float], horizon: int = 28, alpha: float = 0.5, beta: float = 0.2, phi: float = 1.0) -> tuple[float, ...]:
    """The double exponential smoothing model with damping. Takes into accont level and trend. Returns the predicted sequence based on 
    provided history
        - THE DRAWBACK IS THAT THE CALC OF CONSTANTS (alpha, beta, gamma, period) IS VERY DIFFICULT SO I WILL NOT DO THAT
        """
    #with damping
    if horizon < 0: raise ValueError("Horizon cannot be negative")
    if horizon == 0: return ()
    if not history: return tuple(0.0 for _ in range(horizon))
    if not (0 <= alpha <= 1): raise ValueError("Alpha cannot be negative")
    if not (0 <= beta <= 1): raise ValueError("Beta cannot be negative")
    if not (0 < phi <= 1): raise ValueError("Phi cannot be negative (damping factor)")

    level = float(history[0])
    trend =  float(history[1] - history[0]) if len(history) > 1 else 0.0
    for i in range(1, len(history)):
        prev = level
        level = alpha * history[i] + (1 - alpha) * (prev + phi * trend)
        trend = beta * (level - prev) + (1 - beta) * (phi * trend)

    return tuple(level + sum(phi**k for k in range(1, h + 1)) * trend for h in range(1, horizon + 1))

def forecast_TES_add(history: Sequence[int | float], horizon: int = 28, alpha: float = 0.3, beta: float = 0.1, gamma: float = 0.3, period: int = 7) -> tuple[float, ...]:
    """The triple exponential smmothing model (additive) (HOLT - WINTERS). It takes into account level, trend and seasonality.
            - THE DRAWBACK IS THAT THE CALC OF CONSTANTS (alpha, beta, gamma, period) IS VERY DIFFICULT SO I WILL NOT DO THAT"""
    if horizon < 0: raise ValueError("Horizon cannot be negative")
    if horizon == 0: return ()
    if not history: return tuple(0.0 for _ in range(horizon))
    if not (0 <= alpha <= 1): raise ValueError("Alpha cannot be negative")
    if not (0 <= beta <= 1): raise ValueError("Beta cannot be negative")
    if not (0 <= gamma <= 1): raise ValueError("Gamma cannot be negative")
    if len(history) < 2 * period: return tuple(float(history[-1]) for _ in range(horizon))

    level = sum(history[:period]) / period
    trend = (sum(history[period:2 * period]) - sum(history[:period])) / (period * period)
    season = [history[i] - level for i in range(period)]

    for i in range(len(history)):
        s_idx = i % period
        prev_level, prev_season = level, season[s_idx]
        level = alpha * (history[i] - prev_season) + (1 - alpha) * (prev_level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend
        season[s_idx] = gamma * (history[i] - level) + (1 - gamma) * prev_season

    n = len(history)
    return tuple(level + h * trend + season[(n + h - 1) % period] for h in range(1, horizon + 1))

def forecast_TES_mul(history: Sequence[int | float], horizon: int = 28, alpha: float = 0.3, beta: float = 0.1, gamma: float = 0.3, period: int = 7) -> tuple[float, ...]:
    """The triple exponential smmothing model (multiplicative) (HOLT - WINTERS). It takes into account level, trend and seasonality.
        - THE DRAWBACK IS THAT THE CALC OF CONSTANTS (alpha, beta, gamma, period) IS VERY DIFFICULT SO I WILL NOT DO THAT"""
    if horizon < 0: raise ValueError("Horizon cannot be negative")
    if horizon == 0: return ()
    if not history: return tuple(0.0 for _ in range(horizon))
    if not (0 <= alpha <= 1): raise ValueError("Alpha cannot be negative")
    if not (0 <= beta <= 1): raise ValueError("Beta cannot be negative")
    if not (0 <= gamma <= 1): raise ValueError("Gamma cannot be negative")
    if len(history) < 2 * period: return tuple(float(history[-1]) for _ in range(horizon))

    level = sum(history[:period]) / period
    if level == 0: return tuple(0.0 for _ in range(horizon))
    trend = (sum(history[period:2 * period]) - sum(history[:period])) / (period * period)
    season = [(history[i] / level) if history[i] > 0 else 1.0 for i in range(period)]

    for i in range(len(history)):
        s_idx = i % period
        prev_level, prev_season = level, season[s_idx] or 1e-9
        level = alpha * (history[i] / prev_season) + (1 - alpha) * (prev_level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend
        season[s_idx] = gamma * (history[i] / (level or 1e-9)) + (1 - gamma) * prev_season

    n = len(history)
    return tuple((level + h * trend) * season[(n + h - 1) % period] for h in range(1, horizon + 1))
    

# ARIMA FUNCTION FAMILLY ==========================================================================================================================================================

# def forecast_AR(history: tuple[int, ...], horizon: int = 28, p: int = 7) -> tuple[float, ...]:
#     if horizon < 0: raise ValueError("Horizon cannot be negative")
#     if horizon == 0: return ()
#     if not history: return tuple(0.0 for _ in range(horizon))
#     if len(history) <= p: return tuple(float(history[-1]) for _ in range(horizon))

#     mean = sum(history) / len(history)
#     w = sum((history[t] - mean) * (history[t - 1] - mean) for t in range(1, len(history))) / (
#         sum((y - mean) ** 2 for y in history) or 1.0
#     )
#     phis = [w / (k + 1) for k in range(p)]
#     buf = list(float(x) for x in history)
#     out:list[float] = []
#     for _ in range(horizon):
#         val = mean + sum(phis[k] * (buf[-1 - k] - mean) for k in range(p))
#         buf.append(val)
#         out.append(val)
#     return tuple(out)

# def forecast_MA(history: tuple[int, ...], horizon: int = 28, q: int = 5, theta: float = 0.3) -> tuple[float, ...]:
#     if horizon < 0: raise ValueError("Horizon cannot be negative")
#     if horizon == 0: return ()
#     if not history: return tuple(0.0 for _ in range(horizon))

#     mean = sum(history) / len(history)
#     errs = [0.0] * len(history)
#     for t in range(len(history)):
#         pred = mean + sum(theta * errs[t - 1 - k] for k in range(q) if t - 1 - k >= 0)
#         errs[t] = history[t] - pred
#     return tuple(mean for _ in range(horizon))

# def forecast_ARIMA(history: tuple[int, ...], horizon: int = 28, order: tuple[int, int, int] = (1, 1, 1)) -> tuple[float, ...]:
#     p, d, q = order
#     if horizon < 0: raise ValueError("Horizon cannot be negative")
#     if horizon == 0: return ()
#     if not history: return tuple(0.0 for _ in range(horizon))

#     anchors = []
#     curr = [float(x) for x in history]
#     for _ in range(d):
#         if len(curr) < 2: break
#         anchors.append(curr[-1])
#         curr = [curr[i] - curr[i - 1] for i in range(1, len(curr))]

#     diff_fc = list(forecast_AR(tuple(int(round(x)) for x in curr), horizon, p=max(1, p)))
#     for anchor in reversed(anchors):
#         prev = anchor
#         diff_fc = [(prev := prev + v) for v in diff_fc]
#     return tuple(diff_fc)


# def forecast_SARIMA(history: tuple[int, ...], horizon: int = 28, period: int = 7, d: int = 1, D: int = 1) -> tuple[float, ...]:
#     if horizon < 0: raise ValueError("Horizon cannot be negative")
#     if horizon == 0: return ()
#     if not history: return tuple(0.0 for _ in range(horizon))
#     if len(history) <= period * D + d: return tuple(float(history[-1]) for _ in range(horizon))

#     curr = [float(x) for x in history]
#     tails = []
#     for _ in range(D):
#         tails.append(curr[-period:])
#         curr = [curr[i] - curr[i - period] for i in range(period, len(curr))]

#     base = forecast_ARIMA(tuple(int(round(x)) for x in curr), horizon, order=(1, d, 1))
#     out = list(base)
#     for tail in reversed(tails):
#         buf = list(tail)
#         out = [(buf.append(buf[-period] + v) or buf[-period] + v) for v in out]
#     return tuple(out)


# EVENT / SEASON WEIGHT  ======================================================================================================================================================

# FORECASTING METRICS ==========================================================================================================================================================

def MAE(actual:Sequence[int | float], predicted:Sequence[int | float]) -> float:
    """return mean absolute error for the end values
      - sum(|actual - predicted|) / n"""
    s = 0.0
    for i in range(min(len(actual), len(predicted))):
        s += abs(actual[len(actual) - 1 - i] - predicted[len(predicted) - 1 - i])
    
    return s / float(min(len(actual), len(predicted)))

def RMSE(actual:Sequence[int | float], predicted:Sequence[int | float]) -> float: 
    """return root mean square error for the end values
      - sqrt(sum((actual - predicted) ** 2) / n)"""
    s = 0.0
    for i in range(min(len(actual), len(predicted))):
        s += (actual[len(actual) - 1 - i] - predicted[len(predicted) - 1 - i]) ** 2
    
    return sqrt(s / float(min(len(actual), len(predicted))))

def WAPE(actual:Sequence[int | float], predicted:Sequence[int | float]) -> float:
    """return weighted absolute percentage error 
    - (MAE * n) / sum(actual)"""
    return (MAE(actual, predicted) * min(len(actual), len(predicted))) / sum(actual[:min(len(actual), len(predicted))])

def MAPE(actual:Sequence[int | float], predicted:Sequence[int | float]) -> float:
    """returns the mean absolute percentage error. (Baseline func)"""
    s = 0.0

    for i in range(min(len(actual), len(predicted))):
        s += abs(actual[len(actual) - 1 - i] - predicted[len(predicted) - 1 - i]) / actual[len(actual) - 1 - i]
    
    return (s * 100) / float(min(len(actual), len(predicted)))


# HELPER FUNCTIONS ============================================================================================================================================================

def diff_seq(actual:Sequence[int | float], predicted:Sequence[int | float]) -> tuple[float, ...]:
    """returns the sequence of float diffrences between actual and predicted series
        - y_t = actual_t - predicted_t"""
    return tuple([float(actual[len(actual) - 1 - i] - predicted[len(predicted) - 1 - i]) for i in range(min(len(actual), len(predicted)))])

def split_train_test(series: Sequence[int | float], horizon: int = 28, train_window: int | None = None) -> tuple[list[float], list[float]]:
    """Splits provided series into train and test lists - train is the data the model is supposed to work on, test is the data the model will be evaluated upon
        - the test part is the last HORIZON elements
        - the train part is by default the beginning of the series but it can be reduced to last TRAIN_WINDOW elements after the horizon cut  
    """
    if horizon < 1: raise ValueError("horizon must be >= 1")
    if train_window is not None and train_window < 1: raise ValueError("train_window must be >= 1")
    if len(series) <= horizon: raise ValueError("series must be longer than horizon")

    split = len(series) - horizon
    start = 0 if train_window is None else max(0, split - train_window)

    train = [float(x) for x in series[start:split]]
    test = [float(x) for x in series[split:]]
    return train, test

# GENERATING THE FORECASTS FROM GROCERYDATASET ==========================================================================================================================

def createForecastResults(dataset:GroceryDataset) -> tuple[ForecastResult, ...]:
    predictions:list[ForecastResult] = []

    for s in dataset.products:
        series_id = dataset.products[s].series_id
        model_name = "TES_MULT"
        start_day_index = 1940
        history_days_used = len(dataset.products[s].daily_sales)
        predictions.append(ForecastResult(series_id, model_name, start_day_index, forecast_TES_mul(dataset.products[s].daily_sales), history_days_used))

    return tuple(predictions)