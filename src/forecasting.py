from collections.abc import Callable, Sequence
from math import inf, sqrt
from models import CalendarDay, ForecastResult, GroceryDataset

Forecaster = Callable[[Sequence[int | float], int], tuple[float, ...]]

"""Jeśli chodzi o input, wywołujesz load_dataset(Path("data/sample")) z src/data_loader.py i dostajesz główny obiekt GroceryDataset, w którym masz:
dataset.products: dict[str, ProductSeries] ~ każdy produkt ma product.daily_sales: tuple[int, ...] (dzienna sprzedaż, indeks 0 to dzień 1; łącznie 1941 dni)
dataset.calendar: tuple[CalendarDay, ...] ~ dni wyrównane indeksami z daily_sales, czyli dataset.calendar[i] to dokładnie ten sam dzień co product.daily_sales[i] (kalendarz ma 1969 dni, więc ostatnie 28 dni to już daty i święta pod przyszłą prognozę)
dataset.get_price(store_id, item_id, wm_yr_wk) ~ jeśli będziesz potrzebował cen"""

"""czyli przewidywaną sprzedaż dzień po dniu na 28 dni do przodu"""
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

# input -> GroceryDataset


def find_same_day_of_year_indexes(
    calendar: tuple[CalendarDay], target_day: CalendarDay
) -> list[int]:
    """Return indexes in dataset.calendar matching target_day's month and day.
    Problem with Feb 29 as it occurs every 4 years"""
    target_md = (target_day.calendar_date.month, target_day.calendar_date.day)
    return [
        idx
        for idx, cal_day in enumerate(calendar)
        if (cal_day.calendar_date.month, cal_day.calendar_date.day) == target_md
    ]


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


# BASIC FORECASTING - NAIVE ====================================================================================================================================


def forecast_all_average(
    history: Sequence[int | float], horizon: int = 28
) -> tuple[float, ...]:
    """naive forcast. returns the repeated overall mean of all observed history."""
    mean = 0.0
    if len(history) == 0:
        mean = 0.0
    if horizon < 0:
        raise ValueError("Horizon cannot be negative")
    if horizon == 0:
        return ()

    mean = sum(history) / len(history)

    return tuple([mean for _ in range(horizon)])


def forecast_last_val(
    history: Sequence[int | float], horizon: int = 28
) -> tuple[float, ...]:
    """naive forecast. returns the predicted sequence of repeated last observed value"""
    if horizon < 0:
        raise ValueError("Horizon cannot be negative")
    if horizon == 0:
        return ()
    if len(history) == 0:
        return tuple([0.0 for _ in range(horizon)])

    return tuple([history[-1] for _ in range(horizon)])


def forecast_seasonal_naive(
    history: Sequence[int | float], window: int = 7, horizon: int = 28
) -> tuple[float, ...]:
    """returns the seasonal repetition of the last WINDOW elements. If window is bigger than history lenght the sequence starts with leading zeros"""
    if window < 0:
        raise ValueError("Window cannot be negative")
    if window == 0:
        return tuple([0.0 for _ in range(horizon)])
    if horizon < 0:
        raise ValueError("Horizon cannot be negative")
    if horizon == 0:
        return ()

    windowVals = [
        0.0 for _ in range(window - len(history)) if len(history) < window
    ] + [history[len(history) - 1 - i] for i in range(min(len(history), window))]

    return tuple([windowVals[i % window] for i in range(horizon)])


def forecast_drift(
    history: Sequence[int | float], horizon: int = 28
) -> tuple[float, ...]:
    """returns the linear prediction based overall trend (last - first)x + last"""
    if horizon < 0:
        raise ValueError("Horizon cannot be negative")
    if horizon == 0:
        return ()
    if len(history) == 0:
        return tuple([0.0 for _ in range(horizon)])

    const = (history[-1] - history[0]) / (float(len(history)) - 1.0)

    return tuple([history[-1] + (i * const) for i in range(1, horizon + 1)])


# INTERMEDIATE FORECASTING SES, DES, TES ====================================================================================================================================


def forecast_SES(
    history: Sequence[int | float], horizon: int = 28, alpha: float = 0.5
) -> tuple[float, ...]:
    """The single exponential smoothing model. takes into account only level. Returns the predicted sequence based on
    provided history"""
    if horizon < 0:
        raise ValueError("Horizon cannot be negative")
    if horizon == 0:
        return ()
    if len(history) == 0:
        return tuple([0.0 for _ in range(horizon)])
    if not (0 < alpha <= 1):
        raise ValueError("Alpha has to be in (0, 1] range")
    # if (alpha is not None) and (not (0 < alpha <= 1)): raise ValueError("Alpha has to be in (0, 1] range")
    # if (alpha == None):
    #     if (len(history) < 2): alpha = 0.2
    #     else: alpha = 0.5

    level = float(history[0])
    for i in range(1, len(history)):
        level = alpha * history[i] + (1 - alpha) * level

    return tuple([level for _ in range(1, horizon + 1)])


def forecast_DES(
    history: Sequence[int | float],
    horizon: int = 28,
    alpha: float = 0.5,
    beta: float = 0.2,
    phi: float = 1.0,
) -> tuple[float, ...]:
    """The double exponential smoothing model with damping. Takes into accont level and trend. Returns the predicted sequence based on
    provided history
        - THE DRAWBACK IS THAT THE CALC OF CONSTANTS (alpha, beta, gamma, period) IS VERY DIFFICULT SO I WILL NOT DO THAT
    """
    # with damping
    if horizon < 0:
        raise ValueError("Horizon cannot be negative")
    if horizon == 0:
        return ()
    if not history:
        return tuple(0.0 for _ in range(horizon))
    if not (0 <= alpha <= 1):
        raise ValueError("Alpha cannot be negative")
    if not (0 <= beta <= 1):
        raise ValueError("Beta cannot be negative")
    if not (0 < phi <= 1):
        raise ValueError("Phi cannot be negative (damping factor)")

    level = float(history[0])
    trend = float(history[1] - history[0]) if len(history) > 1 else 0.0
    for i in range(1, len(history)):
        prev = level
        level = alpha * history[i] + (1 - alpha) * (prev + phi * trend)
        trend = beta * (level - prev) + (1 - beta) * (phi * trend)

    return tuple(
        level + sum(phi**k for k in range(1, h + 1)) * trend
        for h in range(1, horizon + 1)
    )


def forecast_TES_add(
    history: Sequence[int | float],
    horizon: int = 28,
    alpha: float = 0.3,
    beta: float = 0.1,
    gamma: float = 0.3,
    period: int = 7,
) -> tuple[float, ...]:
    """The triple exponential smmothing model (additive) (HOLT - WINTERS). It takes into account level, trend and seasonality.
    - THE DRAWBACK IS THAT THE CALC OF CONSTANTS (alpha, beta, gamma, period) IS VERY DIFFICULT SO I WILL NOT DO THAT
    """
    if horizon < 0:
        raise ValueError("Horizon cannot be negative")
    if horizon == 0:
        return ()
    if not history:
        return tuple(0.0 for _ in range(horizon))
    if not (0 <= alpha <= 1):
        raise ValueError("Alpha cannot be negative")
    if not (0 <= beta <= 1):
        raise ValueError("Beta cannot be negative")
    if not (0 <= gamma <= 1):
        raise ValueError("Gamma cannot be negative")
    if len(history) < 2 * period:
        return tuple(float(history[-1]) for _ in range(horizon))

    level = sum(history[:period]) / period
    trend = (sum(history[period : 2 * period]) - sum(history[:period])) / (
        period * period
    )
    season = [history[i] - level for i in range(period)]

    for i in range(len(history)):
        s_idx = i % period
        prev_level, prev_season = level, season[s_idx]
        level = alpha * (history[i] - prev_season) + (1 - alpha) * (prev_level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend
        season[s_idx] = gamma * (history[i] - level) + (1 - gamma) * prev_season

    n = len(history)
    return tuple(
        level + h * trend + season[(n + h - 1) % period] for h in range(1, horizon + 1)
    )


def forecast_TES_mul(
    history: Sequence[int | float],
    horizon: int = 28,
    alpha: float = 0.3,
    beta: float = 0.1,
    gamma: float = 0.3,
    period: int = 7,
) -> tuple[float, ...]:
    """The triple exponential smmothing model (multiplicative) (HOLT - WINTERS). It takes into account level, trend and seasonality.
    - THE DRAWBACK IS THAT THE CALC OF CONSTANTS (alpha, beta, gamma, period) IS VERY DIFFICULT SO I WILL NOT DO THAT
    """
    if horizon < 0:
        raise ValueError("Horizon cannot be negative")
    if horizon == 0:
        return ()
    if not history:
        return tuple(0.0 for _ in range(horizon))
    if not (0 <= alpha <= 1):
        raise ValueError("Alpha cannot be negative")
    if not (0 <= beta <= 1):
        raise ValueError("Beta cannot be negative")
    if not (0 <= gamma <= 1):
        raise ValueError("Gamma cannot be negative")
    if len(history) < 2 * period:
        return tuple(float(history[-1]) for _ in range(horizon))

    level = sum(history[:period]) / period
    if level == 0:
        return tuple(0.0 for _ in range(horizon))
    trend = (sum(history[period : 2 * period]) - sum(history[:period])) / (
        period * period
    )
    season = [(history[i] / level) if history[i] > 0 else 1.0 for i in range(period)]

    for i in range(len(history)):
        s_idx = i % period
        prev_level, prev_season = level, season[s_idx] or 1e-9
        level = alpha * (history[i] / prev_season) + (1 - alpha) * (prev_level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend
        season[s_idx] = (
            gamma * (history[i] / (level or 1e-9)) + (1 - gamma) * prev_season
        )

    n = len(history)
    return tuple(
        (level + h * trend) * season[(n + h - 1) % period]
        for h in range(1, horizon + 1)
    )


# ARIMA FUNCTION FAMILLY ==========================================================================================================================================================


def forecast_AR(
    history: Sequence[int | float], horizon: int = 28, p: int = 7
) -> tuple[float, ...]:
    if horizon < 0:
        raise ValueError("Horizon cannot be negative")
    if horizon == 0:
        return ()
    if p < 1:
        raise ValueError("AR order p must be >= 1")
    if not history:
        return (0.0,) * horizon

    vals: list[float] = [float(x) for x in history]
    n: int = len(vals)
    if n <= p:
        return (vals[-1],) * horizon

    mean: float = sum(vals) / n
    centered: list[float] = [y - mean for y in vals]
    denom: float = sum(c * c for c in centered)
    lag1_cov: float = sum(centered[t] * centered[t - 1] for t in range(1, n))
    rho1: float = (lag1_cov / denom) if denom > 0.0 else 0.0
    phis: list[float] = [rho1 / (k + 1) for k in range(p)]

    buf: list[float] = list(vals)
    out: list[float] = []
    for _ in range(horizon):
        lag_sum: float = sum(phis[k] * (buf[-1 - k] - mean) for k in range(p))
        val: float = mean + lag_sum
        buf.append(val)
        out.append(val)
    return tuple(out)


def forecast_MA(
    history: Sequence[int | float], horizon: int = 28, q: int = 5, theta: float = 0.3
) -> tuple[float, ...]:
    if horizon < 0:
        raise ValueError("Horizon cannot be negative")
    if horizon == 0:
        return ()
    if q < 1:
        raise ValueError("MA order q must be >= 1")
    if not (-1.0 < theta < 1.0):
        raise ValueError("Theta must be in (-1, 1)")
    if not history:
        return (0.0,) * horizon

    vals: list[float] = [float(x) for x in history]
    n: int = len(vals)
    mean: float = sum(vals) / n
    errs: list[float] = [0.0] * n

    for t in range(n):
        past_err_sum: float = sum(
            theta * errs[t - 1 - k] for k in range(q) if t - 1 - k >= 0
        )
        pred: float = mean + past_err_sum
        errs[t] = vals[t] - pred

    out: list[float] = []
    for h in range(horizon):
        future_err_sum: float = 0.0
        for k in range(q):
            lag_idx: int = n + h - 1 - k
            if 0 <= lag_idx < n:
                future_err_sum += theta * errs[lag_idx]
        out.append(mean + future_err_sum)
    return tuple(out)


def forecast_ARIMA(
    history: Sequence[int | float],
    horizon: int = 28,
    order: tuple[int, int, int] = (1, 1, 1),
) -> tuple[float, ...]:
    p: int
    d: int
    q: int
    p, d, q = order
    if horizon < 0:
        raise ValueError("Horizon cannot be negative")
    if horizon == 0:
        return ()
    if p < 0 or d < 0 or q < 0:
        raise ValueError("ARIMA order entries must be non-negative")
    if not history:
        return (0.0,) * horizon

    curr: list[float] = [float(x) for x in history]
    anchors: list[float] = []
    for _ in range(d):
        if len(curr) < 2:
            break
        anchors.append(curr[-1])
        curr = [curr[i] - curr[i - 1] for i in range(1, len(curr))]

    ar_order: int = max(1, p)
    n_curr: int = len(curr)
    if n_curr <= ar_order:
        diff_fc: list[float] = [curr[-1] if curr else 0.0] * horizon
    else:
        mean: float = sum(curr) / n_curr
        centered: list[float] = [y - mean for y in curr]
        denom: float = sum(c * c for c in centered)
        lag1_cov: float = sum(centered[t] * centered[t - 1] for t in range(1, n_curr))
        rho1: float = (lag1_cov / denom) if denom > 0.0 else 0.0
        phis: list[float] = [rho1 / (k + 1) for k in range(ar_order)]

        buf: list[float] = list(curr)
        diff_fc = []
        for _ in range(horizon):
            lag_sum: float = sum(
                phis[k] * (buf[-1 - k] - mean) for k in range(ar_order)
            )
            val: float = mean + lag_sum
            buf.append(val)
            diff_fc.append(val)

    _ = q  # Retained in order tuple for API parity; innovation term omitted in compact form.
    for anchor in reversed(anchors):
        prev: float = anchor
        undiff: list[float] = []
        for delta in diff_fc:
            prev += delta
            undiff.append(prev)
        diff_fc = undiff
    return tuple(diff_fc)


def forecast_SARIMA(
    history: Sequence[int | float],
    horizon: int = 28,
    period: int = 7,
    d: int = 1,
    D: int = 1,
    p: int = 1,
) -> tuple[float, ...]:
    if horizon < 0:
        raise ValueError("Horizon cannot be negative")
    if horizon == 0:
        return ()
    if period < 1 or d < 0 or D < 0 or p < 0:
        raise ValueError("Invalid SARIMA orders or period")
    if not history:
        return (0.0,) * horizon

    vals: list[float] = [float(x) for x in history]
    if len(vals) <= period * D + d:
        return (vals[-1],) * horizon

    curr: list[float] = list(vals)
    tails: list[list[float]] = []
    for _ in range(D):
        tails.append(curr[-period:])
        curr = [curr[i] - curr[i - period] for i in range(period, len(curr))]

    anchors: list[float] = []
    for _ in range(d):
        if len(curr) < 2:
            break
        anchors.append(curr[-1])
        curr = [curr[i] - curr[i - 1] for i in range(1, len(curr))]

    ar_order: int = max(1, p)
    n_curr: int = len(curr)
    if n_curr <= ar_order:
        out: list[float] = [curr[-1] if curr else 0.0] * horizon
    else:
        mean: float = sum(curr) / n_curr
        centered: list[float] = [y - mean for y in curr]
        denom: float = sum(c * c for c in centered)
        lag1_cov: float = sum(centered[t] * centered[t - 1] for t in range(1, n_curr))
        rho1: float = (lag1_cov / denom) if denom > 0.0 else 0.0
        phis: list[float] = [rho1 / (k + 1) for k in range(ar_order)]

        buf: list[float] = list(curr)
        out = []
        for _ in range(horizon):
            lag_sum: float = sum(
                phis[k] * (buf[-1 - k] - mean) for k in range(ar_order)
            )
            val: float = mean + lag_sum
            buf.append(val)
            out.append(val)

    for anchor in reversed(anchors):
        prev: float = anchor
        undiff_reg: list[float] = []
        for delta in out:
            prev += delta
            undiff_reg.append(prev)
        out = undiff_reg

    for tail in reversed(tails):
        buf_s: list[float] = list(tail)
        undiff_seas: list[float] = []
        for delta_s in out:
            rec: float = buf_s[-period] + delta_s
            buf_s.append(rec)
            undiff_seas.append(rec)
        out = undiff_seas

    return tuple(out)


# EVENT / SEASON WEIGHT (needs the calendar) ======================================================================================================================================================

# def map_weight_by_backtest(calendar:tuple[CalendarDay]) -> dict[CalendarDay, float]:
#     pass

# HARMONIC REGRESSION (FOURIER SERIES)

# FORECASTING METRICS ==========================================================================================================================================================


def MAE(actual: Sequence[int | float], predicted: Sequence[int | float]) -> float:
    """return mean absolute error for the end values
    - sum(|actual - predicted|) / n"""

    if len(actual) == 0 or len(predicted) == 0:
        raise ValueError("The actual or predicted sequences cannot be empty")

    s = 0.0
    for i in range(min(len(actual), len(predicted))):
        s += abs(actual[len(actual) - 1 - i] - predicted[len(predicted) - 1 - i])

    return s / float(min(len(actual), len(predicted)))


def RMSE(actual: Sequence[int | float], predicted: Sequence[int | float]) -> float:
    """return root mean square error for the end values
    - sqrt(sum((actual - predicted) ** 2) / n)"""

    if len(actual) == 0 or len(predicted) == 0:
        raise ValueError("The actual or predicted sequences cannot be empty")

    s = 0.0
    for i in range(min(len(actual), len(predicted))):
        s += (actual[len(actual) - 1 - i] - predicted[len(predicted) - 1 - i]) ** 2

    return sqrt(s / float(min(len(actual), len(predicted))))


def WAPE(actual: Sequence[int | float], predicted: Sequence[int | float]) -> float:
    """return weighted absolute percentage error
    - (MAE * n) / sum(actual)"""
    return (MAE(actual, predicted) * min(len(actual), len(predicted))) / sum(
        actual[-min(len(actual), len(predicted)) :]
    )


def MAPE(actual: Sequence[int | float], predicted: Sequence[int | float]) -> float:
    """returns the mean absolute percentage error. (Baseline func)"""
    s = 0.0

    for i in range(min(len(actual), len(predicted))):
        s += (
            abs(actual[len(actual) - 1 - i] - predicted[len(predicted) - 1 - i])
            / actual[len(actual) - 1 - i]
        )

    return (s * 100) / float(min(len(actual), len(predicted)))


# HELPER FUNCTIONS ============================================================================================================================================================


def diff_seq(
    actual: Sequence[int | float], predicted: Sequence[int | float]
) -> tuple[float, ...]:
    """returns the sequence of float diffrences between actual and predicted series
    - y_t = actual_t - predicted_t"""
    return tuple(
        [
            float(actual[len(actual) - 1 - i] - predicted[len(predicted) - 1 - i])
            for i in range(min(len(actual), len(predicted)))
        ]
    )


def split_train_test(
    series: Sequence[int | float], horizon: int = 28, train_window: int | None = None
) -> tuple[list[float], list[float]]:
    """Splits provided series into train and test lists - train is the data the model is supposed to work on, test is the data the model will be evaluated upon
    - the test part is the last HORIZON elements
    - the train part is by default the beginning of the series but it can be reduced to last TRAIN_WINDOW elements after the horizon cut
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if train_window is not None and train_window < 1:
        raise ValueError("train_window must be >= 1")
    if len(series) <= horizon:
        raise ValueError("series must be longer than horizon")

    split = len(series) - horizon
    start = 0 if train_window is None else max(0, split - train_window)

    train = [float(x) for x in series[start:split]]
    test = [float(x) for x in series[split:]]
    return train, test


def backtest(
    func: Forecaster,
    history: Sequence[int | float],
    horizon: int = 28,
    window: int | None = 7,
) -> tuple[float, float, float, float]:
    n = len(history)
    if n <= horizon:
        return (0.0, 0.0, 0.0, 0.0)

    totals = [0.0, 0.0, 0.0, 0.0]
    folds = 0
    end = n
    while end - horizon >= 1:
        train, test = split_train_test(history[:end], horizon, window)
        pred = func(train, horizon)
        totals[0] += MAE(test, pred)
        totals[1] += RMSE(test, pred)
        totals[2] += WAPE(test, pred)
        totals[3] += MAPE(test, pred)
        folds += 1
        end -= horizon

    return (
        totals[0] / folds,
        totals[1] / folds,
        totals[2] / folds,
        totals[3] / folds,
    )

# GETTING BEST PARAMS / PERIODS ===========================================================================================================================================================

PeriodFactory = Callable[[int], Forecaster]

def get_best_period(
    make_forecaster: PeriodFactory,
    history: Sequence[int | float],
    horizon: int = 28,
    periods: Sequence[int] = (7, 14, 28, 30, 60, 91, 365),
    window: int | None = 180,
) -> int:
    """Return the period with lowest rolling WAPE for a period-parameterized model."""
    if horizon <= 0:
        raise ValueError("Horizon cannot be zero or negative")
    if not history:
        raise ValueError("History cannot be empty")

    best_period: int = periods[0] if periods else 7
    best_wape_error: float = inf

    for period in periods:
        if period < 1 or len(history) < 2 * period:
            continue
        fn = make_forecaster(period)
        _, _, wape_error, _ = backtest(fn, history, horizon=horizon, window=window)
        if wape_error < best_wape_error:
            best_wape_error = wape_error
            best_period = period

    return best_period

def get_best_tes_mul_params(
    history: Sequence[int | float],
    *,
    period: int = 7,
    horizon: int = 28,
    window: int | None = 180,
) -> tuple[float, float, float]:
    """Return (alpha, beta, gamma) with lowest rolling WAPE for forecast_TES_mul."""
    grid: tuple[tuple[float, float, float], ...] = (
        (0.2, 0.05, 0.2),
        (0.3, 0.1, 0.3),
        (0.4, 0.1, 0.4),
        (0.5, 0.05, 0.3),
    )
    best_params: tuple[float, float, float] = grid[1]
    best_wape_error: float = inf

    for alpha, beta, gamma in grid:
        fn: Forecaster = lambda h, hor, a=alpha, b=beta, g=gamma, p=period: (
            forecast_TES_mul(h, horizon=hor, alpha=a, beta=b, gamma=g, period=p)
        )
        _, _, wape_error, _ = backtest(fn, history, horizon=horizon, window=window)
        if wape_error < best_wape_error:
            best_wape_error = wape_error
            best_params = (alpha, beta, gamma)

    return best_params


# GENERATING THE FORECASTS FROM GROCERYDATASET ==========================================================================================================================

def createForecastResults(dataset: GroceryDataset) -> tuple[ForecastResult, ...]:
    horizon = 28
    out: list[ForecastResult] = []
    subcat_cache: dict[str, tuple[int, tuple[float, float, float]]] = {}

    for s, prod in dataset.products.items():
        sales = prod.daily_sales
        n = len(sales)
        subcat = getattr(prod, "subcategory", getattr(prod, "category", "default"))

        if subcat not in subcat_cache:
            best_p = get_best_period(
                lambda p: (
                    lambda h, hor, per=p: forecast_TES_mul(h, horizon=hor, period=per)
                ),
                sales,
                horizon=horizon,
                periods=(7, 14, 28),
                window=180,
            )
            best_params = get_best_tes_mul_params(
                sales, period=best_p, horizon=horizon, window=180
            )
            subcat_cache[subcat] = (best_p, best_params)

        best_p, (alpha, beta, gamma) = subcat_cache[subcat]
        model_fn: Forecaster = lambda h, hor, a=alpha, b=beta, g=gamma, p=best_p: (
            forecast_TES_mul(h, horizon=hor, alpha=a, beta=b, gamma=g, period=p)
        )

        base = model_fn(sales, horizon)

        hist_events = [
            getattr(dataset.calendar[i], "event_name_1", None)
            for i in range(min(n, len(dataset.calendar)))
        ]
        fut_events = [
            getattr(dataset.calendar[i], "event_name_1", None)
            for i in range(n, min(n + horizon, len(dataset.calendar)))
        ]
        ev_map = event_mults(sales, hist_events)

        store_id = getattr(prod, "store_id", "")
        item_id = getattr(prod, "item_id", s)
        hist_p = [
            dataset.get_price(store_id, item_id, dataset.calendar[i].wm_yr_wk)
            for i in range(min(n, len(dataset.calendar)))
        ]
        fut_p = [
            dataset.get_price(store_id, item_id, dataset.calendar[i].wm_yr_wk)
            for i in range(n, min(n + horizon, len(dataset.calendar)))
        ]
        adj = apply_adjustments(base, fut_events, ev_map, price_mults(hist_p, fut_p))

        mae_v, rmse_v, wape_v, mape_v = backtest(
            model_fn, sales, horizon=horizon, window=180
        )
        out.append(
            ForecastResult(
                series_id=prod.series_id,
                model_name=f"TES_MUL_P{best_p}_ADJ",
                start_day_index=n,
                predicted_sales=adj,
                history_days_used=n,
                mae=mae_v,
                rmse=rmse_v,
                wape=wape_v,
                mape=mape_v,
            )
        )
    return tuple(out)

# test extra ============


def event_mults(
    history: Sequence[int | float],
    events: Sequence[str | None],
    prior: float = 3.0,
) -> dict[str, float]:
    avg = (sum(history) / len(history)) if history else 0.0
    if avg <= 0.0:
        return {}
    sums: dict[str, float] = {}
    cnts: dict[str, float] = {}
    for i in range(min(len(history), len(events))):
        ev = events[i]
        if not ev:
            continue
        sums[ev] = sums.get(ev, 0.0) + (history[i] / avg)
        cnts[ev] = cnts.get(ev, 0.0) + 1.0
    return {
        ev: max(0.5, min(2.0, (sums[ev] + prior) / (cnts[ev] + prior))) for ev in sums
    }


def price_mults(
    hist_prices: Sequence[float | None],
    future_prices: Sequence[float | None],
    elasticity: float = -1.2,
) -> tuple[float, ...]:
    valid = [p for p in hist_prices if p is not None and p > 0.0]
    if not valid:
        return (1.0,) * len(future_prices)
    base = sum(valid) / len(valid)
    out: list[float] = []
    for p in future_prices:
        if p is None or p <= 0.0:
            out.append(1.0)
        else:
            out.append(max(0.5, min(2.0, (p / base) ** elasticity)))
    return tuple(out)


def apply_adjustments(
    forecast: Sequence[float],
    future_events: Sequence[str | None],
    ev_mults: dict[str, float],
    pr_mults: Sequence[float],
) -> tuple[float, ...]:
    out: list[float] = []
    for h, val in enumerate(forecast):
        ev = future_events[h] if h < len(future_events) else None
        em = ev_mults.get(ev, 1.0) if ev else 1.0
        pm = pr_mults[h] if h < len(pr_mults) else 1.0
        out.append(max(0.0, val * em * pm))
    return tuple(out)


# 3. True mean aggregation in run_window_experiment
def run_window_experiment(
    dataset: GroceryDataset,
    windows: tuple[int, ...] = (30, 90, 180, 365, 730),
    horizon: int = 28,
) -> dict[tuple[str, int], float]:
    sums: dict[tuple[str, int], float] = {}
    counts: dict[tuple[str, int], int] = {}
    for prod in dataset.products.values():
        subcat = getattr(prod, "subcategory", getattr(prod, "category", "default"))
        if len(prod.daily_sales) <= horizon:
            continue
        for w in windows:
            _, _, wape_val, _ = backtest(
                lambda h, hor: forecast_TES_mul(h, horizon=hor, period=7),
                prod.daily_sales,
                horizon=horizon,
                window=w,
            )
            key = (subcat, w)
            sums[key] = sums.get(key, 0.0) + wape_val
            counts[key] = counts.get(key, 0) + 1
    return {key: sums[key] / counts[key] for key in sums}
