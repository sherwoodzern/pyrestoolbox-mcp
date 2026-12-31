"""Decline Curve Analysis tools for MCPServer."""

import logging
from typing import Any

import numpy as np
import pyrestoolbox.dca as dca
from mcp.server.mcpserver import MCPServer
from pyrestoolbox.shared_fns import ransac_linreg

from ..models.dca_models import (
    AutoDeclineForecastRequest,
    CompareDeclineFitsRequest,
    FitDeclineRequest,
    FitDeclineCumRequest,
    HoldbackDeclineTestRequest,
    DeclineForecastRequest,
    ArpsRateRequest,
    ArpsCumRequest,
    EURRequest,
    DuongRateRequest,
    FitRatioRequest,
    RatioForecastRequest,
)

log = logging.getLogger(__name__)
log.addHandler(logging.StreamHandler())  # plain stderr lines; the SDK handler wraps tables
log.propagate = False  # level is inherited: DEBUG only when the server runs with --debug


def _forecast_equations(method: str, b: float) -> tuple[str, str]:
    """Return the rate and cumulative equations pyrestoolbox uses for a forecast."""
    if method == "duong":
        return (
            "q = qi * t^-m * exp(a/(1-m) * (t^(1-m) - 1))",
            "Qcum = (qi/a) * exp(a/(1-m) * (t^(1-m) - 1))",
        )
    if b == 0:
        return "q = qi * exp(-di*t)", "Qcum = (qi/di) * (1 - exp(-di*t))"
    if b == 1:
        return "q = qi / (1 + di*t)", "Qcum = (qi/di) * ln(1 + di*t)"
    return (
        "q = qi / (1 + b*di*t)^(1/b)",
        "Qcum = qi/((1-b)*di) * (1 - (1 + b*di*t)^(1-1/b))",
    )


def _log_forecast(request: DeclineForecastRequest, fc: Any, volume: np.ndarray) -> None:
    """Log the inputs, equations and per-step values behind a forecast."""
    rate_eq, cum_eq = _forecast_equations(request.method, request.b)
    log.debug(
        f"decline_forecast inputs: method={request.method}, qi={request.qi}, di={request.di}, "
        f"b={request.b}, a={request.a}, m={request.m}, t_end={request.t_end}, dt={request.dt}, "
        f"q_min={request.q_min}, uptime={request.uptime}"
    )
    log.debug(f"decline_forecast capacity rate: {rate_eq}")
    log.debug(f"decline_forecast cumulative:    {cum_eq}, then multiplied by uptime")
    log.debug("decline_forecast rate = capacity rate * uptime; volume = Qcum[i] - Qcum[i-1]")
    log.debug(f"{'t':>10} {'capacity_rate':>16} {'rate':>16} {'volume':>16} {'cumulative':>16}")
    for t, q, vol, cum in zip(fc.t, fc.q, volume, fc.Qcum):
        log.debug(f"{t:>10.4g} {q / request.uptime:>16.6g} {q:>16.6g} {vol:>16.6g} {cum:>16.6g}")

    planned_steps = len(np.arange(request.dt, request.t_end + request.dt / 2, request.dt))
    if len(fc.t) < planned_steps:
        log.debug(
            f"decline_forecast stopped at t={fc.t[-1]:g} of {request.t_end:g}: "
            f"rate fell below q_min={request.q_min}"
        )
    log.debug(f"decline_forecast EUR = last cumulative = {fc.eur:.6g}")

# Per Arps model: the straight line y = intercept + slope*t that is regressed,
# and how qi follows from its intercept.
_QI_FROM_LINE = {
    "exponential": ("ln(q)", "qi = exp(intercept)", lambda q, b: np.log(q), lambda c, b: np.exp(c)),
    "harmonic": ("1/q", "qi = 1/intercept", lambda q, b: 1.0 / q, lambda c, b: 1.0 / c),
    "hyperbolic": ("q^-b", "qi = intercept^(-1/b)", lambda q, b: q**-b, lambda c, b: c ** (-1.0 / b)),
}

# How di follows from the same line's slope and intercept.
_DI_FROM_LINE = {
    "exponential": ("di = -slope", lambda slope, c, b: -slope),
    "harmonic": ("di = slope/intercept", lambda slope, c, b: slope / c),
    "hyperbolic": ("di = slope/(intercept*b)", lambda slope, c, b: slope / (c * b)),
}


def _log_qi(request: CompareDeclineFitsRequest, result: Any) -> None:
    """Log how qi was derived, by repeating the library's regression for the fitted model."""
    t = np.asarray(request.time, dtype=float)
    q = np.asarray(request.rates, dtype=float)
    if request.t_start is not None or request.t_end is not None:
        t_start = -np.inf if request.t_start is None else request.t_start
        t_end = np.inf if request.t_end is None else request.t_end
        keep = (t >= t_start) & (t <= t_end)
        log.debug(
            f"fit_decline qi: window t_start={request.t_start}, t_end={request.t_end} keeps "
            f"{keep.sum()} of {t.size} points; time shifted by -{t[keep][0]:g} so the window starts at t=0"
        )
        t, q = t[keep], q[keep]
        t = t - t[0]

    if result.method == "duong":
        fitted = t > 0
        log.debug(
            f"fit_decline qi: duong is fitted by non-linear least squares on the {fitted.sum()} points "
            f"with t > 0; qi starts at the first of those rates ({q[fitted][0]:g}) and is "
            f"adjusted with a and m to qi={result.qi:.6g} (the rate at t=1)"
        )
        return

    y_name, qi_formula, to_y, to_qi = _QI_FROM_LINE[result.method]
    y = to_y(q, result.b)
    slope, intercept, inlier = ransac_linreg(t, y)
    log.debug(
        f"fit_decline qi: {result.method} (b={result.b:g}) regresses y = {y_name} against t "
        f"as y = intercept + slope*t; {qi_formula}"
    )
    log.debug(f"{'t':>10} {'q':>14} {'y=' + y_name:>14} {'line':>14} {'used':>8}")
    for ti, qi_obs, yi, used in zip(t, q, y, inlier):
        log.debug(
            f"{ti:>10.4g} {qi_obs:>14.6g} {yi:>14.6g} {intercept + slope * ti:>14.6g} "
            f"{'yes' if used else 'outlier':>8}"
        )
    log.debug(
        f"fit_decline qi: {inlier.sum()} of {t.size} points used; "
        f"intercept={intercept:.6g}, slope={slope:.6g}"
    )
    log.debug(
        f"fit_decline qi: {qi_formula} = {to_qi(intercept, result.b):.6g} "
        f"(library returned qi={result.qi:.6g})"
    )
    di_formula, to_di = _DI_FROM_LINE[result.method]
    log.debug(
        f"fit_decline di: {di_formula} = {to_di(slope, intercept, result.b):.6g} "
        f"(library returned di={result.di:.6g})"
    )

def _log_qi_cum(request: FitDeclineCumRequest, result: Any) -> None:
    """Log how qi was derived from rate-vs-cumulative data, by repeating the library's regression."""
    cum = np.asarray(request.cumulative_production, dtype=float)
    q = np.asarray(request.rates, dtype=float)
    if request.np_start is not None or request.np_end is not None:
        np_start = -np.inf if request.np_start is None else request.np_start
        np_end = np.inf if request.np_end is None else request.np_end
        keep = (cum >= np_start) & (cum <= np_end)
        log.debug(
            f"fit_decline_cumulative qi: window np_start={request.np_start}, np_end={request.np_end} "
            f"keeps {keep.sum()} of {cum.size} points; cumulative shifted by -{cum[keep][0]:g} "
            f"so the window starts at Np=0"
        )
        cum, q = cum[keep], q[keep]
        cum = cum - cum[0]

    b = result.b
    if result.method == "exponential":
        x_name, y_name, x, y = "Np", "q", cum, q
        qi_formula, di_formula = "qi = intercept", "di = -slope"
    elif result.method == "harmonic":
        x_name, y_name, x, y = "Np", "ln(q)", cum, np.log(q)
        qi_formula, di_formula = "qi = exp(intercept)", "di = -slope*qi"
    else:
        x_name, y_name, x, y = "q^(1-b)", "Np", q ** (1.0 - b), cum
        qi_formula, di_formula = "qi = (-intercept/slope)^(1/(1-b))", "di = qi/((1-b)*intercept)"

    slope, intercept, inlier = ransac_linreg(x, y)
    if result.method == "exponential":
        qi, di = intercept, -slope
    elif result.method == "harmonic":
        qi = np.exp(intercept)
        di = -slope * qi
    else:
        qi = (-intercept / slope) ** (1.0 / (1.0 - b))
        di = qi / ((1.0 - b) * intercept)

    log.debug(
        f"fit_decline_cumulative qi: {result.method} (b={b:g}) regresses y = {y_name} against "
        f"x = {x_name} as y = intercept + slope*x; {qi_formula}"
    )
    log.debug(f"{'Np':>14} {'q':>14} {'x=' + x_name:>14} {'y=' + y_name:>14} {'line':>14} {'used':>8}")
    for cum_i, q_i, x_i, y_i, used in zip(cum, q, x, y, inlier):
        log.debug(
            f"{cum_i:>14.6g} {q_i:>14.6g} {x_i:>14.6g} {y_i:>14.6g} "
            f"{intercept + slope * x_i:>14.6g} {'yes' if used else 'outlier':>8}"
        )
    log.debug(
        f"fit_decline_cumulative qi: {inlier.sum()} of {cum.size} points used; "
        f"intercept={intercept:.6g}, slope={slope:.6g}"
    )
    log.debug(
        f"fit_decline_cumulative qi: {qi_formula} = {qi:.6g} (library returned qi={result.qi:.6g})"
    )
    log.debug(
        f"fit_decline_cumulative di: {di_formula} = {di:.6g} (library returned di={result.di:.6g})"
    )


def register_dca_tools(mcp: MCPServer) -> None:
    """Register all decline curve analysis tools with the MCP server."""

    @mcp.tool()
    def fit_decline(request: FitDeclineRequest) -> dict[str, Any]:
        """Fit a decline curve model to production rate vs time data.

        **PRODUCTION ANALYSIS TOOL** - Fits Arps (exponential, harmonic, hyperbolic) and
        Duong decline models to production data. 'best' tries all models and returns
        the one with highest R-squared.

        **Parameters:**
        - **time** (list[float], required): Time array (user-defined units, e.g. months).
        - **rates** (list[float], required): Production rate array. All values must be > 0.
        - **method** (str, optional, default="best"): Model to fit.
          Options: "exponential", "harmonic", "hyperbolic", "duong", "best".
        - **t_start** (float, optional): Start of fitting window (inclusive).
        - **t_end** (float, optional): End of fitting window (inclusive).

        **Returns:** Dictionary with fitted parameters (qi, di, b, a, m), R-squared,
        and the method name.

        **Example:**
        ```json
        {"time": [1,2,3,6,12,18,24,36], "rates": [1000,800,650,400,200,130,90,50], "method": "best"}
        ```
        """
        result = dca.fit_decline(
            t=request.time,
            q=request.rates,
            method=request.method,
            t_start=request.t_start,
            t_end=request.t_end,
        )
        log.debug(
            f"fit_decline: method={result.method}, qi={result.qi}, di={result.di}, "
            f"b={result.b}, r_squared={result.r_squared}"
        )
        if log.isEnabledFor(logging.DEBUG):
            _log_qi(request, result)
        return {
            "method": result.method,
            "qi": float(result.qi),
            "di": float(result.di),
            "b": float(result.b),
            "a": float(result.a) if hasattr(result, "a") and result.a is not None else None,
            "m": float(result.m) if hasattr(result, "m") and result.m is not None else None,
            "r_squared": float(result.r_squared),
        }

    @mcp.tool()
    def compare_decline_fits(request: CompareDeclineFitsRequest) -> dict[str, Any]:
        """Fit exponential, harmonic and hyperbolic decline to the same data, side by side.

        **PRODUCTION ANALYSIS TOOL** - Runs the three Arps fits on one set of rate vs time
        data so their parameters and fit quality can be compared before choosing a model.

        **Parameters:**
        - **time** (list[float], required): Time array (user-defined units, e.g. months).
        - **rates** (list[float], required): Production rate array. All values must be > 0.
        - **t_start** (float, optional): Start of fitting window (inclusive).
        - **t_end** (float, optional): End of fitting window (inclusive).

        **Returns:** `fits`, one entry per model with method, qi, di, b and r_squared (or
        `error` if that model could not be fitted), and `highest_r_squared`, the method
        with the best R-squared.

        **Reading the result:** hyperbolic has an extra free parameter (b), so it usually
        has the highest R-squared, often by a small margin. A fitted b near 0.05 means the
        well is effectively exponential; near 0.95, effectively harmonic.

        **Example:**
        ```json
        {"time": [1,2,3,6,12,18,24,36], "rates": [1000,800,650,400,200,130,90,50]}
        ```
        """
        fits = []
        for method in ("exponential", "harmonic", "hyperbolic"):
            try:
                result = dca.fit_decline(
                    t=request.time,
                    q=request.rates,
                    method=method,
                    t_start=request.t_start,
                    t_end=request.t_end,
                )
            except RuntimeError as exc:  # raised when this model cannot describe the data
                log.debug(f"compare_decline_fits: {method} failed: {exc}")
                fits.append({"method": method, "error": str(exc)})
                continue
            log.debug(
                f"compare_decline_fits: method={method}, qi={result.qi}, di={result.di}, "
                f"b={result.b}, r_squared={result.r_squared}"
            )
            if log.isEnabledFor(logging.DEBUG):
                _log_qi(request, result)
            fits.append(
                {
                    "method": method,
                    "qi": float(result.qi),
                    "di": float(result.di),
                    "b": float(result.b),
                    "r_squared": float(result.r_squared),
                }
            )
        fitted = [f for f in fits if "error" not in f]
        best = max(fitted, key=lambda f: f["r_squared"])["method"] if fitted else None
        return {"fits": fits, "highest_r_squared": best}

    @mcp.tool()
    def holdback_decline_test(request: HoldbackDeclineTestRequest) -> dict[str, Any]:
        """Test which decline model best predicts production it was not fitted to.

        **PRODUCTION ANALYSIS TOOL** - Holds back the most recent part of the history,
        fits exponential, harmonic and hyperbolic decline to the earlier part, forecasts
        the held-back period with each, and reports how far each forecast was from the
        actual rates. Use it to choose the model for a well's forecast.

        **Parameters:**
        - **time** (list[float], required): Time array in ascending order.
        - **rates** (list[float], required): Production rate array. All values must be > 0.
        - **holdback_fraction** (float, optional, default=0.25): Fraction of the latest
          points held back from the fit. At least 3 points must remain for fitting.

        **Returns:**
        - `fit_points`: number of points used for fitting.
        - `holdback`: the held-back `time` and `actual` rates.
        - `models`: per model, the fitted qi, di, b, the `predicted` rates for the
          held-back period, `mean_abs_pct_error` (average size of the error, %) and
          `mean_pct_error` (bias, %: positive means the model over-forecast), or `error`
          if the model could not be fitted.
        - `lowest_error`: the method with the smallest `mean_abs_pct_error`.

        **Example:**
        ```json
        {"time": [0,1,2,3,4,5,6,7,8,9,10,11], "rates": [1000,905,819,741,670,607,549,497,449,407,368,333]}
        ```
        """
        t = np.asarray(request.time, dtype=float)
        q = np.asarray(request.rates, dtype=float)
        n_held = max(1, round(t.size * request.holdback_fraction))
        t_fit, q_fit, t_held, q_held = t[:-n_held], q[:-n_held], t[-n_held:], q[-n_held:]
        log.debug(
            f"holdback_decline_test: fitting t={t_fit[0]:g}..{t_fit[-1]:g} ({t_fit.size} points), "
            f"testing t={t_held[0]:g}..{t_held[-1]:g} ({n_held} points)"
        )

        models = []
        for method in ("exponential", "harmonic", "hyperbolic"):
            try:
                fit = dca.fit_decline(t=t_fit, q=q_fit, method=method)
            except RuntimeError as exc:  # raised when this model cannot describe the data
                log.debug(f"holdback_decline_test: {method} failed: {exc}")
                models.append({"method": method, "error": str(exc)})
                continue
            predicted = np.asarray(dca.arps_rate(fit.qi, fit.di, fit.b, t_held), dtype=float)
            pct_error = 100.0 * (predicted - q_held) / q_held
            models.append(
                {
                    "method": method,
                    "qi": float(fit.qi),
                    "di": float(fit.di),
                    "b": float(fit.b),
                    "predicted": predicted.tolist(),
                    "mean_abs_pct_error": float(np.mean(np.abs(pct_error))),
                    "mean_pct_error": float(np.mean(pct_error)),
                }
            )
            if log.isEnabledFor(logging.DEBUG):
                log.debug(
                    f"holdback_decline_test: {method} qi={fit.qi:.6g}, di={fit.di:.6g}, b={fit.b:g}; "
                    f"pct_error = 100 * (predicted - actual) / actual"
                )
                log.debug(f"{'t':>10} {'actual':>14} {'predicted':>14} {'pct_error':>10}")
                for t_i, actual, pred, err in zip(t_held, q_held, predicted, pct_error):
                    log.debug(f"{t_i:>10.4g} {actual:>14.6g} {pred:>14.6g} {err:>10.2f}")
                log.debug(
                    f"holdback_decline_test: {method} mean_abs_pct_error={np.mean(np.abs(pct_error)):.2f}, "
                    f"mean_pct_error={np.mean(pct_error):.2f}"
                )

        fitted = [m for m in models if "error" not in m]
        best = min(fitted, key=lambda m: m["mean_abs_pct_error"])["method"] if fitted else None
        return {
            "fit_points": int(t_fit.size),
            "holdback": {"time": t_held.tolist(), "actual": q_held.tolist()},
            "models": models,
            "lowest_error": best,
        }

    @mcp.tool()
    def fit_decline_cumulative(request: FitDeclineCumRequest) -> dict[str, Any]:
        """Fit a decline curve model to rate vs cumulative production data.

        **PRODUCTION ANALYSIS TOOL** - Eliminates time from the Arps equations to fit
        rate as a function of cumulative production. Parameters are compatible with
        time-domain forecasting. Useful when time data is unreliable.

        **Parameters:**
        - **cumulative_production** (list[float], required): Cumulative production array.
        - **rates** (list[float], required): Production rate array (must be > 0).
        - **method** (str, optional, default="best"): "exponential", "harmonic", "hyperbolic", or "best".
        - **calendar_time** (list[float], optional): Calendar time for uptime calculation.
        - **np_start** (float, optional): Start of fitting window (cumulative).
        - **np_end** (float, optional): End of fitting window (cumulative).

        **Returns:** Fitted parameters, R-squared, and method name.
        """
        result = dca.fit_decline_cum(
            Np=request.cumulative_production,
            q=request.rates,
            method=request.method,
            t_calendar=request.calendar_time,
            Np_start=request.np_start,
            Np_end=request.np_end,
        )
        log.debug(
            f"fit_decline_cumulative: method={result.method}, qi={result.qi}, di={result.di}, "
            f"b={result.b}, r_squared={result.r_squared}"
        )
        if log.isEnabledFor(logging.DEBUG):
            _log_qi_cum(request, result)
        return {
            "method": result.method,
            "qi": float(result.qi),
            "di": float(result.di),
            "b": float(result.b),
            "r_squared": float(result.r_squared),
        }

    @mcp.tool()
    def decline_forecast(request: DeclineForecastRequest) -> dict[str, Any]:
        """Generate a production rate and cumulative forecast from decline parameters.

        **PRODUCTION FORECASTING TOOL** - Creates time-stepped forecasts from fitted
        or assumed decline parameters. Supports economic limit cutoff and uptime factors.

        **Parameters:**
        - **qi** (float, required): Initial rate (volume/time).
        - **di** (float, optional): Initial decline rate (1/time). Not used for Duong.
        - **b** (float, optional): Arps b-factor (0=exp, 0<b<1=hyp, 1=harmonic).
        - **method** (str, optional, default="hyperbolic"): Decline model type.
        - **t_end** (float, required): End time for forecast.
        - **dt** (float, optional, default=1.0): Time step.
        - **q_min** (float, optional, default=0): Economic limit rate. 0 = no cutoff.
        - **uptime** (float, optional, default=1.0): Uptime fraction (0-1).
        - **a** (float, optional): Duong 'a' parameter (required for Duong method).
        - **m** (float, optional): Duong 'm' parameter (required for Duong method).

        **Returns:** Time array, rate array, volume array (production in each time
        step, e.g. monthly volumes when dt is one month), cumulative array, and EUR.
        """
        dr = dca.DeclineResult(
            method=request.method,
            qi=request.qi,
            di=request.di,
            b=request.b,
            a=request.a or 0.0,
            m=request.m or 0.0,
            uptime_mean=request.uptime,
        )
        fc = dca.forecast(
            result=dr,
            t_end=request.t_end,
            dt=request.dt,
            q_min=request.q_min,
            uptime=request.uptime,
        )
        volume = np.diff(fc.Qcum, prepend=0.0)
        if log.isEnabledFor(logging.DEBUG):
            _log_forecast(request, fc, volume)
        return {
            "time": fc.t.tolist(),
            "rate": fc.q.tolist(),
            "volume": volume.tolist(),
            "cumulative": fc.Qcum.tolist(),
            "eur": float(fc.eur),
        }

    @mcp.tool()
    def auto_decline_forecast(request: AutoDeclineForecastRequest) -> dict[str, Any]:
        """Choose the decline model, fit it and forecast future production in one call.

        **PRODUCTION FORECASTING TOOL** - Runs three steps on one well's history:
        1. `holdback_decline_test` picks the model (exponential, harmonic or hyperbolic)
           that best predicts the held-back recent rates.
        2. `fit_decline` refits that model on the full history.
        3. `decline_forecast` forecasts from the refitted qi, di and b.

        **Parameters:**
        - **time** (list[float], required): Time array in ascending order, spaced by dt.
        - **rates** (list[float], required): Production rate array. All values must be > 0.
        - **forecast_time** (float, required): How far to forecast beyond the last
          historical time, in the same units as time.
        - **dt** (float, optional, default=1.0): Time step.
        - **q_min** (float, optional, default=0): Economic limit rate. 0 = no cutoff.
        - **uptime** (float, optional, default=1.0): Uptime fraction (0-1).
        - **holdback_fraction** (float, optional, default=0.25): Fraction of the latest
          points held back in step 1.

        **Returns:**
        - `holdback_test`: each model's error on the held-back points and `lowest_error`.
        - `fit`: method, qi, di, b and r_squared of the chosen model on the full history.
        - `forecast`: future periods only (after the last historical time): `time`,
          `rate`, `volume` per step, `cumulative` counted from the end of history, and
          `total_volume`. Empty if the economic limit is reached before history ends.

        **Example:**
        ```json
        {"time": [0,1,2,3,4,5,6,7,8,9,10,11], "rates": [1000,905,819,741,670,607,549,497,449,407,368,333], "forecast_time": 60}
        ```
        """
        test = holdback_decline_test(
            HoldbackDeclineTestRequest(
                time=request.time, rates=request.rates, holdback_fraction=request.holdback_fraction
            )
        )
        if test["lowest_error"] is None:
            raise ValueError("No decline model could be fitted to the early history")

        fit = fit_decline(
            FitDeclineRequest(time=request.time, rates=request.rates, method=test["lowest_error"])
        )
        t_last = request.time[-1]
        full = decline_forecast(
            DeclineForecastRequest(
                method=fit["method"],
                qi=fit["qi"],
                di=fit["di"],
                b=fit["b"],
                t_end=t_last + request.forecast_time,
                dt=request.dt,
                q_min=request.q_min,
                uptime=request.uptime,
            )
        )
        future = np.asarray(full["time"]) > t_last
        volume = np.asarray(full["volume"])[future]
        log.debug(
            f"auto_decline_forecast: chose {fit['method']}; {future.sum()} future steps after "
            f"t={t_last:g}, total future volume={volume.sum():.6g}"
        )
        return {
            "holdback_test": {
                "models": [
                    {k: v for k, v in m.items() if k != "predicted"} for m in test["models"]
                ],
                "lowest_error": test["lowest_error"],
            },
            "fit": {k: fit[k] for k in ("method", "qi", "di", "b", "r_squared")},
            "forecast": {
                "time": np.asarray(full["time"])[future].tolist(),
                "rate": np.asarray(full["rate"])[future].tolist(),
                "volume": volume.tolist(),
                "cumulative": np.cumsum(volume).tolist(),
                "total_volume": float(volume.sum()),
            },
        }

    @mcp.tool()
    def arps_rate(request: ArpsRateRequest) -> dict[str, Any]:
        """Calculate Arps decline rate at specified time(s).

        **DECLINE CURVE TOOL** - Computes production rate using Arps decline equation.
        q(t) = qi / (1 + b*di*t)^(1/b) for hyperbolic decline.

        **Parameters:**
        - **qi** (float, required): Initial rate (volume/time). Must be > 0.
        - **di** (float, required): Initial decline rate (1/time). Must be > 0.
        - **b** (float, required): Arps b-factor (0=exponential, 0<b<1=hyperbolic, 1=harmonic).
        - **t** (float or list, required): Time value(s).

        **Returns:** Rate value(s) at specified time(s).
        """
        t = np.array(request.t) if isinstance(request.t, list) else request.t
        result = dca.arps_rate(qi=request.qi, di=request.di, b=request.b, t=t)
        log.debug(f"arps_rate: Calculated Arps decline rate: {result}")
        if isinstance(result, np.ndarray):
            log.debug(f"arps_rate: Result is an array of length {len(result)}")
            return {"rate": result.tolist(), "units": "same as qi"}
        return {"rate": float(result), "units": "same as qi"}

    @mcp.tool()
    def arps_cumulative(request: ArpsCumRequest) -> dict[str, Any]:
        """Calculate Arps cumulative production at specified time(s).

        **DECLINE CURVE TOOL** - Computes cumulative production from Arps parameters.

        **Parameters:**
        - **qi** (float, required): Initial rate. Must be > 0.
        - **di** (float, required): Initial decline rate. Must be > 0.
        - **b** (float, required): Arps b-factor.
        - **t** (float or list, required): Time value(s).

        **Returns:** Cumulative production at specified time(s).
        """
        t = np.array(request.t) if isinstance(request.t, list) else request.t
        result = dca.arps_cum(qi=request.qi, di=request.di, b=request.b, t=t)
        log.debug(f"arps_cumulative: Calculated Arps cumulative production: {result}")
        if isinstance(result, np.ndarray):
            log.debug(f"arps_cumulative: Result is an array of length {len(result)}")
            return {"cumulative": result.tolist()}
        return {"cumulative": float(result)}

    @mcp.tool()
    def estimated_ultimate_recovery(request: EURRequest) -> dict[str, Any]:
        """Calculate Estimated Ultimate Recovery (EUR) for Arps decline.

        **RESERVE ESTIMATION TOOL** - Computes cumulative production when rate
        reaches the economic limit. Essential for reserve booking and economics.

        **Parameters:**
        - **qi** (float, required): Initial rate.
        - **di** (float, required): Initial decline rate (1/time).
        - **b** (float, required): Arps b-factor (0-1).
        - **q_min** (float, required): Economic limit rate.

        **Returns:** EUR value in same volume units as qi * time.
        """
        result = dca.eur(qi=request.qi, di=request.di, b=request.b, q_min=request.q_min)
        return {"eur": float(result)}

    @mcp.tool()
    def duong_rate(request: DuongRateRequest) -> dict[str, Any]:
        """Calculate Duong decline rate for unconventional reservoirs.

        **UNCONVENTIONAL DECLINE TOOL** - Duong model for tight oil/shale gas.
        q(t) = qi * t^(-m) * exp(a/(1-m) * (t^(1-m) - 1))

        **Parameters:**
        - **qi** (float, required): Rate at t=1. Must be > 0.
        - **a** (float, required): Duong 'a' parameter. Must be > 0.
        - **m** (float, required): Duong 'm' parameter. Must be > 1.
        - **t** (float or list, required): Time (must be > 0).

        **Returns:** Rate at specified time(s).
        """
        t = np.array(request.t) if isinstance(request.t, list) else request.t
        result = dca.duong_rate(qi=request.qi, a=request.a, m=request.m, t=t)
        if isinstance(result, np.ndarray):
            return {"rate": result.tolist()}
        return {"rate": float(result)}

    @mcp.tool()
    def fit_ratio(request: FitRatioRequest) -> dict[str, Any]:
        """Fit a ratio model (GOR, WOR, CGR) to production data.

        **RATIO ANALYSIS TOOL** - Fits linear, exponential, power, or logistic models
        to secondary phase ratios. 'best' tries all and returns highest R-squared.

        **Parameters:**
        - **x** (list[float], required): Independent variable (cumulative production or time).
        - **ratio** (list[float], required): Ratio values (e.g. GOR, WOR).
        - **method** (str, optional, default="best"): Model type.
          Options: "linear", "exponential", "power", "logistic", "best".
        - **domain** (str, optional, default="cum"): Domain type: "cum" or "time".

        **Returns:** Fitted model type, parameters (a, b, c), R-squared, and domain.
        """
        result = dca.fit_ratio(
            x=request.x,
            ratio=request.ratio,
            method=request.method,
            domain=request.domain,
        )
        return {
            "method": result.method,
            "a": float(result.a),
            "b": float(result.b),
            "c": float(result.c) if hasattr(result, "c") and result.c is not None else 0.0,
            "r_squared": float(result.r_squared),
            "domain": result.domain,
        }

    @mcp.tool()
    def ratio_forecast(request: RatioForecastRequest) -> dict[str, Any]:
        """Evaluate a fitted ratio model at given values.

        **RATIO FORECASTING TOOL** - Uses parameters from fit_ratio to predict
        secondary phase ratios at new cumulative production or time values.

        **Parameters:**
        - **method** (str, required): Ratio model type.
        - **a** (float, required): Primary parameter from fit_ratio.
        - **b** (float, required): Secondary parameter from fit_ratio.
        - **c** (float, optional): Tertiary parameter (logistic only).
        - **x** (float or list, required): Values to evaluate at.
        - **domain** (str, optional, default="cum"): Domain type.

        **Returns:** Predicted ratio values.
        """
        # Build RatioResult-like object
        rr = dca.RatioResult()
        rr.method = request.method
        rr.a = request.a
        rr.b = request.b
        rr.c = request.c
        rr.domain = request.domain
        rr.r_squared = 0

        x = np.array(request.x) if isinstance(request.x, list) else request.x
        result = dca.ratio_forecast(result=rr, x=x)
        if isinstance(result, np.ndarray):
            return {"ratio": result.tolist()}
        return {"ratio": float(result)}
