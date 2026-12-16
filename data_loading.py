"""
Load and validate the files the backend delivers to the S3 bucket.

Every loader in this module follows docs/INTERFACE_CONTRACT.md (contract version 58)
and raises DataLoadError with a human-readable message when a file is
missing, does not parse, predates contract v4, or lacks a required key,
column, group, or dataset. Anything the contract does not require is ignored,
so additive backend changes do not break the frontend.

All files live in one S3 bucket, on a self-hosted Garage server, under two
top-level folders, at keys `<folder>/YYYY-MM-DD/<file>`. This module also finds the
available dates from folder listings whose keys are relative to the folder
(the `<folder>/` prefix already removed, as S3Downloader.list_keys returns
them).

This module does no downloading and no UI construction.
"""

import datetime
import math
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

import h5py
import numpy as np
import pandas as pd
import yaml

CONTRACT_VERSION = 58
# Format of `computed_at` in the metadata files (contract v48), in UTC.
UTC_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

OPTIMIZATION_METADATA_KEY = "optimization_metadata.yml"
PLOT_DATA_KEY = "portfolio_optimization_plot_data.h5"
FORECASTS_KEY = "all_forecasts.csv"
# Optional (added in contract v21); not part of the date availability rule.
FORECASTS_METADATA_KEY = "all_forecasts_metadata.yml"
# Optional (added in contract v36); not part of the date availability rule.
BACKTEST_DAILY_KEY = "portfolio_backtest_daily.csv"
BACKTEST_METADATA_KEY = "portfolio_backtest_metadata.yml"
# Optional (added in contract v56); not part of the date availability rule.
TICKER_NAMES_KEY = "ticker_names.yml"
# Optional (added in contract v58), in the time series folder; not part of
# the date availability rule.
FORECAST_SKILL_KEY = "forecast_skill.csv"
# forecast_skill.csv columns the app shows, and the `exogenous_variable`
# value of the ARIMA row (a value, not a missing cell).
FORECAST_SKILL_COLUMNS = (
    "ticker",
    "exogenous_variable",
    "ar_p",
    "ma_q",
    "order_share",
    "relative_mae",
    "n_evaluated",
)
FORECAST_SKILL_ARIMA = "n/a"

SUPPORTED_ANNUALIZATION = "arithmetic"
SUPPORTED_BACKTEST_ANNUALIZATION = "compounded"
SUPPORTED_UNITS = "percent_per_year"
# portfolio_backtest_daily.csv columns the app plots.
BACKTEST_MAX_SHARPE_WEALTH = "max_sharpe_wealth"
BACKTEST_EQUAL_WEIGHT_WEALTH = "equal_weight_wealth"
# Units portfolio_backtest_metadata.yml must declare for what the app shows.
EXPECTED_BACKTEST_UNITS = {
    "cagr": "percent",
    "cumulative_return": "percent",
    "max_drawdown": "percent",
    "wealth": "usd",
}
# Units of the optional metrics.<portfolio>.annualized_volatility (contract v42).
EXPECTED_BACKTEST_VOLATILITY_UNITS = "percent_per_year"
PLOT_GROUPS = (
    "efficient_frontier",
    "tangency_line",
    "simulated_portfolios",
    "max_sharpe_ratio",
    "min_var_portfolio",
)
ARIMA_SUFFIX = "_arima"
# Optional all_forecasts.csv columns: model orders (v16, `_arima_d` since v18)
# and the naive baseline (v19). Matched by exact suffix.
ORDER_SUFFIXES = ("_arima_p", "_arima_d", "_arima_q")
NAIVE_SUFFIX = "_naive"
# Optional ARIMAX forecast and its orders (contract v54). Matched by exact
# suffix: "T_arimax" does not end with "_arima", and "T_arimax_p" does not
# end with "_arima_p", so the ARIMA lookups never pick these up.
ARIMAX_SUFFIX = "_arimax"
# Since contract v58 there can be several ARIMAX models, one per exogenous
# variable. Each has a key that names its columns (`T_<key>`, `T_<key>_p`,
# ...) and its metadata blocks (`models.<key>`, `ticker_metrics.<t>.<key>`).
# The S&P 500 model keeps the key "arimax" (its v54 columns). A key is
# "arimax" followed by words of two or more lowercase letters and digits,
# each after "_", so no key ends in "_p", "_d", or "_q". The keys are read
# from the metadata, never discovered from the CSV's column names.
ARIMAX_KEY = "arimax"
ARIMAX_MODEL_KEY_RE = re.compile(r"^arimax(?:_[a-z][a-z0-9]+)*$", re.ASCII)
# Units all_forecasts_metadata.yml must declare for the metrics it reports.
EXPECTED_METRIC_UNITS = {
    "rmse": "usd_per_share",
    "mae": "usd_per_share",
    "mape": "percent",
    "relative_mae": "ratio",
    "skill": "ratio",
    "directional_accuracy": "fraction",
}
WEIGHT_ZERO_THRESHOLD = 1e-6
DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})/", re.ASCII)


class DataLoadError(Exception):
    """
    Raised when a backend file is missing, malformed, or does not satisfy
    the interface contract. The message is suitable for display on the UI.
    """


@dataclass(frozen=True)
class PortfolioPoint:
    """
    Annualized (arithmetic) return and risk of a single portfolio, both in
    percent.
    """

    annualized_return: float
    risk: float


@dataclass(frozen=True)
class MaxReturnPortfolio:
    """
    The highest-return portfolio feasible under the optimizer's
    constraints, the top of the efficient frontier (contract v32). The
    point is annualized (arithmetic) and in percent; weights are in percent,
    exactly as delivered (use clean_weights() before display).
    """

    point: PortfolioPoint
    weights: dict[str, float]


@dataclass(frozen=True)
class PortfolioConstraints:
    """
    The optimizer's constraints (contract v32). weight_cap is the largest
    allowed weight of one ticker, in percent; 100 or more means the cap
    does not bind.
    """

    long_only: bool
    fully_invested: bool
    weight_cap: float


@dataclass(frozen=True)
class RandomPortfolioStats:
    """
    Summary of the random portfolios in the .h5 file (contract v32).
    Returns are annualized (arithmetic) and in percent; return_std,
    return_std_uniform_without_cap, and near_frontier_tolerance are in
    percentage points; near_frontier_share is a fraction from 0 to 1.
    """

    count: int
    max_annualized_return: float
    mean_annualized_return: float
    equal_weight_annualized_return: float
    return_std: float
    return_std_uniform_without_cap: float
    near_frontier_tolerance: float
    near_frontier_share: float


@dataclass(frozen=True)
class OptimizationMetadata:
    """
    Contents of optimization_metadata.yml that the frontend uses.

    Returns, risks, and the risk-free rate are annualized and in percent.
    Weights are in percent and are exactly as delivered (including
    floating-point noise); use clean_weights() before display. `weights`
    belongs to the maximum Sharpe ratio portfolio (`optimum_portfolio` in
    the file) and `min_var_weights` to the minimum variance portfolio
    (contract v28+, None for older files).

    Four fields come from optional contract v32 sections and are None for
    older files (or when a section is malformed): the maximum return
    portfolio, each ticker held on its own (`assets`, ticker to annualized
    return and risk), the constraints, and the random portfolio statistics.

    computed_at and contract_version (contract v48, None for older files or
    when malformed) say when the backend run that wrote the date folder
    started, as `YYYY-MM-DDTHH:MM:SSZ` in UTC, and which contract version it
    was written under. A date folder can be computed long after its date
    (contract v47), for example when past dates are backfilled.

    risk_free_rate_source and risk_free_rate_series (contract v57, None for
    older files or when absent) name where the risk-free rate comes from,
    e.g. `massive` and `yield_3_month` (the 3-month constant-maturity
    Treasury yield). Files without them use FRED's `DTB3` (the 3-month
    Treasury bill rate on a discount basis).
    """

    date_from: str
    date_to: str
    tickers: list[str]
    risk_free_rate: float
    risk_free_rate_date: str
    weights: dict[str, float]
    min_var_weights: dict[str, float] | None
    optimum: PortfolioPoint
    sharpe_ratio: float
    min_var: PortfolioPoint
    annualization_method: str
    periods_per_year: int
    max_return: MaxReturnPortfolio | None = None
    assets: dict[str, PortfolioPoint] | None = None
    constraints: PortfolioConstraints | None = None
    random_portfolios: RandomPortfolioStats | None = None
    computed_at: str | None = None
    contract_version: int | None = None
    risk_free_rate_source: str | None = None
    risk_free_rate_series: str | None = None


@dataclass(frozen=True)
class XYData:
    """
    One group from portfolio_optimization_plot_data.h5. xs is annualized
    risk (σ, %) and ys is annualized return (%). xs may contain NaN.
    """

    xs: np.ndarray
    ys: np.ndarray


@dataclass(frozen=True)
class ModelMetrics:
    """
    Accuracy of one forecast model (ARIMA or naive) for one ticker, from
    all_forecasts_metadata.yml. Any value can be None (null in the file).

    rmse and mae are in US dollars per share, mape in percent, and
    directional_accuracy a fraction from 0 to 1 (ARIMA only).
    """

    rmse: float | None
    mae: float | None
    mape: float | None
    directional_accuracy: float | None = None
    n_directional: int | None = None


@dataclass(frozen=True)
class Comparison:
    """
    One model's MAE compared with another's over the same days, from
    all_forecasts_metadata.yml: relative_mae is the ratio of the two MAEs
    (below 1 means the first model was more accurate) and skill is
    1 - relative_mae. Either can be None.
    """

    relative_mae: float | None
    skill: float | None


@dataclass(frozen=True)
class ArimaxMetrics:
    """
    Accuracy of one ARIMAX model for one ticker, from its block of
    `ticker_metrics.<ticker>`: `arimax` (contract v55) or, since v58, the
    block of any other ARIMAX model key. metrics are over n_evaluated days,
    those on which this model, ARIMA, the naive forecast, and the actual
    close are all present (normally the ticker's own n_evaluated, fewer if
    an exogenous value was missing), so different models can cover
    different days. vs_naive and vs_arima compare the model's MAE with
    each other model's on those same days; they come from the backend and
    are never recomputed here.
    """

    metrics: ModelMetrics
    n_evaluated: int | None
    vs_naive: Comparison
    vs_arima: Comparison


@dataclass(frozen=True)
class ExogenousVariable:
    """
    One ARIMAX regressor, from `models.<model_key>.exogenous_variables`
    (contract v55, other model keys since v58): the series' symbol (e.g.
    "I:SPX" or "yield_3_month"), its source, the transform applied (e.g.
    "log_return"), and how many sessions it is lagged. Any value but the
    symbol can be None when absent.
    """

    symbol: str
    source: str | None
    transform: str | None
    lag_sessions: int | None


@dataclass(frozen=True)
class TickerMetrics:
    """
    ARIMA and naive accuracy for one ticker over its evaluation window,
    from all_forecasts_metadata.yml. relative_mae is ARIMA MAE / naive MAE
    (below 1 means ARIMA was more accurate) and skill is 1 - relative_mae
    (above 0 means ARIMA beat the naive forecast). Any value can be None.
    arimax_models maps each ARIMAX model key (`arimax` since contract v55,
    others since v58) to its block; a model is absent for older files, for
    a ticker the model has no block for, or when its block is malformed.
    """

    n_evaluated: int | None
    evaluation_start_date: str | None
    evaluation_end_date: str | None
    arima: ModelMetrics
    naive: ModelMetrics
    relative_mae: float | None
    skill: float | None
    arimax_models: dict[str, ArimaxMetrics] = field(default_factory=dict)


@dataclass(frozen=True)
class ForecastsMetadata:
    """
    Contents of all_forecasts_metadata.yml (contract v21) that the frontend
    uses. Ticker keys in ticker_metrics are lowercase, as in the file; look
    tickers up with metrics_for(), which ignores case. The ARIMA order
    selection rule and its tie-break are optional free text from the
    backend (the tie-break since v23), None when absent.
    arimax_models maps each ARIMAX model key in `models` (`arimax` since
    contract v55, one key per exogenous variable since v58), `arimax` first
    and the others in file order, to its regressors (an empty list when the
    block names none it can read). It is empty for older files.
    """

    training_window_start_date: str
    training_window_end_date: str
    forecast_date: str
    training_window_returns: int
    horizon_trading_days: int
    target_trading_days: int
    evaluation_start_date: str | None
    evaluation_end_date: str | None
    arima_description: str | None
    naive_description: str | None
    arima_order_selection: str | None
    arima_order_selection_tie_break: str | None
    ticker_metrics: dict[str, TickerMetrics]
    arimax_models: dict[str, list[ExogenousVariable]] = field(default_factory=dict)

    def metrics_for(self, ticker: str) -> TickerMetrics | None:
        """
        Return the metrics for a ticker, matching case-insensitively.

        Parameters
        ----------
        ticker : str
            Ticker in any case, e.g. "XBI".

        Returns
        -------
        TickerMetrics | None
            The ticker's metrics, or None if the file has none for it.
        """
        return self.ticker_metrics.get(ticker.lower())


@dataclass(frozen=True)
class BacktestMetrics:
    """
    Realized results of one back test portfolio, in percent. cagr is
    compounded (not the arithmetic annualized returns of
    optimization_metadata.yml), cumulative_return is the compounded total
    over the scored days, and max_drawdown is zero or negative.
    annualized_volatility (contract v42, None for older files) is realized
    over the scored days, unlike the in-sample `risk` fields of
    optimization_metadata.yml.
    """

    cagr: float
    cumulative_return: float
    max_drawdown: float
    annualized_volatility: float | None = None


@dataclass(frozen=True)
class FinalOptimization:
    """
    The live optimization as recorded in portfolio_backtest_metadata.yml
    (contract v38). The point is annualized (arithmetic) and in percent.
    """

    date: str
    point: PortfolioPoint
    sharpe_ratio: float


@dataclass(frozen=True)
class BacktestMetadata:
    """
    Contents of portfolio_backtest_metadata.yml (contract v36) that the
    frontend uses. initial_wealth_date is the close at which the back test
    starts at $1.00, and start_date the first scored day after it. The
    window lengths are backend settings. fallback_assumption is the
    backend's description of the fallback, None when absent.
    final_optimization is None for files before v38 (or when the section is
    malformed).
    """

    initial_wealth_date: str
    start_date: str
    end_date: str
    trading_days: int
    training_window_returns: int
    rebalance_interval_sessions: int
    rebalance_count: int
    fallback_count: int
    max_sharpe: BacktestMetrics
    equal_weight: BacktestMetrics
    fallback_assumption: str | None = None
    final_optimization: FinalOptimization | None = None


def key_date(key: str) -> str | None:
    """
    Return the date prefix of a key relative to its top-level folder.

    Parameters
    ----------
    key : str
        Key with the `<folder>/` prefix removed, such as
        "2026-10-09/all_forecasts.csv".

    Returns
    -------
    str | None
        The `YYYY-MM-DD` date, or None if the key does not start with a
        valid date prefix (including impossible dates such as 2026-13-40
        and stale objects left directly under the folder by contract v8
        and earlier).
    """
    match = DATE_PREFIX_RE.match(key)
    if match is None:
        return None
    try:
        datetime.date.fromisoformat(match.group(1))
    except ValueError:
        return None
    return match.group(1)


def marker_dates(keys: Iterable[str], filename: str) -> set[str]:
    """
    Find the dates whose folder contains a given file.

    Only keys of exactly the form `YYYY-MM-DD/<filename>` count; keys
    without a valid date prefix or nested deeper are ignored.

    Parameters
    ----------
    keys : Iterable[str]
        Every key listed from one top-level folder, relative to it.

    filename : str
        File name to look for, such as OPTIMIZATION_METADATA_KEY.

    Returns
    -------
    set[str]
        Dates (`YYYY-MM-DD`) that contain the file.
    """
    dates = set()
    for key in keys:
        date = key_date(key)
        if date is not None and key == f"{date}/{filename}":
            dates.add(date)
    return dates


def available_dates(
    portfolio_keys: Iterable[str], forecast_keys: Iterable[str]
) -> list[str]:
    """
    Find the dates that are complete in both top-level folders.

    Per the contract, a date is available only when the portfolio folder
    has `YYYY-MM-DD/optimization_metadata.yml` (uploaded last, so it marks
    a complete date) and the time series folder has
    `YYYY-MM-DD/all_forecasts.csv`. Dates need not be consecutive.

    Parameters
    ----------
    portfolio_keys : Iterable[str]
        Every key in the S3_PORTFOLIO_OPTIMIZATION_FOLDER folder, relative to
        the folder.

    forecast_keys : Iterable[str]
        Every key in the S3_TIME_SERIES_FOLDER folder, relative to the folder.

    Returns
    -------
    list[str]
        Available dates, newest first.
    """
    dates = marker_dates(portfolio_keys, OPTIMIZATION_METADATA_KEY) & marker_dates(
        forecast_keys, FORECASTS_KEY
    )
    return sorted(dates, reverse=True)


def _require_file(path: str, key: str) -> None:
    """
    Raise DataLoadError if a local copy of a bucket file does not exist.

    Parameters
    ----------
    path : str
        Local path of the downloaded file.

    key : str
        Bucket key of the file, used in the error message.
    """
    if not os.path.isfile(path):
        raise DataLoadError(f"`{key}` is not available.")


def _read_yaml_mapping(path: str, file_key: str) -> dict:
    """
    Read a YAML file that must contain a mapping at the top level.

    Parameters
    ----------
    path : str
        Local path of the downloaded file.

    file_key : str
        File name, used in error messages.

    Returns
    -------
    dict
        Parsed YAML document.
    """
    _require_file(path, file_key)
    try:
        with open(path, "r", encoding="utf-8") as file:
            document = yaml.safe_load(file)
    except (yaml.YAMLError, UnicodeDecodeError):
        raise DataLoadError(f"`{file_key}` is not valid YAML.")
    if not isinstance(document, dict):
        raise DataLoadError(f"`{file_key}` is not a YAML mapping.")
    return document


def _get(mapping: dict, dotted_path: str, file_key: str = OPTIMIZATION_METADATA_KEY):
    """
    Look up a nested key in a parsed YAML mapping.

    Parameters
    ----------
    mapping : dict
        Parsed YAML document.

    dotted_path : str
        Path such as "optimum_portfolio.weights".

    file_key : str
        File name, used in error messages.

    Returns
    -------
    Any
        The value at that path.
    """
    node = mapping
    for key in dotted_path.split("."):
        if not isinstance(node, dict) or key not in node:
            raise DataLoadError(
                f"`{file_key}` is missing required key `{dotted_path}`."
            )
        node = node[key]
    return node


def _get_float(
    mapping: dict, dotted_path: str, file_key: str = OPTIMIZATION_METADATA_KEY
) -> float:
    """
    Look up a nested key in a parsed YAML mapping and convert it to float.

    Parameters
    ----------
    mapping : dict
        Parsed YAML document.

    dotted_path : str
        Path such as "optimum_portfolio.risk".

    file_key : str
        File name, used in error messages.

    Returns
    -------
    float
        The value at that path.
    """
    value = _get(mapping, dotted_path, file_key)
    try:
        return float(value)
    except (TypeError, ValueError):
        raise DataLoadError(f"`{file_key}` key `{dotted_path}` is not a number.")


def _parse_weights(node, dotted_path: str) -> dict[str, float]:
    """
    Validate a portfolio weight map from optimization_metadata.yml.

    Parameters
    ----------
    node : Any
        The parsed `weights` mapping (ticker to weight in percent).

    dotted_path : str
        Path of the map, used in error messages.

    Returns
    -------
    dict[str, float]
        Ticker to weight in percent, exactly as delivered (floating-point
        noise included; see clean_weights()).
    """
    if not isinstance(node, dict) or not node:
        raise DataLoadError(
            f"`{OPTIMIZATION_METADATA_KEY}` key `{dotted_path}` is empty."
        )
    try:
        return {str(ticker): float(weight) for ticker, weight in node.items()}
    except (TypeError, ValueError):
        raise DataLoadError(
            f"`{OPTIMIZATION_METADATA_KEY}` key `{dotted_path}` has a non-numeric weight."
        )


def _parse_max_return(document: dict) -> MaxReturnPortfolio:
    """
    Parse the `max_return_portfolio` section (contract v32).

    Parameters
    ----------
    document : dict
        Parsed optimization_metadata.yml.

    Returns
    -------
    MaxReturnPortfolio
        Its annualized return and risk (percent) and weights.
    """
    return MaxReturnPortfolio(
        point=PortfolioPoint(
            annualized_return=_get_float(
                document, "max_return_portfolio.annualized_return"
            ),
            risk=_get_float(document, "max_return_portfolio.risk"),
        ),
        weights=_parse_weights(
            _get(document, "max_return_portfolio.weights"),
            "max_return_portfolio.weights",
        ),
    )


def _parse_assets(document: dict) -> dict[str, PortfolioPoint]:
    """
    Parse the `assets` section (contract v32): each ticker held on its own.

    Ticker keys are looked up directly rather than by dotted path, so a
    ticker containing a dot cannot be misread as a nested key.

    Parameters
    ----------
    document : dict
        Parsed optimization_metadata.yml.

    Returns
    -------
    dict[str, PortfolioPoint]
        Ticker (uppercase, as in the file) to annualized return and risk
        in percent.
    """
    node = _get(document, "assets")
    if not isinstance(node, dict) or not node:
        raise DataLoadError(f"`{OPTIMIZATION_METADATA_KEY}` key `assets` is empty.")
    assets = {}
    for ticker, stats in node.items():
        values = {}
        for field in ("annualized_return", "risk"):
            path = f"assets.{ticker}.{field}"
            if not isinstance(stats, dict) or field not in stats:
                raise DataLoadError(
                    f"`{OPTIMIZATION_METADATA_KEY}` is missing key `{path}`."
                )
            try:
                values[field] = float(stats[field])
            except (TypeError, ValueError):
                raise DataLoadError(
                    f"`{OPTIMIZATION_METADATA_KEY}` key `{path}` is not a number."
                )
        assets[str(ticker)] = PortfolioPoint(**values)
    return assets


def _parse_constraints(document: dict) -> PortfolioConstraints:
    """
    Parse the `constraints` section (contract v32).

    Parameters
    ----------
    document : dict
        Parsed optimization_metadata.yml.

    Returns
    -------
    PortfolioConstraints
        Long-only, fully invested, and the weight cap in percent.
    """
    flags = {}
    for field in ("long_only", "fully_invested"):
        value = _get(document, f"constraints.{field}")
        if not isinstance(value, bool):
            raise DataLoadError(
                f"`{OPTIMIZATION_METADATA_KEY}` key `constraints.{field}` is not "
                "true or false."
            )
        flags[field] = value
    return PortfolioConstraints(
        weight_cap=_get_float(document, "constraints.weight_cap"), **flags
    )


def _parse_random_portfolios(document: dict) -> RandomPortfolioStats:
    """
    Parse the `random_portfolios` section (contract v32). Keys the app does
    not show (`random_seed`, `sampling`) are ignored.

    Parameters
    ----------
    document : dict
        Parsed optimization_metadata.yml.

    Returns
    -------
    RandomPortfolioStats
        The statistics, in the units the contract gives.
    """
    fields = (
        "max_annualized_return",
        "mean_annualized_return",
        "equal_weight_annualized_return",
        "return_std",
        "return_std_uniform_without_cap",
        "near_frontier_tolerance",
        "near_frontier_share",
    )
    values = {
        field: _get_float(document, f"random_portfolios.{field}") for field in fields
    }
    if not 0.0 <= values["near_frontier_share"] <= 1.0:
        raise DataLoadError(
            f"`{OPTIMIZATION_METADATA_KEY}` key `random_portfolios.near_frontier_share` "
            "is not a fraction from 0 to 1."
        )
    count = _get_float(document, "random_portfolios.count")
    if not count.is_integer() or count < 1:
        raise DataLoadError(
            f"`{OPTIMIZATION_METADATA_KEY}` key `random_portfolios.count` is not a "
            "positive whole number."
        )
    return RandomPortfolioStats(count=int(count), **values)


def _optional_section(document: dict, key: str, parser):
    """
    Parse an optional section of a YAML file, such as the contract v32
    sections of optimization_metadata.yml. A missing section (older files)
    gives None; a malformed one is ignored with a console message, so the
    rest of the file can still be shown.

    Parameters
    ----------
    document : dict
        Parsed YAML document.

    key : str
        Top-level key of the section.

    parser : Callable[[dict], Any]
        Function that parses the section from the document, raising
        DataLoadError if it is malformed.

    Returns
    -------
    Any | None
        The parsed section, or None.
    """
    if key not in document:
        return None
    try:
        return parser(document)
    except DataLoadError as error:
        print(f"Ignoring optional section `{key}`: {error}")
        return None


def load_optimization_metadata(path: str) -> OptimizationMetadata:
    """
    Load and validate optimization_metadata.yml.

    Files without an `annualization` key predate contract v4 (compounded
    return, no Sharpe ratio or minimum variance portfolio) and are rejected.
    The minimum variance portfolio's weights (contract v28) are optional:
    they are None when absent (older files) and, if malformed, ignored
    with a console message so the rest of the file can still be shown. The
    four contract v32 sections (`max_return_portfolio`, `assets`,
    `constraints`, `random_portfolios`) are optional in the same way, each
    on its own, and so are the contract v48 keys `computed_at` and
    `contract_version` (None when absent or malformed) and the contract v57
    keys `risk_free_rate.source` and `risk_free_rate.series` (None when
    absent).

    Parameters
    ----------
    path : str
        Local path of the downloaded file.

    Returns
    -------
    OptimizationMetadata
        Validated metadata.
    """
    document = _read_yaml_mapping(path, OPTIMIZATION_METADATA_KEY)
    if "annualization" not in document:
        raise DataLoadError(
            f"`{OPTIMIZATION_METADATA_KEY}` predates interface contract v4 "
            "(no `annualization` key). Rerun the backend to produce current data."
        )
    method = str(_get(document, "annualization.method"))
    if method != SUPPORTED_ANNUALIZATION:
        raise DataLoadError(
            f"`{OPTIMIZATION_METADATA_KEY}` uses unsupported annualization "
            f"method `{method}`."
        )

    tickers = _get(document, "tickers")
    if not isinstance(tickers, list) or not tickers:
        raise DataLoadError(f"`{OPTIMIZATION_METADATA_KEY}` key `tickers` is empty.")
    weights = _parse_weights(
        _get(document, "optimum_portfolio.weights"), "optimum_portfolio.weights"
    )
    min_var_weights = None
    min_var_node = document.get("min_var_portfolio")
    if isinstance(min_var_node, dict) and "weights" in min_var_node:
        try:
            min_var_weights = _parse_weights(
                min_var_node["weights"], "min_var_portfolio.weights"
            )
        except DataLoadError as error:
            print(f"Ignoring optional minimum variance weights: {error}")

    return OptimizationMetadata(
        date_from=str(_get(document, "date_updated.date_from")),
        date_to=str(_get(document, "date_updated.date_to")),
        tickers=[str(ticker) for ticker in tickers],
        risk_free_rate=_get_float(document, "risk_free_rate.risk_free_rate"),
        risk_free_rate_date=str(_get(document, "risk_free_rate.risk_free_rate_date"))[
            :10
        ],
        weights=weights,
        min_var_weights=min_var_weights,
        optimum=PortfolioPoint(
            annualized_return=_get_float(
                document, "optimum_portfolio.annualized_return"
            ),
            risk=_get_float(document, "optimum_portfolio.risk"),
        ),
        sharpe_ratio=_get_float(document, "optimum_portfolio.sharpe_ratio"),
        min_var=PortfolioPoint(
            annualized_return=_get_float(
                document, "min_var_portfolio.annualized_return"
            ),
            risk=_get_float(document, "min_var_portfolio.risk"),
        ),
        annualization_method=method,
        periods_per_year=int(_get_float(document, "annualization.periods_per_year")),
        max_return=_optional_section(document, "max_return_portfolio", _parse_max_return),
        assets=_optional_section(document, "assets", _parse_assets),
        constraints=_optional_section(document, "constraints", _parse_constraints),
        random_portfolios=_optional_section(
            document, "random_portfolios", _parse_random_portfolios
        ),
        computed_at=_optional_utc_timestamp(document, "computed_at"),
        contract_version=_optional_int(document, "contract_version"),
        risk_free_rate_source=_optional_str(document.get("risk_free_rate"), "source"),
        risk_free_rate_series=_optional_str(document.get("risk_free_rate"), "series"),
    )


def clean_weights(weights: dict[str, float]) -> dict[str, float]:
    """
    Replace floating-point noise in portfolio weights with exact zeros.

    Weights with absolute value below WEIGHT_ZERO_THRESHOLD (in percent)
    are set to 0.0. Other weights are returned unchanged; round them for
    display. The weights are not renormalized, so they sum to 100 only
    within the optimizer's tolerance.

    Parameters
    ----------
    weights : dict[str, float]
        Ticker to weight in percent.

    Returns
    -------
    dict[str, float]
        Ticker to cleaned weight in percent.
    """
    return {
        ticker: 0.0 if abs(weight) < WEIGHT_ZERO_THRESHOLD else weight
        for ticker, weight in weights.items()
    }


def _attr_str(value) -> str:
    """
    Convert an HDF5 string attribute (str or bytes) to str.

    Parameters
    ----------
    value : str | bytes
        Attribute value read with h5py.

    Returns
    -------
    str
        Decoded attribute value.
    """
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def load_plot_data(path: str) -> dict[str, XYData]:
    """
    Load and validate portfolio_optimization_plot_data.h5.

    Files without a root `annualization` attribute predate contract v4
    (daily values) and are rejected, as are files whose units are not
    annualized percent. Array lengths are read from the file.

    Parameters
    ----------
    path : str
        Local path of the downloaded file.

    Returns
    -------
    dict[str, XYData]
        Group name (see PLOT_GROUPS) to its xs and ys arrays.
    """
    _require_file(path, PLOT_DATA_KEY)
    try:
        with h5py.File(path, "r") as hf:
            if "annualization" not in hf.attrs:
                raise DataLoadError(
                    f"`{PLOT_DATA_KEY}` predates interface contract v4 (daily "
                    "values, no `annualization` attribute). Rerun the backend to "
                    "produce current data."
                )
            method = _attr_str(hf.attrs["annualization"])
            if method != SUPPORTED_ANNUALIZATION:
                raise DataLoadError(
                    f"`{PLOT_DATA_KEY}` uses unsupported annualization method "
                    f"`{method}`."
                )
            for attr in ("return_units", "risk_units"):
                units = _attr_str(hf.attrs.get(attr, ""))
                if units != SUPPORTED_UNITS:
                    raise DataLoadError(
                        f"`{PLOT_DATA_KEY}` attribute `{attr}` is `{units}`, "
                        f"expected `{SUPPORTED_UNITS}`."
                    )
            plot_data = {}
            for group in PLOT_GROUPS:
                for dataset in ("xs", "ys"):
                    if f"{group}/{dataset}" not in hf:
                        raise DataLoadError(
                            f"`{PLOT_DATA_KEY}` is missing dataset `{group}/{dataset}`."
                        )
                xs = np.asarray(hf[f"{group}/xs"][:], dtype=float)
                ys = np.asarray(hf[f"{group}/ys"][:], dtype=float)
                if xs.ndim != 1 or xs.shape != ys.shape or xs.size == 0:
                    raise DataLoadError(
                        f"`{PLOT_DATA_KEY}` group `{group}` must hold two non-empty "
                        "one-dimensional arrays of equal length."
                    )
                plot_data[group] = XYData(xs=xs, ys=ys)
    except OSError:
        raise DataLoadError(f"`{PLOT_DATA_KEY}` is not a readable HDF5 file.")
    return plot_data


def optimization_files_agree(
    metadata: OptimizationMetadata,
    plot_data: dict[str, XYData],
    rel_tol: float = 1e-6,
) -> bool:
    """
    Check that the YAML and HDF5 files come from the same backend run.

    The backend uploads the two files one after the other, so for a few
    seconds they can come from different runs. Within one run, the
    max Sharpe ratio and minimum variance points in the HDF5 file equal
    the YAML values.

    Parameters
    ----------
    metadata : OptimizationMetadata
        Loaded optimization_metadata.yml.

    plot_data : dict[str, XYData]
        Loaded portfolio_optimization_plot_data.h5.

    rel_tol : float
        Relative tolerance for the comparison.

    Returns
    -------
    bool
        True if both points match.
    """
    pairs = [
        (plot_data["max_sharpe_ratio"], metadata.optimum),
        (plot_data["min_var_portfolio"], metadata.min_var),
    ]
    return all(
        math.isclose(xy.xs[0], point.risk, rel_tol=rel_tol)
        and math.isclose(xy.ys[0], point.annualized_return, rel_tol=rel_tol)
        for xy, point in pairs
    )


def forecast_tickers(columns) -> list[str]:
    """
    Find the tickers in all_forecasts.csv.

    A ticker T is present when the file has both a `T_arima` forecast
    column and a `T` actual-price column. Other columns are ignored.
    Matching is by exact suffix, so `T_arimax` (contract v54), which ends
    with `_arimax`, is never taken for an ARIMA forecast column.

    Parameters
    ----------
    columns : Iterable[str]
        Column names of the forecasts DataFrame.

    Returns
    -------
    list[str]
        Sorted tickers.
    """
    names = {str(column) for column in columns}
    return sorted(
        name[: -len(ARIMA_SUFFIX)]
        for name in names
        if name.endswith(ARIMA_SUFFIX) and name[: -len(ARIMA_SUFFIX)] in names
    )


def _clean_optional_column(df: pd.DataFrame, column: str, whole_numbers: bool) -> None:
    """
    Convert an optional all_forecasts.csv column to numbers in place.

    Empty cells become missing values. If any non-empty cell is not a
    number (or, for whole_numbers, not a whole number), the column is
    dropped so the rest of the file can still be used.

    Parameters
    ----------
    df : pd.DataFrame
        Forecasts being loaded.

    column : str
        Column name; nothing happens if it is absent.

    whole_numbers : bool
        True for model order columns, which become nullable integers
        (pandas "Int64"); False for float columns.
    """
    if column not in df.columns:
        return
    original = df[column]
    converted = pd.to_numeric(original, errors="coerce")
    malformed = converted.isna() & original.notna()
    if whole_numbers:
        malformed |= converted.notna() & (converted % 1 != 0)
    if malformed.any():
        print(f"Ignoring malformed optional column {column} in {FORECASTS_KEY}.")
        # In place (the caller's DataFrame); pandas 3.1 deprecates inplace=.
        del df[column]
        return
    df[column] = converted.astype("Int64") if whole_numbers else converted.astype(float)


def model_orders(
    df: pd.DataFrame, ticker: str, suffixes: tuple[str, str, str]
) -> pd.DataFrame:
    """
    Return the model orders behind each of a ticker's forecasts, read from
    the three order columns named by exact suffix (`T` + suffix).

    Orders are missing on rows with no forecast and for columns the date
    folder does not have.

    Parameters
    ----------
    df : pd.DataFrame
        Forecasts from load_forecasts().

    ticker : str
        The ticker.

    suffixes : tuple[str, str, str]
        The `p`, `d`, and `q` column suffixes: ORDER_SUFFIXES for ARIMA or
        arimax_order_suffixes(model_key) for an ARIMAX model.

    Returns
    -------
    pd.DataFrame
        Columns `p`, `d`, `q` (nullable integers), indexed like df.
    """
    orders = pd.DataFrame(index=df.index)
    for name, suffix in zip(("p", "d", "q"), suffixes):
        column = f"{ticker}{suffix}"
        if column in df.columns:
            orders[name] = df[column]
        else:
            orders[name] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    return orders


def arima_orders(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Return the ARIMA model orders behind each of a ticker's forecasts.

    `p`, `d`, and `q` describe ARIMA(p, d, q) on log prices (the model is
    fit as ARIMA(p, 0, q) on daily log returns). Orders are missing on rows
    with no forecast and for columns the date folder does not have (no
    order columns before contract v16, no `d` before v18). The ARIMAX order
    columns (`T_arimax_p`, ...) are never read here.

    Parameters
    ----------
    df : pd.DataFrame
        Forecasts from load_forecasts().

    ticker : str
        The ticker.

    Returns
    -------
    pd.DataFrame
        Columns `p`, `d`, `q` (nullable integers), indexed like df.
    """
    return model_orders(df, ticker, ORDER_SUFFIXES)


def arimax_order_suffixes(model_key: str = ARIMAX_KEY) -> tuple[str, str, str]:
    """
    Return the `p`, `d`, and `q` column suffixes of an ARIMAX model.

    Parameters
    ----------
    model_key : str
        The model's key, e.g. "arimax" (contract v54) or "arimax_vix"
        (v58).

    Returns
    -------
    tuple[str, str, str]
        E.g. ("_arimax_vix_p", "_arimax_vix_d", "_arimax_vix_q").
    """
    return (f"_{model_key}_p", f"_{model_key}_d", f"_{model_key}_q")


def arimax_orders(
    df: pd.DataFrame, ticker: str, model_key: str = ARIMAX_KEY
) -> pd.DataFrame:
    """
    Return the orders of one ARIMAX model behind each of a ticker's
    forecasts (contract v54; other models since v58).

    `p`, `d`, and `q` describe ARIMAX(p, d, q) on log prices: a regression
    of daily log returns on the exogenous variables with ARMA(p, q) errors.
    Unlike ARIMA's, (p, q) = (0, 0) can occur. Orders are missing on rows
    with no forecast from this model and for date folders without the
    columns. Columns are found by exact name, so `T_arimax_vix_p` is never
    read for the `arimax` model.

    Parameters
    ----------
    df : pd.DataFrame
        Forecasts from load_forecasts().

    ticker : str
        The ticker.

    model_key : str
        The ARIMAX model's key; "arimax" by default.

    Returns
    -------
    pd.DataFrame
        Columns `p`, `d`, `q` (nullable integers), indexed like df.
    """
    return model_orders(df, ticker, arimax_order_suffixes(model_key))


def arimax_column(
    df: pd.DataFrame, ticker: str, model_key: str = ARIMAX_KEY
) -> str | None:
    """
    Return the name of a ticker's forecast column for one ARIMAX model, if
    present.

    Parameters
    ----------
    df : pd.DataFrame
        Forecasts from load_forecasts().

    ticker : str
        The ticker.

    model_key : str
        The ARIMAX model's key; "arimax" by default.

    Returns
    -------
    str | None
        `T_<model_key>`, e.g. `T_arimax`, or None if the date folder does
        not have it (before contract v54 for `arimax`, v58 for the others).
    """
    column = f"{ticker}_{model_key}"
    return column if column in df.columns else None


def arimax_model_keys(forecasts_metadata: "ForecastsMetadata | None") -> list[str]:
    """
    Return the keys of the ARIMAX models whose forecasts a date's
    all_forecasts.csv can hold.

    The keys are read from the metadata (`models.<key>`, contract v55 and
    v58), never discovered from the CSV's column names. A date without
    them (before v55, or without the metadata) can still have the v54
    `T_arimax` columns, whose key is fixed by the contract, so "arimax" is
    always included, first.

    Parameters
    ----------
    forecasts_metadata : ForecastsMetadata | None
        The date's loaded forecasts metadata, if any.

    Returns
    -------
    list[str]
        "arimax", then the other model keys in file order.
    """
    keys = [ARIMAX_KEY]
    if forecasts_metadata is not None:
        keys += [key for key in forecasts_metadata.arimax_models if key != ARIMAX_KEY]
    return keys


def naive_column(df: pd.DataFrame, ticker: str) -> str | None:
    """
    Return the name of a ticker's naive-forecast column, if present.

    Parameters
    ----------
    df : pd.DataFrame
        Forecasts from load_forecasts().

    ticker : str
        The ticker.

    Returns
    -------
    str | None
        `T_naive`, or None if the date folder predates contract v19.
    """
    column = f"{ticker}{NAIVE_SUFFIX}"
    return column if column in df.columns else None


def load_forecasts(
    path: str, arimax_keys: Iterable[str] = (ARIMAX_KEY,)
) -> pd.DataFrame:
    """
    Load and validate all_forecasts.csv.

    The index is `pred_date`, normalized to dates (the time of day in the
    file has no meaning) and sorted ascending. Actual-price columns are
    NaN on rows with no actual value yet (the live forecast row), and
    `T_arima` can be NaN where the previous close was missing (v20).

    Optional columns are converted when present: `T_naive` (v19) and each
    ARIMAX model's `T_<model_key>` (`T_arimax` since v54, others since v58)
    to float, and `T_arima_p`, `T_arima_d`, `T_arima_q` (v16, v18) and each
    ARIMAX model's `T_<model_key>_p`, `_d`, `_q` to nullable integers. A
    malformed optional column is dropped rather than rejecting the file.
    Columns are found by exact name, so the ARIMAX columns are never
    mistaken for ARIMA ones, nor one ARIMAX model's for another's. Columns
    of models not in arimax_keys are left as read and are not used.

    Parameters
    ----------
    path : str
        Local path of the downloaded file.

    arimax_keys : Iterable[str]
        Keys of the ARIMAX models to convert, from arimax_model_keys();
        "arimax" alone by default.

    Returns
    -------
    pd.DataFrame
        Forecasts indexed by date, with numeric `T` and `T_arima` columns
        for each ticker returned by forecast_tickers(), plus any optional
        columns present.
    """
    _require_file(path, FORECASTS_KEY)
    try:
        df = pd.read_csv(path, index_col="pred_date", encoding="utf-8")
        df.index = pd.to_datetime(df.index).normalize()
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        raise DataLoadError(f"`{FORECASTS_KEY}` is not a readable CSV file.")
    except ValueError:
        raise DataLoadError(f"`{FORECASTS_KEY}` needs a `pred_date` column of dates.")
    tickers = forecast_tickers(df.columns)
    if not tickers:
        raise DataLoadError(
            f"`{FORECASTS_KEY}` has no ticker with both `T` and `T_arima` columns."
        )
    for ticker in tickers:
        for column in (ticker, f"{ticker}{ARIMA_SUFFIX}"):
            try:
                df[column] = pd.to_numeric(df[column], errors="raise")
            except (TypeError, ValueError):
                raise DataLoadError(
                    f"`{FORECASTS_KEY}` column `{column}` is not numeric."
                )
        _clean_optional_column(df, f"{ticker}{NAIVE_SUFFIX}", whole_numbers=False)
        for suffix in ORDER_SUFFIXES:
            _clean_optional_column(df, f"{ticker}{suffix}", whole_numbers=True)
        for model_key in arimax_keys:
            _clean_optional_column(df, f"{ticker}_{model_key}", whole_numbers=False)
            for suffix in arimax_order_suffixes(model_key):
                _clean_optional_column(df, f"{ticker}{suffix}", whole_numbers=True)
    df.index.name = "pred_date"
    return df.sort_index()


def _optional_utc_timestamp(node, key: str) -> str | None:
    """
    Return a UTC timestamp value (contract v48 `computed_at`) as a string
    in the contract's `YYYY-MM-DDTHH:MM:SSZ` form, or None if missing or
    null.

    The backend writes it as a string, but an unquoted ISO timestamp is
    loaded by YAML as a datetime; that is converted back to the contract's
    form (in UTC) so both read the same. Any other value is returned as a
    string, unchanged.

    Parameters
    ----------
    node : Any
        A parsed YAML mapping (anything else counts as missing).

    key : str
        Key to look up.

    Returns
    -------
    str | None
        The timestamp as a string, or None.
    """
    if not isinstance(node, dict) or node.get(key) is None:
        return None
    value = node[key]
    if isinstance(value, datetime.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(datetime.timezone.utc).replace(tzinfo=None)
        return value.strftime(UTC_TIMESTAMP_FORMAT)
    return str(value)


def _optional_int(node, key: str) -> int | None:
    """
    Return a mapping value as a whole number, or None if it is missing,
    null, or not a whole number (booleans count as not a number).

    Parameters
    ----------
    node : Any
        A parsed YAML mapping (anything else counts as missing).

    key : str
        Key to look up.

    Returns
    -------
    int | None
        The value as an int, or None.
    """
    if not isinstance(node, dict):
        return None
    value = node.get(key)
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _optional_str(node, key: str) -> str | None:
    """
    Return a mapping value as a string, or None if missing or null.

    Parameters
    ----------
    node : Any
        A parsed YAML mapping (anything else counts as missing).

    key : str
        Key to look up.

    Returns
    -------
    str | None
        The value as a string, or None.
    """
    if not isinstance(node, dict) or node.get(key) is None:
        return None
    return str(node[key])


def _optional_number(
    node, key: str, dotted_path: str, integer: bool = False
) -> float | int | None:
    """
    Return a mapping value as a number, or None if missing or null.

    Parameters
    ----------
    node : Any
        A parsed YAML mapping (anything else counts as missing).

    key : str
        Key to look up.

    dotted_path : str
        Full path of the key, used in the error message.

    integer : bool
        Return an int instead of a float.

    Returns
    -------
    float | int | None
        The value, or None.
    """
    if not isinstance(node, dict) or node.get(key) is None:
        return None
    try:
        return int(node[key]) if integer else float(node[key])
    except (TypeError, ValueError):
        raise DataLoadError(
            f"`{FORECASTS_METADATA_KEY}` key `{dotted_path}` is not a number."
        )


def _model_metrics(node, dotted_path: str) -> ModelMetrics:
    """
    Read one model's metrics block from all_forecasts_metadata.yml.

    Parameters
    ----------
    node : Any
        The `arima` or `naive` mapping (missing counts as all-null).

    dotted_path : str
        Path of the block, used in error messages.

    Returns
    -------
    ModelMetrics
        The metrics, with None for anything missing or null.
    """
    return ModelMetrics(
        rmse=_optional_number(node, "rmse", f"{dotted_path}.rmse"),
        mae=_optional_number(node, "mae", f"{dotted_path}.mae"),
        mape=_optional_number(node, "mape", f"{dotted_path}.mape"),
        directional_accuracy=_optional_number(
            node, "directional_accuracy", f"{dotted_path}.directional_accuracy"
        ),
        n_directional=_optional_number(
            node, "n_directional", f"{dotted_path}.n_directional", integer=True
        ),
    )


def _comparison(node, dotted_path: str) -> Comparison:
    """
    Read one comparison block (`vs_naive` or `vs_arima`) of the ARIMAX
    metrics.

    Parameters
    ----------
    node : Any
        The comparison mapping (missing counts as all-null).

    dotted_path : str
        Path of the block, used in error messages.

    Returns
    -------
    Comparison
        Relative MAE and skill, None where missing or null.
    """
    return Comparison(
        relative_mae=_optional_number(
            node, "relative_mae", f"{dotted_path}.relative_mae"
        ),
        skill=_optional_number(node, "skill", f"{dotted_path}.skill"),
    )


def _parse_arimax_metrics(node, dotted_path: str) -> ArimaxMetrics | None:
    """
    Read one of a ticker's optional ARIMAX model blocks (`arimax` since
    contract v55, other model keys since v58).

    The block is optional: it is None when absent (older files), and when
    malformed it is ignored with a console message, so the ARIMA and naive
    metrics and the other models can still be shown.

    Parameters
    ----------
    node : Any
        The model's mapping of `ticker_metrics.<ticker>`, if any.

    dotted_path : str
        Path of the block, used in messages.

    Returns
    -------
    ArimaxMetrics | None
        The ARIMAX metrics, or None.
    """
    if node is None:
        return None
    try:
        if not isinstance(node, dict):
            raise DataLoadError(f"`{dotted_path}` is not a mapping.")
        return ArimaxMetrics(
            metrics=_model_metrics(node, dotted_path),
            n_evaluated=_optional_number(
                node, "n_evaluated", f"{dotted_path}.n_evaluated", integer=True
            ),
            vs_naive=_comparison(node.get("vs_naive"), f"{dotted_path}.vs_naive"),
            vs_arima=_comparison(node.get("vs_arima"), f"{dotted_path}.vs_arima"),
        )
    except DataLoadError as error:
        print(f"Ignoring optional ARIMAX metrics: {error}")
        return None


def _parse_exogenous_variables(block, model_key: str) -> list[ExogenousVariable]:
    """
    Read one ARIMAX model's regressors from
    `models.<model_key>.exogenous_variables` (contract v55; other model
    keys since v58).

    A missing or malformed list (with a console message) gives an empty
    list, and entries without a symbol are skipped, so the model can still
    be offered without naming its regressor.

    Parameters
    ----------
    block : Any
        The `models.<model_key>` mapping.

    model_key : str
        The model's key, used in messages.

    Returns
    -------
    list[ExogenousVariable]
        The regressors, in file order; empty if none could be read.
    """
    entries = block.get("exogenous_variables") if isinstance(block, dict) else None
    if not isinstance(entries, list):
        if entries is not None:
            print(f"Ignoring malformed `models.{model_key}.exogenous_variables`.")
        return []
    variables = []
    for entry in entries:
        symbol = _optional_str(entry, "symbol")
        if symbol is None:
            continue
        variables.append(
            ExogenousVariable(
                symbol=symbol,
                source=_optional_str(entry, "source"),
                transform=_optional_str(entry, "transform"),
                lag_sessions=_optional_int(entry, "lag_sessions"),
            )
        )
    return variables


def _parse_arimax_models(models: dict) -> dict[str, list[ExogenousVariable]]:
    """
    Find the ARIMAX models described in the metadata's `models` mapping:
    every key that starts with "arimax" (contract v55 and v58) and has the
    contract's model-key form, with its regressors. Other keys (`arima`,
    `naive`, anything unknown) are ignored, and a key that starts with
    "arimax" but does not have that form is skipped with a console message.

    Parameters
    ----------
    models : dict
        The `models` mapping of the metadata (empty if absent).

    Returns
    -------
    dict[str, list[ExogenousVariable]]
        Model key -> regressors, "arimax" first, then file order. Empty for
        files before v55.
    """
    found = {}
    for key, block in models.items():
        key = str(key)
        if not key.startswith(ARIMAX_KEY):
            continue
        if not ARIMAX_MODEL_KEY_RE.match(key) or not isinstance(block, dict):
            print(f"Ignoring malformed ARIMAX model `models.{key}`.")
            continue
        found[key] = _parse_exogenous_variables(block, key)
    ordered = {ARIMAX_KEY: found.pop(ARIMAX_KEY)} if ARIMAX_KEY in found else {}
    ordered.update(found)
    return ordered


def load_forecasts_metadata(path: str) -> ForecastsMetadata:
    """
    Load and validate all_forecasts_metadata.yml (contract v21).

    The `units` block must declare the units the contract specifies for
    every metric, so values are never shown with the wrong units. Metric
    values may be null, and per-ticker keys are lowercase in the file.
    Unknown keys are ignored. The ARIMAX metrics and model descriptions
    (contract v55, one model per exogenous variable since v58) are
    optional and read only when present; the ARIMAX models are the keys of
    `models` that start with "arimax".

    Parameters
    ----------
    path : str
        Local path of the downloaded file.

    Returns
    -------
    ForecastsMetadata
        Validated metadata.
    """
    key = FORECASTS_METADATA_KEY
    document = _read_yaml_mapping(path, key)
    for metric, expected in EXPECTED_METRIC_UNITS.items():
        found = str(_get(document, f"units.{metric}", key))
        if found != expected:
            raise DataLoadError(
                f"`{key}` declares `{metric}` in `{found}`, expected `{expected}`."
            )
    ticker_nodes = _get(document, "ticker_metrics", key)
    if not isinstance(ticker_nodes, dict):
        raise DataLoadError(f"`{key}` key `ticker_metrics` is not a mapping.")
    models = document.get("models")
    models = models if isinstance(models, dict) else {}
    arimax_models = _parse_arimax_models(models)
    metrics = {}
    for ticker, node in ticker_nodes.items():
        prefix = f"ticker_metrics.{ticker}"
        if not isinstance(node, dict):
            raise DataLoadError(f"`{key}` key `{prefix}` is not a mapping.")
        ticker_models = {}
        # "arimax" is read even without `models.arimax`, as before v58.
        for model_key in dict.fromkeys([ARIMAX_KEY, *arimax_models]):
            parsed = _parse_arimax_metrics(
                node.get(model_key), f"{prefix}.{model_key}"
            )
            if parsed is not None:
                ticker_models[model_key] = parsed
        metrics[str(ticker).lower()] = TickerMetrics(
            n_evaluated=_optional_number(
                node, "n_evaluated", f"{prefix}.n_evaluated", integer=True
            ),
            evaluation_start_date=_optional_str(node, "evaluation_start_date"),
            evaluation_end_date=_optional_str(node, "evaluation_end_date"),
            arima=_model_metrics(node.get("arima"), f"{prefix}.arima"),
            naive=_model_metrics(node.get("naive"), f"{prefix}.naive"),
            relative_mae=_optional_number(
                node, "relative_mae", f"{prefix}.relative_mae"
            ),
            skill=_optional_number(node, "skill", f"{prefix}.skill"),
            arimax_models=ticker_models,
        )
    evaluation_window = document.get("evaluation_window")
    return ForecastsMetadata(
        training_window_start_date=str(
            _get(document, "forecast_window.training_window_start_date", key)
        ),
        training_window_end_date=str(
            _get(document, "forecast_window.training_window_end_date", key)
        ),
        forecast_date=str(_get(document, "forecast_window.forecast_date", key)),
        training_window_returns=int(
            _get_float(document, "forecast_window.training_window_returns", key)
        ),
        horizon_trading_days=int(
            _get_float(document, "forecast_window.horizon_trading_days", key)
        ),
        target_trading_days=int(
            _get_float(document, "evaluation_window.target_trading_days", key)
        ),
        evaluation_start_date=_optional_str(evaluation_window, "start_date"),
        evaluation_end_date=_optional_str(evaluation_window, "end_date"),
        arima_description=_optional_str(models.get("arima"), "description"),
        naive_description=_optional_str(models.get("naive"), "description"),
        arima_order_selection=_optional_str(models.get("arima"), "order_selection"),
        arima_order_selection_tie_break=_optional_str(
            models.get("arima"), "order_selection_tie_break"
        ),
        ticker_metrics=metrics,
        arimax_models=arimax_models,
    )


def load_forecast_skill(path: str) -> pd.DataFrame:
    """
    Load and validate forecast_skill.csv (contract v58): one row per
    ticker and model, comparing each model's MAE with the naive
    forecast's over the same days for all of a ticker's models.

    The file has no index column, and `n/a` (the ARIMA row's
    `exogenous_variable`) is a value, not a missing cell, so only empty
    cells are read as missing. Every column in FORECAST_SKILL_COLUMNS is
    required; unknown columns are dropped. Tickers are uppercased, as the
    contract writes them. `ar_p`, `ma_q`, and `n_evaluated` become
    nullable integers and `order_share` and `relative_mae` floats; only
    `ar_p`, `ma_q`, `order_share`, and `relative_mae` may be empty. Nothing
    is computed here: every value is shown as the backend published it.

    Parameters
    ----------
    path : str
        Local path of the downloaded file.

    Returns
    -------
    pd.DataFrame
        The FORECAST_SKILL_COLUMNS, in file order (ARIMA first, then each
        ARIMAX model, per ticker).
    """
    key = FORECAST_SKILL_KEY
    _require_file(path, key)
    try:
        df = pd.read_csv(
            path,
            encoding="utf-8",
            keep_default_na=False,
            na_values=[""],
            dtype={"ticker": str, "exogenous_variable": str},
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        raise DataLoadError(f"`{key}` is not a readable CSV file.")
    missing = [column for column in FORECAST_SKILL_COLUMNS if column not in df.columns]
    if missing:
        raise DataLoadError(f"`{key}` is missing column `{missing[0]}`.")
    df = df[list(FORECAST_SKILL_COLUMNS)].copy()
    if df.empty:
        raise DataLoadError(f"`{key}` has no rows.")
    for column in ("ticker", "exogenous_variable"):
        values = df[column].astype("string").str.strip()
        if values.isna().any() or (values == "").any():
            raise DataLoadError(f"`{key}` has empty `{column}` values.")
        df[column] = values.astype(str)
    df["ticker"] = df["ticker"].str.upper()
    for column, whole_numbers in (
        ("ar_p", True),
        ("ma_q", True),
        ("order_share", False),
        ("relative_mae", False),
        ("n_evaluated", True),
    ):
        original = df[column]
        converted = pd.to_numeric(original, errors="coerce")
        malformed = converted.isna() & original.notna()
        if whole_numbers:
            malformed |= converted.notna() & (converted % 1 != 0)
        if malformed.any():
            raise DataLoadError(f"`{key}` column `{column}` is not numeric.")
        df[column] = converted.astype("Int64") if whole_numbers else converted.astype(float)
    if df["n_evaluated"].isna().any():
        raise DataLoadError(f"`{key}` has empty `n_evaluated` values.")
    return df.reset_index(drop=True)


def forecast_skill_rows(forecast_skill: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Return one ticker's rows of forecast_skill.csv, in file order (ARIMA
    first, then each ARIMAX model), matching the ticker case-insensitively.

    Parameters
    ----------
    forecast_skill : pd.DataFrame
        Table from load_forecast_skill().

    ticker : str
        The ticker, in any case.

    Returns
    -------
    pd.DataFrame
        The ticker's rows (empty if it has none).
    """
    return forecast_skill[forecast_skill["ticker"] == ticker.upper()]


def load_backtest_daily(path: str) -> pd.DataFrame:
    """
    Load and validate portfolio_backtest_daily.csv (contract v36).

    The index is `date`, sorted ascending. Only the wealth columns, in US
    dollars, are kept; the daily returns and any unknown columns are
    ignored. The contract promises a value on every row, so an empty or
    non-numeric wealth cell rejects the file.

    Parameters
    ----------
    path : str
        Local path of the downloaded file.

    Returns
    -------
    pd.DataFrame
        Columns BACKTEST_MAX_SHARPE_WEALTH and BACKTEST_EQUAL_WEIGHT_WEALTH,
        indexed by date. The row count is read from the file.
    """
    key = BACKTEST_DAILY_KEY
    _require_file(path, key)
    try:
        df = pd.read_csv(path, index_col="date", encoding="utf-8")
        df.index = pd.to_datetime(df.index, format="%Y-%m-%d")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        raise DataLoadError(f"`{key}` is not a readable CSV file.")
    except ValueError:
        raise DataLoadError(f"`{key}` needs a `date` column of dates.")
    columns = [BACKTEST_MAX_SHARPE_WEALTH, BACKTEST_EQUAL_WEIGHT_WEALTH]
    for column in columns:
        if column not in df.columns:
            raise DataLoadError(f"`{key}` is missing column `{column}`.")
        try:
            df[column] = pd.to_numeric(df[column], errors="raise").astype(float)
        except (TypeError, ValueError):
            raise DataLoadError(f"`{key}` column `{column}` is not numeric.")
    df = df[columns]
    if df.empty:
        raise DataLoadError(f"`{key}` has no rows.")
    if df.isna().any(axis=None):
        raise DataLoadError(f"`{key}` has empty wealth values.")
    return df.sort_index()


def _parse_final_optimization(document: dict) -> FinalOptimization:
    """
    Parse the `final_optimization` section (contract v38). The training
    window, risk-free rate, and weights are not shown and are ignored.

    Parameters
    ----------
    document : dict
        Parsed portfolio_backtest_metadata.yml.

    Returns
    -------
    FinalOptimization
        The live optimization's date, return, volatility, and Sharpe ratio.
    """
    key = BACKTEST_METADATA_KEY
    return FinalOptimization(
        date=str(_get(document, "final_optimization.date", key)),
        point=PortfolioPoint(
            annualized_return=_get_float(
                document, "final_optimization.annualized_return", key
            ),
            risk=_get_float(document, "final_optimization.risk", key),
        ),
        sharpe_ratio=_get_float(document, "final_optimization.sharpe_ratio", key),
    )


def _parse_backtest_volatility(document: dict, portfolio: str) -> float | None:
    """
    Read one portfolio's optional realized volatility (contract v42) from
    portfolio_backtest_metadata.yml. It is None when absent (older files)
    and, if malformed or not declared in the expected units, ignored with a
    console message so the rest of the file can still be shown.

    Parameters
    ----------
    document : dict
        Parsed portfolio_backtest_metadata.yml, with its `units` mapping and
        the portfolio's `metrics` mapping already validated.

    portfolio : str
        `max_sharpe` or `equal_weight`.

    Returns
    -------
    float | None
        Annualized volatility in percent, or None.
    """
    key = BACKTEST_METADATA_KEY
    path = f"metrics.{portfolio}.annualized_volatility"
    if "annualized_volatility" not in document["metrics"][portfolio]:
        return None
    units = document["units"].get("annualized_volatility")
    if units != EXPECTED_BACKTEST_VOLATILITY_UNITS:
        print(f"Ignoring `{path}` in `{key}`: declared in `{units}`.")
        return None
    try:
        return _get_float(document, path, key)
    except DataLoadError as error:
        print(f"Ignoring optional key `{path}`: {error}")
        return None


def _parse_backtest_metrics(document: dict, portfolio: str) -> BacktestMetrics:
    """
    Read one portfolio's results from portfolio_backtest_metadata.yml.

    Parameters
    ----------
    document : dict
        Parsed portfolio_backtest_metadata.yml.

    portfolio : str
        `max_sharpe` or `equal_weight`.

    Returns
    -------
    BacktestMetrics
        The portfolio's results, in percent.
    """
    key = BACKTEST_METADATA_KEY
    return BacktestMetrics(
        cagr=_get_float(document, f"metrics.{portfolio}.cagr", key),
        cumulative_return=_get_float(
            document, f"metrics.{portfolio}.cumulative_return", key
        ),
        max_drawdown=_get_float(document, f"metrics.{portfolio}.max_drawdown", key),
        annualized_volatility=_parse_backtest_volatility(document, portfolio),
    )


def load_backtest_metadata(path: str) -> BacktestMetadata:
    """
    Load and validate portfolio_backtest_metadata.yml (contract v36).

    The file must declare compounded annualization and the units the
    contract specifies for what the app shows, so values are never shown
    with the wrong units. `final_optimization` (v38) is optional. Metrics
    are read as delivered, never computed here, and `rebalances` and other
    keys the app does not show are ignored.

    Parameters
    ----------
    path : str
        Local path of the downloaded file.

    Returns
    -------
    BacktestMetadata
        Validated metadata.
    """
    key = BACKTEST_METADATA_KEY
    document = _read_yaml_mapping(path, key)
    method = str(_get(document, "annualization.method", key))
    if method != SUPPORTED_BACKTEST_ANNUALIZATION:
        raise DataLoadError(f"`{key}` uses unsupported annualization method `{method}`.")
    for quantity, expected in EXPECTED_BACKTEST_UNITS.items():
        found = str(_get(document, f"units.{quantity}", key))
        if found != expected:
            raise DataLoadError(
                f"`{key}` declares `{quantity}` in `{found}`, expected `{expected}`."
            )
    return BacktestMetadata(
        initial_wealth_date=str(
            _get(document, "evaluation_window.initial_wealth_date", key)
        ),
        start_date=str(_get(document, "evaluation_window.start_date", key)),
        end_date=str(_get(document, "evaluation_window.end_date", key)),
        trading_days=int(_get_float(document, "evaluation_window.trading_days", key)),
        training_window_returns=int(
            _get_float(document, "schedule.training_window_returns", key)
        ),
        rebalance_interval_sessions=int(
            _get_float(document, "schedule.rebalance_interval_sessions", key)
        ),
        rebalance_count=int(_get_float(document, "schedule.rebalance_count", key)),
        fallback_count=int(_get_float(document, "schedule.fallback_count", key)),
        max_sharpe=_parse_backtest_metrics(document, "max_sharpe"),
        equal_weight=_parse_backtest_metrics(document, "equal_weight"),
        fallback_assumption=_optional_str(document.get("assumptions"), "fallback"),
        final_optimization=_optional_section(
            document, "final_optimization", _parse_final_optimization
        ),
    )


def load_ticker_names(path: str) -> dict[str, str]:
    """
    Load ticker_names.yml (contract v56): a flat map from each symbol (the
    uppercase tickers, plus the ARIMAX exogenous variables such as `I:SPX`)
    to its full name, a display string such as `NVIDIA Corp (Common
    Stock)`.

    Each value is kept as one display string, never parsed. An entry whose
    symbol or name is not a non-empty string is skipped with a console
    message, so the other names can still be shown. The file is not a
    source of the ticker list: look names up by symbol.

    Parameters
    ----------
    path : str
        Local path of the downloaded file.

    Returns
    -------
    dict[str, str]
        Symbol -> full name.
    """
    key = TICKER_NAMES_KEY
    names = {}
    for symbol, name in _read_yaml_mapping(path, key).items():
        if not isinstance(symbol, str) or not symbol.strip():
            print(f"Ignoring a non-text symbol in `{key}`: {symbol!r}")
            continue
        if not isinstance(name, str) or not name.strip():
            print(f"Ignoring `{symbol}` in `{key}`: its name is not non-empty text.")
            continue
        names[symbol] = name.strip()
    return names


def final_optimization_agrees(
    metadata: OptimizationMetadata,
    backtest_metadata: BacktestMetadata,
    rel_tol: float = 1e-6,
) -> bool:
    """
    Check that the back test's final optimization is the live optimization.

    Within one backend run they are identical (contract v38), but during a
    same-day re-run the files can briefly come from different runs.

    Parameters
    ----------
    metadata : OptimizationMetadata
        Loaded optimization_metadata.yml.

    backtest_metadata : BacktestMetadata
        Loaded portfolio_backtest_metadata.yml.

    rel_tol : float
        Relative tolerance for the comparison.

    Returns
    -------
    bool
        True if they match, or if the file has no final optimization
        (before v38).
    """
    final = backtest_metadata.final_optimization
    if final is None:
        return True
    return (
        final.date == metadata.date_to
        and math.isclose(
            final.point.annualized_return,
            metadata.optimum.annualized_return,
            rel_tol=rel_tol,
        )
        and math.isclose(final.point.risk, metadata.optimum.risk, rel_tol=rel_tol)
        and math.isclose(final.sharpe_ratio, metadata.sharpe_ratio, rel_tol=rel_tol)
    )


def last_actual_date(df: pd.DataFrame) -> pd.Timestamp | None:
    """
    Find the latest date with at least one actual price.

    Parameters
    ----------
    df : pd.DataFrame
        Forecasts from load_forecasts().

    Returns
    -------
    pd.Timestamp | None
        Latest date with actual data, or None if there is none.
    """
    actuals = df[forecast_tickers(df.columns)]
    dates = actuals.index[actuals.notna().any(axis=1)]
    return dates.max() if len(dates) else None


def live_forecast_date(df: pd.DataFrame) -> pd.Timestamp | None:
    """
    Find the date of the live (not yet happened) forecast.

    Per the contract, the final row is the first business day after the
    latest data and has no actual prices.

    Parameters
    ----------
    df : pd.DataFrame
        Forecasts from load_forecasts().

    Returns
    -------
    pd.Timestamp | None
        Date of the final row if it has no actual prices, else None.
    """
    if df.empty:
        return None
    final_actuals = df[forecast_tickers(df.columns)].iloc[-1]
    return df.index[-1] if final_actuals.isna().all() else None


def folder_date_warnings(
    date: str,
    metadata: OptimizationMetadata | None,
    forecasts: pd.DataFrame | None,
    forecasts_metadata: ForecastsMetadata | None = None,
    backtest_metadata: BacktestMetadata | None = None,
    backtest_daily: pd.DataFrame | None = None,
) -> list[str]:
    """
    Check that the files in a date folder describe that date.

    Per the contract, the folder date equals `date_updated.date_to` in the
    metadata, the last date with an actual price in the forecasts,
    `forecast_window.training_window_end_date` in the forecasts metadata,
    whose `forecast_window.forecast_date` equals the forecasts' live
    forecast date, `evaluation_window.end_date` in the back test metadata,
    and the last date in the back test's daily file. Files that are not
    available are skipped.

    Parameters
    ----------
    date : str
        The folder date (`YYYY-MM-DD`).

    metadata : OptimizationMetadata | None
        Loaded optimization_metadata.yml from that folder, if available.

    forecasts : pd.DataFrame | None
        Loaded all_forecasts.csv from that folder, if available.

    forecasts_metadata : ForecastsMetadata | None
        Loaded all_forecasts_metadata.yml from that folder, if available.

    backtest_metadata : BacktestMetadata | None
        Loaded portfolio_backtest_metadata.yml from that folder, if available.

    backtest_daily : pd.DataFrame | None
        Loaded portfolio_backtest_daily.csv from that folder, if available.

    Returns
    -------
    list[str]
        Human-readable warnings; empty if everything agrees.
    """
    warnings = []
    if metadata is not None and metadata.date_to != date:
        warnings.append(
            f"`{OPTIMIZATION_METADATA_KEY}` in folder {date} has data through "
            f"{metadata.date_to}."
        )
    if forecasts is not None:
        as_of = last_actual_date(forecasts)
        as_of_text = as_of.date().isoformat() if as_of is not None else None
        if as_of_text != date:
            warnings.append(
                f"`{FORECASTS_KEY}` in folder {date} has actual prices through "
                f"{as_of_text or 'no date'}."
            )
    if forecasts_metadata is not None:
        if forecasts_metadata.training_window_end_date != date:
            warnings.append(
                f"`{FORECASTS_METADATA_KEY}` in folder {date} has a training "
                f"window ending {forecasts_metadata.training_window_end_date}."
            )
        live_date = live_forecast_date(forecasts) if forecasts is not None else None
        if (
            live_date is not None
            and live_date.date().isoformat() != forecasts_metadata.forecast_date
        ):
            warnings.append(
                f"`{FORECASTS_METADATA_KEY}` in folder {date} describes a forecast "
                f"for {forecasts_metadata.forecast_date}, but `{FORECASTS_KEY}` "
                f"forecasts {live_date.date().isoformat()}."
            )
    if backtest_metadata is not None and backtest_metadata.end_date != date:
        warnings.append(
            f"`{BACKTEST_METADATA_KEY}` in folder {date} has a back test ending "
            f"{backtest_metadata.end_date}."
        )
    if backtest_daily is not None:
        last_date = backtest_daily.index[-1].date().isoformat()
        if last_date != date:
            warnings.append(
                f"`{BACKTEST_DAILY_KEY}` in folder {date} has values through "
                f"{last_date}."
            )
    return warnings
