import datetime
import html
import os
import threading
import urllib.parse
from collections import OrderedDict
from dataclasses import dataclass
import gradio as gr
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from botocore.exceptions import BotoCoreError
from matplotlib.figure import Figure
from s3_downloader import S3ConfigurationError, S3Downloader
from data_loading import (
    ARIMA_SUFFIX,
    ARIMAX_SUFFIX,
    BACKTEST_DAILY_KEY,
    BACKTEST_EQUAL_WEIGHT_WEALTH,
    BACKTEST_MAX_SHARPE_WEALTH,
    BACKTEST_METADATA_KEY,
    CONTRACT_VERSION,
    FORECASTS_KEY,
    FORECASTS_METADATA_KEY,
    NAIVE_SUFFIX,
    OPTIMIZATION_METADATA_KEY,
    ORDER_SUFFIXES,
    PLOT_DATA_KEY,
    TICKER_NAMES_KEY,
    UTC_TIMESTAMP_FORMAT,
    BacktestMetadata,
    DataLoadError,
    ForecastsMetadata,
    OptimizationMetadata,
    XYData,
    arima_orders,
    arimax_column,
    arimax_orders,
    available_dates,
    clean_weights,
    final_optimization_agrees,
    folder_date_warnings,
    forecast_tickers,
    load_backtest_daily,
    load_backtest_metadata,
    load_forecasts,
    load_forecasts_metadata,
    load_optimization_metadata,
    load_plot_data,
    load_ticker_names,
    naive_column,
    optimization_files_agree,
)

INPUT_FOLDER = "input"
# Most dates kept in the in-memory cache of loaded dates, shared by all
# visitors. Each date holds its random portfolios, forecasts, and back test,
# and backfilled history means visitors can open hundreds of dates, so the
# least recently used dates are dropped (and downloaded again if reopened)
# to keep memory use bounded on the small VPS.
MAX_CACHED_DATES = 24
# Static images shown on the page, in the repo (and copied into the Docker
# image) next to this file. An absolute path, so Gradio serves the folder
# whatever the working directory; it serves files there at
# /gradio_api/file=<absolute path to the file>.
STATIC_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
# One S3 bucket holds two top-level folders (see the contract).
# Named as in contract v45; the pre-v45 FSF_FRONT_END_* names are not read.
BUCKET_NAME_ENV = "S3_BUCKET_NAME"
PORTFOLIO_FOLDER_ENV = "S3_PORTFOLIO_OPTIMIZATION_FOLDER"
TIME_SERIES_FOLDER_ENV = "S3_TIME_SERIES_FOLDER"

# The dashboard's display name (see CLAUDE.md), used as the browser tab
# title and, as a "#" heading like the section headings, at the top of the
# page.
APP_TITLE = "AliciaData Finance"
APP_TITLE_MD = f"# {APP_TITLE}"
# Shown under the page title, in normal body text: where to read about
# using the dashboard and about the methods behind it.
DOCS_LINKS_MD = (
    "Documentation on [dashboard operation]"
    "(https://github.com/akey7/aliciadata-finance-frontend/blob/main/docs/DASHBOARD_GUIDE.md) "
    "and a [full explanation of methods and results]"
    "(https://akey7.github.io/posts/aliciadata-finance/) are available."
)

# The contract's disclaimer, verbatim. Shown exactly once, at the bottom of
# the page; do not repeat it in captions, tooltips, or metric descriptions.
DISCLAIMER_MD = (
    "**Not investment advice.** Every value shown is a backtest or model output "
    "computed from historical prices, and none of it predicts future results or "
    "recommends any investment."
)
FORECASTS_METADATA_UNPUBLISHED = (
    "Accuracy metrics are not available for this date. The backend publishes "
    "them from interface contract v21 on."
)
BACKTEST_UNPUBLISHED = (
    "Back test results are not available for this date. The backend publishes "
    "them from interface contract v36 on."
)
TICKER_NAMES_UNPUBLISHED = (
    "Ticker names are not available for this date. The backend publishes "
    "them from interface contract v56 on."
)

# Time series plot: one fixed color per series (Okabe-Ito, colorblind-safe).
ACTUAL_COLOR = "#0072B2"
ARIMA_COLOR = "#D55E00"
NAIVE_COLOR = "#999999"
# Okabe-Ito bluish green, distinct from the other three for color-blind
# viewers.
ARIMAX_COLOR = "#009E73"
# Height of the time series plot in pixels, chosen to roughly match the
# column beside it (ticker, accuracy table, and summary panel) at typical
# desktop widths. Gradio plots take a fixed height, so it cannot stretch to
# that column; the column grows taller when narrow windows wrap its text.
TIMESERIES_PLOT_HEIGHT = 660
ACTUAL_TOOLTIP = "Actual adjusted close"
NAIVE_TOOLTIP = "Naive: the most recent observed close"
# Relative MAE strictly inside this band is reported as "within 1%" of the
# naive forecast instead of smaller or larger. If you change it, also change
# "within 1%" in accuracy_verdict().
TIED_RELATIVE_MAE_LOW = 0.990
TIED_RELATIVE_MAE_HIGH = 1.010

# Portfolio optimization plot: the contract's suggested wording (v33), with
# the subtitle broken onto two lines at the semicolon. The contract calls the
# standard deviation of returns "volatility"; its `risk` keys hold it.
PORTFOLIO_PLOT_TITLE = "Mean–Variance Portfolio Optimization"
PORTFOLIO_PLOT_X_LABEL = "Annualized Volatility (σ, %)"
PORTFOLIO_PLOT_SUBTITLE_TEMPLATE = (
    "Expected returns and volatility estimated from daily simple returns;\n"
    "annualized using {periods_per_year} trading days."
)
# Subtitle used when annualization.periods_per_year is absent.
PORTFOLIO_PLOT_SUBTITLE = PORTFOLIO_PLOT_SUBTITLE_TEMPLATE.format(periods_per_year=252)
RANDOM_PORTFOLIOS_CAPTION = (
    "Random portfolios are sampled from the same constraints as the optimizer to "
    "illustrate the feasible region; they are not evidence that the frontier is "
    "correct."
)
# Width and height in inches: room for the square plot area, the titles
# above it, and the legend to its right. Gradio scales the image to the page
# width.
PORTFOLIO_PLOT_SIZE = (9.0, 6.0)
# Gap in points between the subtitle and the title above it.
PORTFOLIO_TITLE_GAP = 6
# Padding in inches that constrained layout keeps around the figure's edges
# (matplotlib's default is 3/72), so the legend never touches the edge.
PORTFOLIO_LAYOUT_PAD = 0.1
# Relative tolerance for treating a capital allocation line point as the max
# Sharpe ratio point when clipping the line (see capital_allocation_line).
CAL_TOLERANCE = 1e-9
# Margin around the plotted data, as a fraction of its range on each axis.
PORTFOLIO_PLOT_MARGIN = 0.05

# Back test plot: one fixed label and color per portfolio, with the baseline
# in the same gray as the naive forecast baseline.
BACKTEST_PLOT_HEIGHT = 420
BACKTEST_DATE_COLUMN = "Date"
BACKTEST_VALUE_COLUMN = "Value of $1 ($)"
BACKTEST_SERIES = {
    BACKTEST_MAX_SHARPE_WEALTH: "Max Sharpe portfolio",
    BACKTEST_EQUAL_WEIGHT_WEALTH: "Equal-weight baseline portfolio",
}
BACKTEST_COLORS = {
    BACKTEST_SERIES[BACKTEST_MAX_SHARPE_WEALTH]: ACTUAL_COLOR,
    BACKTEST_SERIES[BACKTEST_EQUAL_WEIGHT_WEALTH]: NAIVE_COLOR,
}
# The max Sharpe line's blue. White text has the better contrast on it:
# about 5.2:1.
BACKTEST_CARD_COLOR = "#0072B2"
# A lighter version of the baseline line's gray (NAIVE_COLOR), so its black
# text stands out: about 13:1 contrast.
BACKTEST_BASELINE_CARD_COLOR = "#CCCCCC"
# True of any equal-weight portfolio, so no value is read from the files.
BACKTEST_BASELINE_REBALANCING = (
    "**Rebalancing:** long-only (no short positions), fully invested (weights sum "
    "to 100%), weights split equally among tickers."
)
# Static diagrams, files in STATIC_FOLDER drawn by the human. Each fills the
# right half of a row: the back test's rolling optimization beside the back
# test cards, and the forecasts' rolling estimation beside the accuracy
# metrics.
BACKTEST_DIAGRAM_FILE = "rolling_optimization.png"
BACKTEST_DIAGRAM_ALT = (
    "Diagram of the rolling back test: each optimization is fit on a window of "
    "past trading days and then held out of sample for the following days, with "
    "the window moving forward at each rebalance."
)
FORECAST_DIAGRAM_FILE = "rolling_estimation.png"
FORECAST_DIAGRAM_ALT = (
    "Diagram of the rolling forecasts: each model is fit on a window of past "
    "trading days and scored out of sample on the days after it, with the window "
    "moving forward for each fit."
)
# 50% gray (128 of 255), for the border around the diagrams.
DIAGRAM_BORDER_COLOR = "#808080"
# Wide enough for the four back test cards to share one row in a half-width
# column on most screens; long labels wrap inside the card.
BACKTEST_CARD_MIN_WIDTH = 120
# Below this width, a half-width column moves under the other one (each
# diagram goes below its cards or metrics on phones).
HALF_COLUMN_MIN_WIDTH = 320


@dataclass(frozen=True)
class DateData:
    """
    The backend files from one date folder. Each file is either loaded or
    replaced by an error message. All files come from the same folder, so
    dates are never mixed.

    all_forecasts_metadata.yml is optional (contract v21+):
    forecasts_metadata_published says whether the folder listing showed it.
    The two back test files are optional (contract v36+) in the same way:
    backtest_published says whether the listing showed either of them.
    ticker_names.yml is optional (contract v56+) in the same way:
    ticker_names_published says whether the listing showed it.
    """

    date: str
    metadata: OptimizationMetadata | None
    metadata_error: str | None
    plot_data: dict[str, XYData] | None
    plot_data_error: str | None
    forecasts: pd.DataFrame | None
    forecasts_error: str | None
    forecasts_metadata: ForecastsMetadata | None
    forecasts_metadata_error: str | None
    forecasts_metadata_published: bool
    backtest_daily: pd.DataFrame | None
    backtest_daily_error: str | None
    backtest_metadata: BacktestMetadata | None
    backtest_metadata_error: str | None
    backtest_published: bool
    ticker_names: dict[str, str] | None = None
    ticker_names_error: str | None = None
    ticker_names_published: bool = False

    def complete(self):
        """
        Return True if every file the date folder has loaded without
        errors. A date without the optional forecasts metadata, back test,
        or ticker names files can still be complete.
        """
        return (
            self.metadata is not None
            and self.plot_data is not None
            and self.forecasts is not None
            and (self.forecasts_metadata is not None or not self.forecasts_metadata_published)
            and (
                not self.backtest_published
                or (self.backtest_daily is not None and self.backtest_metadata is not None)
            )
            and (self.ticker_names is not None or not self.ticker_names_published)
        )


def arima_model_label(p, d, q):
    """
    Describe the ARIMA model behind one forecast, for the plot tooltip.

    Uses the contract's suggested wording: orders on log prices, with the
    equivalent model on daily log returns.

    Parameters
    ----------
    p, d, q : int | pandas.NA
        The forecast's model orders; missing when not published.

    Returns
    -------
    str
        The model description.
    """
    if pd.isna(p) or pd.isna(q):
        return "ARIMA forecast (model orders not published for this date)"
    if pd.isna(d):
        return f"ARIMA({p}, 0, {q}) on daily log returns"
    return (
        f"ARIMA({p}, {d}, {q}) on log prices "
        f"(fit as ARIMA({p}, 0, {q}) on daily log returns)"
    )


def arimax_model_label(p, d, q):
    """
    Describe the ARIMAX model behind one forecast, for the plot tooltip, in
    the same form as arima_model_label: orders on log prices, then how
    the model is fit. Order (0, 0) is possible for ARIMAX (contract v54):
    a regression on the exogenous variables with no ARMA terms.

    Parameters
    ----------
    p, d, q : int | pandas.NA
        The forecast's model orders; missing when not published.

    Returns
    -------
    str
        The model description.
    """
    if pd.isna(p) or pd.isna(q):
        return "ARIMAX forecast (model orders not published for this date)"
    if p == 0 and q == 0:
        fit = "regression on daily log returns, no ARMA terms"
    else:
        fit = f"fit with ARMA({p}, {q}) errors on daily log returns"
    if pd.isna(d):
        return f"ARIMAX forecast ({fit})"
    return f"ARIMAX({p}, {d}, {q}) on log prices ({fit})"


def symbol_label(symbol, ticker_names=None):
    """
    Label a symbol with its full name from ticker_names.yml (contract v56),
    e.g. "I:SPX (Standard & Poor's 500 (indices))". The name is shown as
    the backend delivers it, never parsed or hard-coded.

    Parameters
    ----------
    symbol : str
        A ticker or exogenous variable symbol, exactly as published.

    ticker_names : dict[str, str] | None
        Symbol -> full name, or None if the date has no names.

    Returns
    -------
    str
        The symbol followed by its name in parentheses, or the symbol alone
        when the date has no name for it.
    """
    name = (ticker_names or {}).get(symbol)
    return f"{symbol} ({name})" if name else symbol


def regressors_text(exogenous_variables, ticker_names=None):
    """
    Describe the ARIMAX regressors in words, from
    `models.arimax.exogenous_variables`. Built from the fields the
    backend publishes (symbol, transform, lag), so nothing is assumed
    about which series they are: e.g. "the previous trading day's log
    return of I:SPX". Each symbol is followed by its full name when the
    date's ticker names (contract v56) have one (see symbol_label).

    Parameters
    ----------
    exogenous_variables : list[ExogenousVariable]
        The regressors, at least one.

    ticker_names : dict[str, str] | None
        Symbol -> full name, or None if the date has no names.

    Returns
    -------
    str
        The regressors joined with "and".
    """
    parts = []
    for variable in exogenous_variables:
        transform = (variable.transform or "value").replace("_", " ")
        lag = variable.lag_sessions
        label = symbol_label(variable.symbol, ticker_names)
        if lag == 1:
            parts.append(f"the previous trading day's {transform} of {label}")
        elif lag is None or lag == 0:
            parts.append(f"the {transform} of {label}")
        else:
            parts.append(f"the {transform} of {label} from {lag} trading days earlier")
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + f" and {parts[-1]}"


def arimax_reading_markdown(forecasts_metadata, ticker_names=None):
    """
    Generate the "Reading the ARIMAX comparisons" part of the methods
    accordion: the contract's suggested wording near the ARIMAX metrics
    (v55), with the number of scored days and the regressors filled in from
    the metadata, then its note on reading the comparisons: values near 1
    are expected, and differences of a few percent over one window are
    noise, so neither model is presented as better. The investment-advice
    disclaimer is not repeated here.

    Parameters
    ----------
    forecasts_metadata : ForecastsMetadata | None
        Loaded forecasts metadata, if available.

    ticker_names : dict[str, str] | None
        Symbol -> full name (contract v56), used to name the regressors;
        None if the date has no names.

    Returns
    -------
    str
        A `###` heading and its text, or an empty string when the date has
        no ARIMAX model description (before contract v55).
    """
    if forecasts_metadata is None or not forecasts_metadata.arimax_exogenous_variables:
        return ""
    variables = forecasts_metadata.arimax_exogenous_variables
    noun = "a regressor" if len(variables) == 1 else "regressors"
    n = forecasts_metadata.target_trading_days
    return os.linesep.join(
        [
            "### Reading the ARIMAX comparisons",
            f"ARIMAX adds {regressors_text(variables, ticker_names)} as {noun}. "
            "Relative MAE "
            "against ARIMA below 1 means the regressors helped over ARIMA alone "
            f"during these {n} trading days; values close to 1 mean they made "
            "little difference. Values near 1 are expected, because past values of "
            "the regressors usually say little about the next day's return. A "
            "difference of "
            "a few percent from 1 over this one window is within the noise of the "
            "sample, so it does not show that either model is better. All three "
            "models are compared on the days ARIMAX was scored, which can be "
            "fewer than ARIMA's if a regressor value was missing.",
        ]
    )


def arimax_summary_markdown(ticker_metrics):
    """
    Generate the gray "ARIMAX vs. naive and ARIMA" panel: ARIMAX's relative
    MAE and skill against the naive forecast and against ARIMA, read from
    the backend's `vs_naive` and `vs_arima` (contract v55) and never
    computed here (in particular not as arimax.mae / arima.mae, which can
    cover different days). It states how many days ARIMAX was scored on,
    and gives no verdict, because differences near 1 over one window are
    noise.

    Parameters
    ----------
    ticker_metrics : TickerMetrics | None
        The ticker's metrics, if any.

    Returns
    -------
    str
        Markdown, or an empty string when there are no ARIMAX metrics (no
        metadata, no metrics for the ticker, or a date before v55), so the
        panel is hidden.
    """
    if ticker_metrics is None or ticker_metrics.arimax is None:
        return ""
    a = ticker_metrics.arimax
    return os.linesep.join(
        [
            "### ARIMAX vs. naive and ARIMA",
            f"**Relative MAE (ARIMAX ÷ naive):** "
            f"{format_value(a.vs_naive.relative_mae, '.3f')}  ",
            f"**Skill vs. naive:** {format_value(a.vs_naive.skill, '.3f')}",
            "",
            f"**Relative MAE (ARIMAX ÷ ARIMA):** "
            f"{format_value(a.vs_arima.relative_mae, '.3f')}  ",
            f"**Skill vs. ARIMA:** {format_value(a.vs_arima.skill, '.3f')}",
            "",
            f"Scored on {format_value(a.n_evaluated, 'd')} trading days. Values "
            "near 1 (skill near 0) are expected; see below for how to read them.",
        ]
    )


def training_window_text(training_window_returns):
    """
    Describe the ARIMA training window for the text near the forecast plot,
    in the contract's suggested wording.

    The window length is a backend setting that can change between runs,
    so it is never assumed: it comes from the date's forecasts metadata as
    closes (training_window_returns + 1), and is left out when the date has
    no metadata.

    Parameters
    ----------
    training_window_returns : int | None
        Daily log returns in each training window, or None if the date has
        no forecasts metadata (before contract v21).

    Returns
    -------
    str
        E.g. "a window of the most recent closes before that day (252
        trading days)", or the same without the parenthesis.
    """
    text = "a window of the most recent closes before that day"
    if training_window_returns is None:
        return text
    return f"{text} ({training_window_returns + 1} trading days)"


def metrics_windows_text(training_window_returns, target_trading_days):
    """
    Name the training window next to the contract's sample-size caveat on
    the scored days (its v52 wording: one period, so indicative, and an
    effective sample smaller than the number of days), so the caveat is not
    read as describing the training data. Both lengths are backend settings
    read from the metadata, so the text holds for any length.

    Parameters
    ----------
    training_window_returns : int
        Daily log returns in each ARIMA training window (one fewer than
        its closes, which are the trading days shown).

    target_trading_days : int
        Most recent days with an actual close that the metrics score.

    Returns
    -------
    str
        E.g. "ARIMA training windows are 252 trading days in length. These
        metrics come from one period of 250 trading days, so treat them as
        indicative. Consecutive forecasts are not independent, so the
        effective sample is smaller than the number of days."
    """
    return (
        f"ARIMA training windows are {training_window_returns + 1} trading days "
        f"in length. These metrics come from one period of {target_trading_days} "
        "trading days, so treat them as indicative. Consecutive forecasts are not "
        "independent, so the effective sample is smaller than the number of days."
    )


def accuracy_verdict(relative_mae):
    """
    Summarize in words how ARIMA's average error compared with the naive
    forecast's, from the backend's relative MAE (ARIMA MAE ÷ naive MAE).

    Values strictly between TIED_RELATIVE_MAE_LOW and TIED_RELATIVE_MAE_HIGH
    (including exactly 1) are reported as ARIMA's average error being
    within 1% of the naive forecast's, so a tiny difference is not reported
    as ARIMA winning or losing.

    Parameters
    ----------
    relative_mae : float | None
        The ticker's relative MAE, or None if nothing could be compared.

    Returns
    -------
    str
        One sentence of markdown.
    """
    if relative_mae is None:
        return "Not enough scored days to compare ARIMA with the naive forecast."
    if TIED_RELATIVE_MAE_LOW < relative_mae < TIED_RELATIVE_MAE_HIGH:
        return "ARIMA's average error was **within 1%** of the naive forecast's."
    if relative_mae < 1:
        return "ARIMA's average error was **smaller** than the naive forecast's."
    return "ARIMA's average error was **larger** than the naive forecast's."


def order_selection_text(forecasts_metadata):
    """
    Describe how ARIMA orders are chosen, using the backend's own wording
    from the forecasts metadata rather than a hard-coded rule.

    Parameters
    ----------
    forecasts_metadata : ForecastsMetadata | None
        Loaded forecasts metadata, if available.

    Returns
    -------
    str
        E.g. "Orders are chosen by lowest BIC, .... Ties go to fewer
        parameters (p + q), then lower p.", or an empty string if the
        metadata does not describe the rule.
    """
    if forecasts_metadata is None or forecasts_metadata.arima_order_selection is None:
        return ""
    text = f"Orders are chosen by {forecasts_metadata.arima_order_selection}."
    if forecasts_metadata.arima_order_selection_tie_break is not None:
        text += f" Ties go to {forecasts_metadata.arima_order_selection_tie_break}."
    return text


def format_value(value, spec, suffix=""):
    """
    Format a metric for display, showing "n/a" for missing values.

    Parameters
    ----------
    value : float | int | None
        The value.

    spec : str
        Format specification, e.g. ".2f".

    suffix : str
        Text appended after the number, e.g. "%".

    Returns
    -------
    str
        The formatted value.
    """
    return "n/a" if value is None else f"{value:{spec}}{suffix}"


def folder_name(env_var):
    """
    Read a top-level folder name from an environment variable.

    Parameters
    ----------
    env_var : str
        Name of the environment variable.

    Returns
    -------
    str | None
        The folder name without leading or trailing slashes, or None if
        the variable is not set or empty.
    """
    return os.getenv(env_var, "").strip("/") or None


def date_label(date):
    """
    Format a date for the date dropdown, e.g. "2026-10-09 (Fri)".

    Parameters
    ----------
    date : str
        Date in `YYYY-MM-DD` format.

    Returns
    -------
    str
        The date followed by its abbreviated weekday.
    """
    weekday = datetime.date.fromisoformat(date).strftime("%a")
    return f"{date} ({weekday})"


def portfolio_weights_df(metadata):
    """
    Create a table of each ticker's weight in the maximum Sharpe ratio,
    minimum variance, and maximum return portfolios. Floating-point noise
    is cleaned (see data_loading.clean_weights) and weights are shown in
    percent with two decimals. Rows are sorted by max Sharpe weight, then
    minimum variance weight, then maximum return weight (all descending),
    then ticker.

    A column is shown only when the date has that portfolio's weights:
    dates before contract v28 have no minimum variance weights, and dates
    before v32 no maximum return weights. A ticker missing from one
    portfolio's weights shows "n/a" there.

    Parameters
    ----------
    metadata : OptimizationMetadata
        Loaded optimization metadata.

    Returns
    -------
    pd.DataFrame
        Columns "Ticker", "Max Sharpe (NLP) Weight", and, when available,
        "Min Variance (QP) Weight" and "Max Return (LP) Weight", with
        weights as text such as "22.40%". The abbreviation in each name is
        the class of optimization problem the portfolio solves under the
        linear constraints (long-only, fully invested, capped weights):
        maximizing the Sharpe ratio is a nonlinear program, minimizing
        variance a quadratic program, and maximizing expected return a
        linear program.
    """
    max_return = metadata.max_return
    candidates = [
        ("Max Sharpe (NLP) Weight", metadata.weights),
        ("Min Variance (QP) Weight", metadata.min_var_weights),
        (
            "Max Return (LP) Weight",
            max_return.weights if max_return is not None else None,
        ),
    ]
    columns = [
        (name, clean_weights(weights))
        for name, weights in candidates
        if weights is not None
    ]
    tickers = []
    for _, weights in columns:
        tickers += [ticker for ticker in weights if ticker not in tickers]
    df = pd.DataFrame(
        {name: [weights.get(ticker) for ticker in tickers] for name, weights in columns}
    )
    df.insert(0, "Ticker", tickers)
    names = [name for name, _ in columns]
    df = df.sort_values(
        by=names + ["Ticker"],
        ascending=[False] * len(names) + [True],
        na_position="last",
    ).reset_index(drop=True)

    # Missing weights are NaN in the column (not None), so check with isna.
    def as_percent(weight):
        return "n/a" if pd.isna(weight) else f"{weight:.2f}%"

    for name in names:
        df[name] = df[name].map(as_percent)
    return df


def risk_free_rate_markdown(metadata):
    """
    Generate the "Risk-free rate" bullet of the optimization assumptions:
    the rate, the series it comes from, and its observation date, plus a
    note that the series changed in contract v57, so Sharpe ratios and
    capital allocation lines differ slightly across that change.

    The series is read from `risk_free_rate.source` and `.series` (contract
    v57). Files without both keys use FRED's DTB3, per the contract. A
    source or series the frontend does not describe is named as given.

    Parameters
    ----------
    metadata : OptimizationMetadata
        Loaded optimization metadata.

    Returns
    -------
    str
        One markdown bullet.
    """
    m = metadata
    source, series = m.risk_free_rate_source, m.risk_free_rate_series
    rate = f"{m.risk_free_rate:.2f}% per year"
    observed = f"observed {m.risk_free_rate_date}"
    if source is None and series is None:
        return (
            f"- **Risk-free rate:** {rate}, the 3-month U.S. Treasury bill rate "
            f"(FRED series DTB3) {observed}. Dates computed under interface contract "
            "v57 or later use the 3-month constant-maturity Treasury yield instead, "
            "usually a few basis points higher, so their Sharpe ratios and capital "
            "allocation lines differ slightly for that reason alone."
        )
    if source == "massive" and series == "yield_3_month":
        description = (
            "the 3-month U.S. Treasury yield (constant maturity, bond-equivalent "
            "basis; Massive.com series yield_3_month)"
        )
    else:
        description = (
            f"a 3-month U.S. Treasury rate (source {source or 'not given'}, "
            f"series {series or 'not given'})"
        )
    return (
        f"- **Risk-free rate:** {rate}, {description} {observed}. Dates computed "
        "before interface contract v57 used the 3-month Treasury bill rate (FRED "
        "series DTB3), usually a few basis points lower, so their Sharpe ratios and "
        "capital allocation lines differ slightly for that reason alone."
    )


def problem_types_markdown(metadata):
    """
    Generate one bullet explaining the abbreviations in the weights table's
    column names (see portfolio_weights_df): NLP, QP, and LP. Only the
    abbreviations of the columns shown for this date are explained.

    Parameters
    ----------
    metadata : OptimizationMetadata
        Loaded optimization metadata.

    Returns
    -------
    str
        A markdown bullet, starting with "- ".
    """
    parts = [
        "NLP is a nonlinear program (the max Sharpe portfolio maximizes a ratio "
        "of excess return to volatility)"
    ]
    if metadata.min_var_weights is not None:
        parts.append("QP a quadratic program (minimizing variance)")
    if metadata.max_return is not None:
        parts.append("LP a linear program (maximizing expected return)")
    return (
        "- **Problem types in the weights table:** "
        + ", ".join(parts)
        + ", each solved under the same linear constraints."
    )


def assets_df(metadata, ticker_names=None):
    """
    Create a table of each ticker held on its own (contract v32 `assets`):
    annualized (arithmetic) return and volatility, in percent, rounded to
    two decimals. Values stay numbers so the table sorts numerically when
    a column header is clicked. Rows are sorted by return, highest first.

    When the date has ticker names (contract v56 ticker_names.yml), a
    "Name" column follows "Ticker", looked up by the uppercase symbol; a
    ticker the file does not name gets an empty cell. Without names (older
    dates, or a file that failed to load), the column is left out.

    Parameters
    ----------
    metadata : OptimizationMetadata
        Loaded optimization metadata.

    ticker_names : dict[str, str] | None
        Symbol -> full name from load_ticker_names(), or None if the date
        has none.

    Returns
    -------
    pd.DataFrame | None
        Columns "Ticker", "Name" (only with ticker names), "Annualized
        return (%)", and "Annualized volatility (σ, %)", or None if the
        date has no `assets` section.
    """
    if metadata.assets is None:
        return None
    columns = {"Ticker": list(metadata.assets)}
    if ticker_names:
        columns["Name"] = [ticker_names.get(ticker, "") for ticker in metadata.assets]
    df = pd.DataFrame(
        {
            **columns,
            "Annualized return (%)": [
                round(point.annualized_return, 2) for point in metadata.assets.values()
            ],
            "Annualized volatility (σ, %)": [
                round(point.risk, 2) for point in metadata.assets.values()
            ],
        }
    )
    return df.sort_values(
        by=["Annualized return (%)", "Ticker"], ascending=[False, True]
    ).reset_index(drop=True)


def assets_column_widths(columns):
    """
    Widths of the individual assets table's columns, as percentages of the
    table's width. With ticker names (contract v56), the "Name" column gets
    half the table so full names fit on wide screens; the two numeric
    columns get room for their titles on up to two lines. Without names,
    Gradio sizes the columns to their contents.

    Parameters
    ----------
    columns : Iterable[str]
        Column names of the table from assets_df().

    Returns
    -------
    list[str] | None
        One width per column, or None to let Gradio size them.
    """
    if "Name" not in columns:
        return None
    widths = {"Ticker": "10%", "Name": "50%"}
    return [widths.get(column, "20%") for column in columns]


def weight_cap_binds(constraints):
    """
    Return True if the per-ticker weight cap rules out holding any single
    ticker on its own (a cap below 100%).

    Parameters
    ----------
    constraints : PortfolioConstraints | None
        The date's constraints, if available (contract v32).

    Returns
    -------
    bool
        False when the cap is 100% or more, or unknown.
    """
    return constraints is not None and constraints.weight_cap < 100


def constraints_markdown(constraints, label="Constraints"):
    """
    Describe the optimizer's constraints in one line, from the contract
    v32 `constraints` section. No constraint value is assumed.

    Parameters
    ----------
    constraints : PortfolioConstraints | None
        The date's constraints, if available.

    label : str
        Bold label that starts the line.

    Returns
    -------
    str
        E.g. "**Constraints:** long-only (no short positions), fully
        invested (weights sum to 100%), at most 40.0% in any one ticker.",
        or an empty string if the date has no constraints section.
    """
    if constraints is None:
        return ""
    parts = []
    if constraints.long_only:
        parts.append("long-only (no short positions)")
    if constraints.fully_invested:
        parts.append("fully invested (weights sum to 100%)")
    if weight_cap_binds(constraints):
        parts.append(f"at most {constraints.weight_cap:.1f}% in any one ticker")
    else:
        parts.append("no binding per-ticker weight cap")
    return f"**{label}:** {', '.join(parts)}."


def assets_caption_markdown(constraints):
    """
    Explain the individual assets table: why single tickers are listed
    rather than plotted as candidate portfolios.

    Parameters
    ----------
    constraints : PortfolioConstraints | None
        The date's constraints, if available.

    Returns
    -------
    str
        Caption markdown.
    """
    text = (
        "Each ticker held on its own, estimated from the same daily data as the "
        "optimization (annualized, arithmetic, in percent). "
    )
    if weight_cap_binds(constraints):
        text += (
            f"With at most {constraints.weight_cap:.1f}% allowed in any one ticker, "
            "a single ticker is not a feasible portfolio, so the tickers are listed "
            "here rather than plotted as candidate portfolios."
        )
    else:
        text += "They are listed for reference rather than plotted as candidate portfolios."
    return text + (
        " They show which tickers pull the random portfolios and the frontier "
        "toward higher or lower return and volatility."
    )


def near_frontier_sentence(stats):
    """
    Fill in the contract's suggested sentence on how many random portfolios
    lie near the efficient frontier (contract v32). A share above zero that
    would round to 0.0% is written as "less than 0.1%".

    Parameters
    ----------
    stats : RandomPortfolioStats | None
        The date's random portfolio statistics, if available.

    Returns
    -------
    str
        The sentence, or an empty string for dates before v32.
    """
    if stats is None:
        return ""
    share = stats.near_frontier_share * 100
    count = f"{stats.count:,}"
    tolerance = stats.near_frontier_tolerance
    unit = "percentage point" if tolerance == 1 else "percentage points"
    near = f"within {tolerance:g} {unit} of the efficient frontier"
    if share == 0:
        lead = f"None of the {count} random portfolios lie {near}."
    elif share < 0.05:
        lead = f"Less than 0.1% of the {count} random portfolios lie {near}."
    else:
        lead = f"Only {share:.1f}% of the {count} random portfolios lie {near}."
    return (
        f"{lead} Uniform draws cluster around the equal-weight portfolio and rarely "
        "reach the corners of the constraint set, where the frontier's high-return "
        "portfolios are."
    )


def random_sampling_markdown(metadata):
    """
    Generate the "Random portfolio sampling" part of the assumptions
    accordion: the contract's caption on the random portfolios being
    illustrative, then, for
    contract v32+ dates, how many of them lie near the frontier and their
    details (random_portfolios_details_markdown).

    Parameters
    ----------
    metadata : OptimizationMetadata | None
        Loaded optimization metadata, if available.

    Returns
    -------
    str
        A `###` heading, one paragraph, and (v32+) the details.
    """
    stats = metadata.random_portfolios if metadata is not None else None
    sentences = [RANDOM_PORTFOLIOS_CAPTION, near_frontier_sentence(stats)]
    lines = [
        "### Random portfolio sampling",
        " ".join(sentence for sentence in sentences if sentence),
    ]
    details = ""
    if metadata is not None:
        details = random_portfolios_details_markdown(metadata)
    if details:
        # A blank line ends the paragraph before the details.
        lines += ["", details]
    return os.linesep.join(lines)


def standalone_random_sampling_markdown(plot_shown, metadata):
    """
    Return the random portfolio caption to show directly under the plot
    when the assumptions accordion, which normally holds it, is absent.

    The contract (v34) requires the caption whenever the plot is shown,
    either near it or in a collapsible section attached to it. The
    accordion's optimization part is built only when
    optimization_metadata.yml loads, so if the plot loads without it, the
    caption goes under the plot instead (random_sampling_markdown without
    metadata gives just the caption).

    Parameters
    ----------
    plot_shown : bool
        True if the portfolio plot (and so its random portfolios) is shown.

    metadata : OptimizationMetadata | None
        Loaded optimization metadata, if available.

    Returns
    -------
    str
        The "Random portfolio sampling" markdown, or an empty string when
        the plot is not shown or the accordion will hold the caption.
    """
    if not plot_shown or metadata is not None:
        return ""
    return random_sampling_markdown(None)


def random_portfolios_details_markdown(metadata):
    """
    Generate the random portfolio details shown at the end of the
    "Random portfolio sampling" part of the assumptions accordion (contract
    v32; see random_sampling_markdown): their count, highest and mean
    return, and the spread
    of their returns, each compared with its reference value and explained
    in one sentence based on the contract's field descriptions.

    Parameters
    ----------
    metadata : OptimizationMetadata
        Loaded optimization metadata.

    Returns
    -------
    str
        Markdown, or an empty string if the date has no random portfolio
        statistics.
    """
    stats = metadata.random_portfolios
    if stats is None:
        return ""
    highest = (
        f"- **Highest return:** {stats.max_annualized_return:.2f}% among the random "
        "portfolios"
    )
    if metadata.max_return is not None:
        highest += (
            f", vs. {metadata.max_return.point.annualized_return:.2f}% for the maximum "
            "return portfolio (the top of the efficient frontier)"
        )
    highest += (
        ". Uniform draws rarely reach the corners of the constraint set, where the "
        "highest-return portfolios are."
    )
    lines = [
        "Returns are annualized (arithmetic), in percent; spreads are in percentage "
        "points.",
        f"- **Count:** {stats.count:,} random portfolios, drawn uniformly from the "
        "optimizer's constraint set.",
        highest,
        f"- **Mean return:** {stats.mean_annualized_return:.2f}% for the random "
        f"portfolios, vs. {stats.equal_weight_annualized_return:.2f}% for the "
        "equal-weight portfolio. Uniform draws average to equal weights, so the "
        "cloud is centered on the equal-weight portfolio; the two agree up to "
        "sampling error.",
        f"- **Return spread:** the random portfolios' returns have a standard "
        f"deviation of {stats.return_std:.2f} percentage points, vs. "
        f"{stats.return_std_uniform_without_cap:.2f} expected for uniform draws "
        "without a weight cap. That spread is roughly the tickers' own spread "
        "divided by √(n + 1) for n tickers, and a binding cap narrows it further, "
        "so the measured value is normally smaller.",
    ]
    return os.linesep.join(lines)


def noon_timestamps(dates):
    """
    Place each date at noon, for the time series plot's date axis.

    Every price is a market close, so the time of day has no meaning. Noon
    keeps the calendar date the same in any viewer's time zone from UTC-11
    to UTC+11, whether the browser reads the timestamp as UTC or as local
    time, so no close moves to the neighboring day. The timestamps are
    built from the date text rather than by adding a timedelta, which with
    some pandas and NumPy versions raises a deprecation warning.

    Parameters
    ----------
    dates : pd.Series
        Dates (datetime64), with or without a time of day.

    Returns
    -------
    pd.Series
        The same calendar dates at 12:00, indexed like `dates`.
    """
    return pd.to_datetime(
        dates.dt.strftime("%Y-%m-%d") + " 12:00", format="%Y-%m-%d %H:%M"
    )


def signed_percent(value):
    """
    Format a percentage with an explicit sign, for the back test cards.

    Parameters
    ----------
    value : float
        Percentage, e.g. 10.84 or -19.6.

    Returns
    -------
    str
        One decimal with a plus or minus sign (a true minus sign, not a
        hyphen), e.g. "+10.8%" or "−19.6%". A value that rounds to zero has
        no sign.
    """
    rounded = round(value, 1)
    sign = "+" if rounded > 0 else "−" if rounded < 0 else ""
    return f"{sign}{abs(rounded):.1f}%"


def backtest_heading_markdown(metadata):
    """
    Generate the heading of the back test, with the period it covers when
    the metadata is available. The period starts at the close where wealth
    is $1.00, the left edge of the plot, rather than at the first scored
    day after it.

    Parameters
    ----------
    metadata : BacktestMetadata | None
        Loaded back test metadata, if available.

    Returns
    -------
    str
        A `##` heading such as "## Historical Performance Back Test:
        2026-07-31 to 2026-10-30".
    """
    heading = "## Historical Performance Back Test"
    if metadata is None:
        return heading
    return f"{heading}: {metadata.initial_wealth_date} to {metadata.end_date}"


def backtest_cards(metrics):
    """
    Return the label and value of each back test metric card. The metrics
    come from the backend; nothing is computed here. Cumulative return is
    first, as the headline comparison the contract recommends; CAGR follows
    it. The realized volatility card is last, on the right of the row, and
    only for contract v42+ dates.

    Parameters
    ----------
    metrics : BacktestMetrics
        Results of one back test portfolio.

    Returns
    -------
    list[tuple[str, str]]
        (label, percentage), in display order. Returns and drawdowns are
        signed; volatility has no direction, so it is not.
    """
    cards = [
        ("Cumulative Return", signed_percent(metrics.cumulative_return)),
        ("CAGR", signed_percent(metrics.cagr)),
        ("Max Drawdown", signed_percent(metrics.max_drawdown)),
    ]
    if metrics.annualized_volatility is not None:
        cards.append(
            (
                "Annualized Volatility (realized)",
                f"{metrics.annualized_volatility:.1f}%",
            )
        )
    return cards


def backtest_metrics_note_markdown(metadata):
    """
    Generate the note below the back test cards on how to read them. The
    number of returns is read from the file, and volatility is mentioned
    only when a card shows it (contract v42+).

    Parameters
    ----------
    metadata : BacktestMetadata
        Loaded back test metadata.

    Returns
    -------
    str
        One line of bold italic and italic markdown.
    """
    directions = (
        "cumulative return and CAGR: higher is better; maximum drawdown: closer to "
        "0% is better"
    )
    if (
        metadata.max_sharpe.annualized_volatility is not None
        or metadata.equal_weight.annualized_volatility is not None
    ):
        directions += "; annualized volatility (realized): lower is better"
    return (
        f"***Calculated from {metadata.trading_days} out-of-sample daily portfolio "
        f"returns.*** *{directions}.*"
    )


def backtest_card_rows(metadata, constraints_md=""):
    """
    Return what each row of back test metric cards shows, in display order.

    Parameters
    ----------
    metadata : BacktestMetadata
        Loaded back test metadata.

    constraints_md : str
        The constraints line (constraints_markdown), shown directly below
        the Max Sharpe Portfolio heading. They do not apply to the baseline,
        whose own rebalancing line is always shown.

    Returns
    -------
    list[tuple[str, BacktestMetrics, str]]
        For each portfolio: the markdown above its cards (a `###` heading
        and how it is rebalanced), its metrics, and the CSS class that sets
        its cards' colors.
    """
    max_sharpe_heading = "### Max Sharpe Portfolio"
    if constraints_md:
        max_sharpe_heading += os.linesep + constraints_md
    baseline_heading = os.linesep.join(
        ["### Equal-Weight Baseline Portfolio", BACKTEST_BASELINE_REBALANCING]
    )
    return [
        (max_sharpe_heading, metadata.max_sharpe, "max-sharpe-card"),
        (baseline_heading, metadata.equal_weight, "baseline-card"),
    ]


def static_file_url(filename):
    """
    Return the URL at which Gradio serves a file in STATIC_FOLDER, which
    run() registers with gr.set_static_paths().

    Parameters
    ----------
    filename : str
        Name of a file directly in STATIC_FOLDER.

    Returns
    -------
    str
        A root-relative URL, `/gradio_api/file=<absolute path>`, with the
        path percent-encoded.
    """
    path = os.path.join(STATIC_FOLDER, filename)
    return f"/gradio_api/file={urllib.parse.quote(path)}"


def diagram_html(filename, alt):
    """
    Generate the HTML of a static diagram: the image from STATIC_FOLDER,
    scaled to its column's width, with alt text and a 50% gray border (the
    static-diagram CSS class).

    Parameters
    ----------
    filename : str
        Name of the image file in STATIC_FOLDER.

    alt : str
        Text describing the image for screen readers.

    Returns
    -------
    str
        One `<img>` element.
    """
    return (
        f'<img class="static-diagram" src="{static_file_url(filename)}" '
        f'alt="{html.escape(alt)}">'
    )


def computed_at_label(computed_at):
    """
    Format a contract v48 `computed_at` timestamp for display.

    Parameters
    ----------
    computed_at : str
        UTC timestamp as `YYYY-MM-DDTHH:MM:SSZ`.

    Returns
    -------
    str
        Such as "2026-11-14 12:00 UTC", or the value unchanged if it is not
        in the contract's format.
    """
    try:
        parsed = datetime.datetime.strptime(computed_at, UTC_TIMESTAMP_FORMAT)
    except ValueError:
        return computed_at
    return parsed.strftime("%Y-%m-%d %H:%M UTC")


def date_computed_markdown(metadata):
    """
    Generate the text of the "About this date's data" accordion under the
    date selector: when the backend computed the selected date, the
    contract version its files were written under, and how a date computed
    after it (such as a backfilled date, contract v47) relates to the data
    available on the date itself. Both values come from
    optimization_metadata.yml; the three metadata files of one run share
    them. The investment-advice disclaimer is not repeated here.

    Parameters
    ----------
    metadata : OptimizationMetadata | None
        Loaded optimization metadata of the selected date.

    Returns
    -------
    str
        Markdown, or an empty string when the date's files record neither
        value (files written before contract v48), so no accordion is shown.
    """
    if metadata is None or (
        metadata.computed_at is None and metadata.contract_version is None
    ):
        return ""
    facts = []
    if metadata.computed_at is not None:
        facts.append(f"**Computed:** {computed_at_label(metadata.computed_at)}")
    if metadata.contract_version is not None:
        facts.append(f"**Data format:** interface contract v{metadata.contract_version}")
    return (os.linesep * 2).join(
        [
            "  ".join(fact + "." for fact in facts),
            f"Every result for {metadata.date_to} uses only prices up to that trading "
            "day, as if the data ended then. A date can be computed after it, for "
            "example when past dates are filled in all at once. Its results then use "
            "the methods and settings current when it was computed, and prices as "
            "adjusted at that time (for example, for a later stock split), which can "
            "differ slightly from the prices available on the date itself.",
        ]
    )


def backtest_growth_df(daily):
    """
    Pivot the back test's wealth columns into a long format suitable for
    visualization with gr.LinePlot().

    Like the time series plot, the date is a real timestamp at noon so the
    date axis can thin its labels (see noon_timestamps), and "Trading day"
    is the same date as text with its weekday, for the tooltip.

    Parameters
    ----------
    daily : pd.DataFrame
        Wealth from data_loading.load_backtest_daily().

    Returns
    -------
    pd.DataFrame
        DataFrame with columns "Date", "Series", "Value of $1 ($)", and
        "Trading day".
    """
    growth = (
        daily[list(BACKTEST_SERIES)]
        .rename(columns=BACKTEST_SERIES)
        .rename_axis("session")
        .reset_index()
        .melt(id_vars="session", var_name="Series", value_name=BACKTEST_VALUE_COLUMN)
    )
    # Enough decimals that the line stays smooth; 2 would make it stepped.
    growth[BACKTEST_VALUE_COLUMN] = growth[BACKTEST_VALUE_COLUMN].round(4)
    growth["Trading day"] = growth["session"].dt.strftime("%Y-%m-%d").map(date_label)
    growth[BACKTEST_DATE_COLUMN] = noon_timestamps(growth["session"])
    return growth.drop(columns="session")


def backtest_plot(daily):
    """
    Create the "Growth of $1" gr.LinePlot() of the max Sharpe portfolio and
    the equal-weight baseline. The app calls this inside a gr.render()
    function so the plot is rebuilt from scratch whenever the selected date
    changes.

    Parameters
    ----------
    daily : pd.DataFrame
        Wealth from data_loading.load_backtest_daily().

    Returns
    -------
    gr.LinePlot
        An interactive LinePlot in US dollars.
    """
    growth = backtest_growth_df(daily)
    return gr.LinePlot(
        value=growth,
        title="Growth of $1",
        x=BACKTEST_DATE_COLUMN,
        x_title="Date (market close)",
        # A time axis, so the plot labels only as many dates as fit,
        # however long the back test is.
        sort="x",
        y=BACKTEST_VALUE_COLUMN,
        color="Series",
        color_map=BACKTEST_COLORS,
        tooltip=["Trading day", "Series", BACKTEST_VALUE_COLUMN],
        y_lim=[
            float(0.95 * growth[BACKTEST_VALUE_COLUMN].min()),
            float(1.05 * growth[BACKTEST_VALUE_COLUMN].max()),
        ],
        height=BACKTEST_PLOT_HEIGHT,
    )


def forecasts_period_markdown(backtest, forecasts_metadata):
    """
    Generate one bullet on whether the back test and the forecast accuracy
    metrics cover the same trading days. Both end on the selected date, but
    their lengths are separate backend settings (contract v46). Since v52
    they are equal (and every date in the bucket was recomputed after
    v52), but either setting can change. So the periods are compared
    instead of assumed: they
    match when the number of days and the first and last day are equal.

    Parameters
    ----------
    backtest : BacktestMetadata
        Loaded back test metadata.

    forecasts_metadata : ForecastsMetadata | None
        The same date's forecasts metadata, if available.

    Returns
    -------
    str
        A markdown bullet, starting with "- ".
    """
    b = backtest
    if forecasts_metadata is None:
        return (
            "- **Forecasts' period:** the back test and the forecast accuracy "
            "metrics under Timeseries Analysis both end on the selected date, but "
            "their lengths are separate settings, so they can start on different "
            "dates."
        )
    f = forecasts_metadata
    if (
        b.trading_days == f.target_trading_days
        and b.start_date == f.evaluation_start_date
        and b.end_date == f.evaluation_end_date
    ):
        return (
            "- **Same period as the forecasts:** the back test and the forecast "
            f"accuracy metrics under Timeseries Analysis cover the same "
            f"{b.trading_days} trading days ({b.start_date} to {b.end_date}). "
            "Their lengths are separate settings, so they can differ if either "
            "setting changes."
        )
    return (
        "- **Not the forecasts' period:** the back test covers "
        f"{b.trading_days} trading days ({b.start_date} to {b.end_date}), and "
        "the forecast accuracy metrics under Timeseries Analysis cover "
        f"{f.target_trading_days} ({f.evaluation_start_date or 'n/a'} to "
        f"{f.evaluation_end_date or 'n/a'}), so their numbers do not come from "
        "the same days."
    )


def backtest_assumptions_markdown(metadata, forecasts_metadata=None):
    """
    Generate the "Back testing" part of the assumptions accordion: the
    contract's suggested wording (v46), with the window lengths read from
    the file, then its notes on reading the results. A note on the fallback
    is added only when a rebalance used it. The text holds for any back
    test length (every number is read from the file). Whether the back
    test covers the same days as the forecast metrics is checked, not
    assumed (forecasts_period_markdown). The
    investment-advice disclaimer is not repeated here; it is shown once, at
    the bottom of the page.

    Parameters
    ----------
    metadata : BacktestMetadata
        Loaded back test metadata.

    forecasts_metadata : ForecastsMetadata | None
        The same date's forecasts metadata, if available, to compare the
        two periods.

    Returns
    -------
    str
        A `###` heading, one paragraph, and a bullet list.
    """
    m = metadata
    n = m.trading_days
    r = m.rebalance_interval_sessions
    t = m.training_window_returns
    volatility_note = []
    if (
        m.max_sharpe.annualized_volatility is not None
        or m.equal_weight.annualized_volatility is not None
    ):
        # The volatility cards exist only for contract v42+ dates.
        volatility_note = [
            "- **Realized versus estimated volatility:** annualized volatility "
            "(realized) is the sample standard deviation of the portfolio's daily "
            "simple returns over the back test × √252, in percent. It is measured out "
            "of sample, while the volatility plotted under Latest Optimization is an "
            "in-sample estimate. Scaling by √252 assumes daily returns are serially "
            f"uncorrelated, and with only {n} returns the value is itself noisy.",
        ]
    lines = [
        "### Back testing",
        f"Growth of $1 over the last {n} trading days. Every {r} trading days, the "
        f"max Sharpe ratio portfolio is re-optimized on the previous {t} daily "
        "returns, using only data available at that date, and the baseline is reset "
        "to equal weights; between those dates no trades are made and weights drift. "
        "Execution is idealized, with no transaction costs. This is one period of "
        f"{n} trading days for a fixed set of tickers chosen with hindsight, so it "
        "does not show that either portfolio is better.",
        "",
        "- **Rebalance constraints:** they apply to the target weights set at each rebalance. "
        "Between rebalances, weights can drift past the per-ticker weight cap.",
        "- **Metrics:** cumulative return is the compounded total over the period, in "
        "percent. CAGR is the compound annual growth rate, in percent. Max drawdown is "
        "the largest peak-to-trough decline of the portfolio's value, in percent.",
        "- **CAGR and annualized return are different quantities:** CAGR is compounded "
        "and realized over the back test, while the annualized returns plotted under "
        "Latest Optimization are arithmetic, in-sample estimates.",
        f"- **CAGR extrapolates:** it scales the {n}-trading-day window to a full "
        "year. For a window much shorter than a year, a few good days give a large "
        "number; for a window close to a year, CAGR is close to cumulative return. "
        "Prefer cumulative return as the headline figure.",
        *volatility_note,
        f"- **Small sample:** one window of {n} trading days cannot show that either "
        "portfolio is better, even when it is about a year long. The difference is "
        "one noisy outcome of one market period, and the back test has only "
        f"{m.rebalance_count} rebalancing decisions.",
        "- **Fixed universe:** the tickers are the ones in the portfolio today, chosen "
        "with hindsight, for both portfolios.",
        "- **Idealized execution:** each rebalance happens exactly at the close whose "
        "price the optimization just used, with no transaction costs or slippage. The "
        "max Sharpe ratio portfolio generally trades more than the baseline, so costs "
        "would hurt it more. This is not an execution-realistic trading simulation.",
        "- **Prices:** returns come from Massive.com's adjusted closes, and dividends "
        "are not assumed to be included. If they are not, these are price returns, "
        "which understate the tickers that pay dividends.",
        f"- **Last rebalance:** it was {r} trading days before the end of the back "
        "test, so it used older data than the portfolio under Latest Optimization. "
        "That portfolio is one more optimization at the end, and it adds no return to "
        "the back test.",
        "- **Comparing dates:** consecutive dates overlap almost entirely, and the "
        "settings can differ between them. Compare the number of trading days and the "
        "rebalance schedule before comparing metrics across dates.",
        forecasts_period_markdown(m, forecasts_metadata),
    ]
    if m.fallback_count > 0:
        fallback = f" ({m.fallback_assumption})" if m.fallback_assumption else ""
        lines.append(
            f"- **Fallback:** {m.fallback_count} of the {m.rebalance_count} rebalances "
            f"did not use a new optimization{fallback}."
        )
    return os.linesep.join(lines)


def capital_allocation_line(cal_group, max_sharpe_ratio):
    """
    Clip the capital allocation line (the `tangency_line` group of the
    .h5 file) so it runs from (0, risk-free rate) to the max Sharpe ratio
    point and no further, since portfolios beyond it would need leverage.

    Since contract v31 the backend's line already ends there; date folders
    written before v31 extend it to the largest efficient-frontier risk.
    Clipping both is harmless: points with risk below the max Sharpe ratio
    risk are kept (points within CAL_TOLERANCE of it count as that point),
    and the line ends exactly at the max Sharpe ratio point. Nothing is
    extrapolated; the only added point is the max Sharpe ratio point from
    the file.

    Parameters
    ----------
    cal_group : XYData
        The capital allocation line as stored in the file (the
        `tangency_line` group, whose name did not change).

    max_sharpe_ratio : XYData
        The `max_sharpe_ratio` group (one point).

    Returns
    -------
    XYData
        The clipped line, sorted by risk, ending at the max Sharpe ratio
        point.
    """
    x_end = float(max_sharpe_ratio.xs[0])
    y_end = float(max_sharpe_ratio.ys[0])
    tolerance = CAL_TOLERANCE * max(1.0, abs(x_end))
    xs = np.asarray(cal_group.xs, dtype=float)
    ys = np.asarray(cal_group.ys, dtype=float)
    keep = np.isfinite(xs) & np.isfinite(ys) & (xs < x_end - tolerance)
    order = np.argsort(xs[keep], kind="stable")
    return XYData(
        xs=np.append(xs[keep][order], x_end),
        ys=np.append(ys[keep][order], y_end),
    )


def portfolio_plot_subtitle(periods_per_year):
    """
    Return the contract's suggested subtitle for the portfolio optimization
    plot, with the trading days per year read from the metadata.

    Parameters
    ----------
    periods_per_year : int | None
        `annualization.periods_per_year` from optimization_metadata.yml, or
        None if it is not available.

    Returns
    -------
    str
        The two-line subtitle; it names 252 trading days when
        periods_per_year is None.
    """
    if periods_per_year is None:
        return PORTFOLIO_PLOT_SUBTITLE
    return PORTFOLIO_PLOT_SUBTITLE_TEMPLATE.format(periods_per_year=periods_per_year)


def portfolio_plot_limits(series):
    """
    Compute axis limits that fit the plotted data, so no empty area is left
    where an unclipped capital allocation line used to extend. NaN points
    are ignored, and the risk axis always includes 0, where the capital
    allocation line starts.

    Parameters
    ----------
    series : list[XYData]
        Every series drawn on the plot (the capital allocation line already
        clipped).

    Returns
    -------
    tuple[tuple[float, float], tuple[float, float]]
        (x limits, y limits), each padded by PORTFOLIO_PLOT_MARGIN of the
        data's range.
    """
    xs = np.concatenate([np.asarray(s.xs, dtype=float) for s in series])
    ys = np.concatenate([np.asarray(s.ys, dtype=float) for s in series])
    finite = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[finite], ys[finite]

    def padded(low, high):
        margin = PORTFOLIO_PLOT_MARGIN * (high - low) if high > low else 1.0
        return (float(low - margin), float(high + margin))

    return padded(min(0.0, xs.min()), xs.max()), padded(ys.min(), ys.max())


def portfolio_optimization_figure(plot_data, metadata):
    """
    Plot the portfolio optimization: the efficient frontier, the capital
    allocation line clipped at the max Sharpe ratio point, the random
    portfolios, the max Sharpe ratio and minimum variance portfolios, and
    (for contract v32+ dates) the maximum return portfolio.
    All values are annualized (arithmetic) and in percent, used exactly as
    the files give them. NaN points on the efficient frontier break the
    line.

    The plot area is square. The title and subtitle are left-aligned with
    the y-axis: the subtitle is the axes' left title and the title is
    placed just above it. The data date is not repeated on the figure; the
    date dropdown at the top of the page shows it. The legend sits right
    of the axes, with
    opaque keys so the faint random portfolios are still visible there.
    The figure uses constrained layout, so the legend and titles fit
    inside the saved image (Gradio saves it without tight bounding boxes).
    The figure is created without pyplot, which is not thread-safe.

    Parameters
    ----------
    plot_data : dict[str, XYData]
        Loaded plot data.

    metadata : OptimizationMetadata | None
        Loaded optimization metadata, for the risk-free rate, the trading
        days per year, and the maximum return portfolio. The plot is still
        drawn without it, with less detailed labels.

    Returns
    -------
    Figure
        A Matplotlib Figure object to be displayed on the UI.
    """
    cal_label = "Capital allocation line"
    if metadata is not None:
        cal_label += f" (risk-free rate {metadata.risk_free_rate:.2f}%)"
    cal = capital_allocation_line(
        plot_data["tangency_line"], plot_data["max_sharpe_ratio"]
    )
    fig = Figure(figsize=PORTFOLIO_PLOT_SIZE, layout="constrained")
    fig.get_layout_engine().set(w_pad=PORTFOLIO_LAYOUT_PAD, h_pad=PORTFOLIO_LAYOUT_PAD)
    ax = fig.subplots(nrows=1, ncols=1)
    ax.plot(
        plot_data["efficient_frontier"].xs,
        plot_data["efficient_frontier"].ys,
        c="#009E73",
        zorder=1,
        label="Efficient frontier",
    )
    ax.plot(cal.xs, cal.ys, c="#F0E442", zorder=1, label=cal_label)
    ax.scatter(
        plot_data["simulated_portfolios"].xs,
        plot_data["simulated_portfolios"].ys,
        alpha=0.1,
        s=2,
        c="#0072B2",
        zorder=10,
        label="Random portfolios",
    )
    ax.scatter(
        plot_data["max_sharpe_ratio"].xs,
        plot_data["max_sharpe_ratio"].ys,
        c="#CC79A7",
        marker="*",
        s=200,
        zorder=10,
        label="Max Sharpe ratio portfolio",
    )
    ax.scatter(
        plot_data["min_var_portfolio"].xs,
        plot_data["min_var_portfolio"].ys,
        c="#E69F00",
        zorder=10,
        label="Minimum variance portfolio",
    )
    plotted = [
        plot_data["efficient_frontier"],
        cal,
        plot_data["simulated_portfolios"],
        plot_data["max_sharpe_ratio"],
        plot_data["min_var_portfolio"],
    ]
    # The top of the efficient frontier, from the YAML (contract v32; the
    # .h5 file has no group for it). Same units as the .h5 points.
    max_return = getattr(metadata, "max_return", None)
    if max_return is not None:
        point = XYData(
            xs=np.array([max_return.point.risk]),
            ys=np.array([max_return.point.annualized_return]),
        )
        ax.scatter(
            point.xs,
            point.ys,
            c="#D55E00",
            marker="^",
            s=80,
            zorder=10,
            label="Maximum return portfolio",
        )
        plotted.append(point)
    xlim, ylim = portfolio_plot_limits(plotted)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_box_aspect(1)
    ax.set_xlabel(PORTFOLIO_PLOT_X_LABEL)
    ax.set_ylabel("Annualized Arithmetic Expected Return (%)")
    subtitle = ax.set_title(
        portfolio_plot_subtitle(getattr(metadata, "periods_per_year", None)),
        loc="left",
        fontsize="small",
    )
    # Anchored to the subtitle's top-left corner, so the title starts at
    # the y-axis too and never overlaps a two-line subtitle. As an axes
    # child it is included in the constrained layout.
    ax.annotate(
        PORTFOLIO_PLOT_TITLE,
        xy=(0, 1),
        xycoords=subtitle,
        xytext=(0, PORTFOLIO_TITLE_GAP),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize="large",
        fontweight="bold",
    )
    # Anchored at the axes' top-right corner with a gap in font units, not
    # a fraction of the axes width: the square aspect resizes the axes
    # after the layout makes room for the legend, and a width-relative gap
    # would then push the legend past the figure's edge.
    legend = ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.0, 1.0),
        borderaxespad=0.8,
        fontsize="small",
    )
    # Only the legend keys; the plotted points keep their transparency.
    for handle in legend.legend_handles:
        handle.set_alpha(1.0)
    return fig


class FSFinance:
    def __init__(self):
        """
        Instantiate the app class and the S3 client. Data is not loaded
        here: the available dates are listed on every page load, and the
        files for a date are downloaded when that date is selected.

        Loaded dates are cached in memory, shared by all visitors. Nothing
        that depends on a visitor's selection is stored on this object.

        A local `.env` file, if there is one, overrides variables already
        set in the environment. If the S3 connection settings are missing
        or invalid, the names of the variables at fault are logged (never
        their values) and the page shows a message instead of data.
        """
        load_dotenv(override=True)
        if not os.path.exists(INPUT_FOLDER):
            os.mkdir(INPUT_FOLDER)
            print(f"Folder '{INPUT_FOLDER}' created")
        else:
            print(f"Folder '{INPUT_FOLDER}' already exists")
        try:
            self.downloader = S3Downloader(bucket_name=os.getenv(BUCKET_NAME_ENV))
        except S3ConfigurationError as error:
            print(f"Could not create the S3 client: {error}")
            self.downloader = None
        except (BotoCoreError, ValueError) as error:
            print(f"Could not create the S3 client: {type(error).__name__}")
            self.downloader = None
        # Date -> (marker ETags, DateData), least recently used first, at
        # most MAX_CACHED_DATES entries. See date_data().
        self._cache = OrderedDict()
        self._cache_lock = threading.Lock()

    def list_dates(self):
        """
        List the dates that are complete in both top-level folders, with
        the ETags of their marker files (`optimization_metadata.yml` and
        `all_forecasts.csv`) and of the optional `all_forecasts_metadata.yml`,
        `portfolio_backtest_daily.csv`, `portfolio_backtest_metadata.yml`,
        and `ticker_names.yml`. Keys whose segment after the folder is not
        a valid date are ignored.

        Returns
        -------
        tuple[dict[str, tuple[str, str, str | None, str | None, str | None, str | None]], str | None]
            Available date -> (metadata ETag, forecasts ETag, forecasts
            metadata ETag, back test daily ETag, back test metadata ETag,
            ticker names ETag, with None for an optional file the date does
            not have), newest first, and an error message (None if dates
            were found).
        """
        if self.downloader is None:
            return {}, "The connection to the data storage could not be set up."
        missing = [
            env_var
            for env_var in (BUCKET_NAME_ENV, PORTFOLIO_FOLDER_ENV, TIME_SERIES_FOLDER_ENV)
            if not folder_name(env_var)
        ]
        if missing:
            print(f"Missing configuration: {', '.join(missing)}")
            return {}, "The data storage location is not configured."
        bucket_name = os.getenv(BUCKET_NAME_ENV)
        portfolio_keys = self.downloader.list_keys(
            bucket_name, folder_name(PORTFOLIO_FOLDER_ENV)
        )
        forecast_keys = self.downloader.list_keys(
            bucket_name, folder_name(TIME_SERIES_FOLDER_ENV)
        )
        if portfolio_keys is None or forecast_keys is None:
            return {}, "The list of available dates could not be read from the data storage."
        markers = {
            date: (
                portfolio_keys[f"{date}/{OPTIMIZATION_METADATA_KEY}"],
                forecast_keys[f"{date}/{FORECASTS_KEY}"],
                forecast_keys.get(f"{date}/{FORECASTS_METADATA_KEY}"),
                portfolio_keys.get(f"{date}/{BACKTEST_DAILY_KEY}"),
                portfolio_keys.get(f"{date}/{BACKTEST_METADATA_KEY}"),
                portfolio_keys.get(f"{date}/{TICKER_NAMES_KEY}"),
            )
            for date in available_dates(portfolio_keys, forecast_keys)
        }
        if not markers:
            return {}, "No dates with complete data are available yet."
        return markers, None

    def fetch_and_load(self, folder_env_var, date, filename, loader):
        """
        Download one file from `<folder>/<date>/` in the bucket into
        `input/<date>/` and load it.

        Parameters
        ----------
        folder_env_var : str
            Name of the environment variable holding the top-level folder
            name.

        date : str
            Date folder (`YYYY-MM-DD`).

        filename : str
            File name within the date folder.

        loader : Callable[[str], Any]
            Function from data_loading that loads and validates the file.

        Returns
        -------
        tuple[Any | None, str | None]
            (loaded data, None) on success, or (None, error message).
        """
        object_name = f"{folder_name(folder_env_var)}/{date}/{filename}"
        local_filename = os.path.join(INPUT_FOLDER, date, filename)
        if self.downloader is None or not self.downloader.download_file(
            os.getenv(BUCKET_NAME_ENV), object_name, local_filename
        ):
            return None, f"`{date}/{filename}` could not be downloaded."
        try:
            return loader(local_filename), None
        except DataLoadError as error:
            print(f"Could not load {object_name}: {error}")
            return None, str(error)

    def load_date(
        self,
        date,
        forecasts_metadata_published,
        backtest_published,
        ticker_names_published=False,
    ):
        """
        Download and load the files from one date folder. The optional
        all_forecasts_metadata.yml, back test, and ticker_names.yml files
        are downloaded only if the folder listing showed them.

        Parameters
        ----------
        date : str
            Date folder (`YYYY-MM-DD`).

        forecasts_metadata_published : bool
            True if the date folder has all_forecasts_metadata.yml.

        backtest_published : bool
            True if the date folder has either back test file.

        ticker_names_published : bool
            True if the date folder has ticker_names.yml.

        Returns
        -------
        DateData
            The loaded files or their error messages.
        """
        os.makedirs(os.path.join(INPUT_FOLDER, date), exist_ok=True)
        plot_data, plot_data_error = self.fetch_and_load(
            PORTFOLIO_FOLDER_ENV, date, PLOT_DATA_KEY, load_plot_data
        )
        metadata, metadata_error = self.fetch_and_load(
            PORTFOLIO_FOLDER_ENV,
            date,
            OPTIMIZATION_METADATA_KEY,
            load_optimization_metadata,
        )
        forecasts, forecasts_error = self.fetch_and_load(
            TIME_SERIES_FOLDER_ENV, date, FORECASTS_KEY, load_forecasts
        )
        if forecasts_metadata_published:
            forecasts_metadata, forecasts_metadata_error = self.fetch_and_load(
                TIME_SERIES_FOLDER_ENV,
                date,
                FORECASTS_METADATA_KEY,
                load_forecasts_metadata,
            )
        else:
            forecasts_metadata = None
            forecasts_metadata_error = FORECASTS_METADATA_UNPUBLISHED
        if backtest_published:
            backtest_daily, backtest_daily_error = self.fetch_and_load(
                PORTFOLIO_FOLDER_ENV, date, BACKTEST_DAILY_KEY, load_backtest_daily
            )
            backtest_metadata, backtest_metadata_error = self.fetch_and_load(
                PORTFOLIO_FOLDER_ENV,
                date,
                BACKTEST_METADATA_KEY,
                load_backtest_metadata,
            )
        else:
            backtest_daily = backtest_metadata = None
            backtest_daily_error = backtest_metadata_error = BACKTEST_UNPUBLISHED
        if ticker_names_published:
            ticker_names, ticker_names_error = self.fetch_and_load(
                PORTFOLIO_FOLDER_ENV, date, TICKER_NAMES_KEY, load_ticker_names
            )
        else:
            ticker_names = None
            ticker_names_error = TICKER_NAMES_UNPUBLISHED
        return DateData(
            date=date,
            metadata=metadata,
            metadata_error=metadata_error,
            plot_data=plot_data,
            plot_data_error=plot_data_error,
            forecasts=forecasts,
            forecasts_error=forecasts_error,
            forecasts_metadata=forecasts_metadata,
            forecasts_metadata_error=forecasts_metadata_error,
            forecasts_metadata_published=forecasts_metadata_published,
            backtest_daily=backtest_daily,
            backtest_daily_error=backtest_daily_error,
            backtest_metadata=backtest_metadata,
            backtest_metadata_error=backtest_metadata_error,
            backtest_published=backtest_published,
            ticker_names=ticker_names,
            ticker_names_error=ticker_names_error,
            ticker_names_published=ticker_names_published,
        )

    def date_data(self, date, marker_etags):
        """
        Return the data for a date, from the cache when possible.

        A cached date is reused only while the ETags of its marker files
        (and of the optional forecasts metadata, back test, and ticker
        names files) are
        unchanged, so a backend re-run of that date is downloaded again. Only
        complete dates are cached, so a failed download is retried on the
        next request. The cache holds at most MAX_CACHED_DATES dates: using
        a date makes it the most recently used, and adding one beyond the
        limit drops the least recently used. The lock makes concurrent
        requests for a date download it once and never read a half-written
        local file.

        Parameters
        ----------
        date : str
            Date folder (`YYYY-MM-DD`).

        marker_etags : tuple[str, str, str | None, str | None, str | None, str | None]
            ETags of the date's optimization metadata, forecasts, forecasts
            metadata, back test daily file, back test metadata, and ticker
            names (None for an optional file the date does not have).

        Returns
        -------
        DateData
            The loaded files or their error messages.
        """
        with self._cache_lock:
            cached = self._cache.get(date)
            if cached is not None and cached[0] == tuple(marker_etags):
                self._cache.move_to_end(date)
                return cached[1]
            data = self.load_date(
                date,
                forecasts_metadata_published=marker_etags[2] is not None,
                backtest_published=(
                    marker_etags[3] is not None or marker_etags[4] is not None
                ),
                ticker_names_published=marker_etags[5] is not None,
            )
            if data.complete():
                self._cache[date] = (tuple(marker_etags), data)
                self._cache.move_to_end(date)
                while len(self._cache) > MAX_CACHED_DATES:
                    self._cache.popitem(last=False)
            return data

    def selected_data(self, date, markers):
        """
        Return the data for a visitor's selected date. If nothing is
        selected, or the selection is not an available date, the newest
        available date is used.

        Parameters
        ----------
        date : str | None
            Value of the date dropdown.

        markers : dict[str, tuple[str, str, str | None, str | None, str | None, str | None]]
            Available dates and marker ETags from list_dates().

        Returns
        -------
        DateData | None
            The date's data, or None if no dates are available.
        """
        if not markers:
            return None
        if date not in markers:
            date = max(markers)
        return self.date_data(date, markers[date])

    def resolve_ticker(self, forecasts, ticker):
        """
        Return the ticker if the forecasts contain it, otherwise the first
        available ticker. Ticker sets can differ between dates.

        Parameters
        ----------
        forecasts : pd.DataFrame
            Forecasts from data_loading.load_forecasts().

        ticker : str | None
            Value of the ticker dropdown.

        Returns
        -------
        str
            A ticker present in the forecasts.
        """
        tickers = forecast_tickers(forecasts.columns)
        return ticker if ticker in tickers else tickers[0]

    def friendly_col_name(self, col_name):
        """
        Return a user-friendly version of a column name specifying
        whether the value is actual or modeled, and if modeled,
        what kind of model it is.

        Parameters
        ----------
        col_name : str
            Original column name

        Returns
        -------
        str
            User-friendly column name.
        """
        # Exact suffixes: "T_arimax" ends with "_arimax", not "_arima".
        if col_name.endswith(ARIMA_SUFFIX):
            return f"{col_name.removesuffix(ARIMA_SUFFIX)} (ARIMA forecast)"
        elif col_name.endswith(ARIMAX_SUFFIX):
            return f"{col_name.removesuffix(ARIMAX_SUFFIX)} (ARIMAX forecast)"
        elif col_name.endswith(NAIVE_SUFFIX):
            return f"{col_name.removesuffix(NAIVE_SUFFIX)} (Naive forecast)"
        else:
            return f"{col_name} (Actual)"

    def long_df(self, forecasts, ticker):
        """
        Isolate actual, ARIMA-forecast, ARIMAX-forecast, and naive-forecast
        adjusted close prices of a ticker and pivot them from the wide
        dataframe into a long format suitable for visualization with
        gr.LinePlot(). The naive series is included only when the date
        folder has it (contract v19+), and the ARIMAX series likewise
        (v54+).

        Empty values are dropped: actual prices on the live forecast row,
        and ARIMA or ARIMAX forecasts after a missing close (contract v20)
        or, for ARIMAX, a missing regressor value, where the line joins
        across the gap. A "Model" column describes each point for the
        tooltip, including each ARIMA and ARIMAX forecast's own (p, d, q).

        "Date" is a real timestamp so the plot's date axis can thin its
        labels, with each close placed at noon (see noon_timestamps).
        "Trading day" is the same date as text with its weekday, e.g.
        "2026-10-09 (Fri)", for the tooltip.

        Parameters
        ----------
        forecasts : pd.DataFrame
            Forecasts from data_loading.load_forecasts().

        ticker : str
            The ticker to be plotted.

        Returns
        -------
        pd.DataFrame
            DataFrame for plotting with gr.LinePlot(), with columns
            "Date", "Series", "Adjusted Close ($)", "Model", and
            "Trading day".
        """
        arima_col = f"{ticker}{ARIMA_SUFFIX}"
        arimax_col = arimax_column(forecasts, ticker)
        naive_col = naive_column(forecasts, ticker)
        value_columns = (
            [ticker, arima_col]
            + ([arimax_col] if arimax_col else [])
            + ([naive_col] if naive_col else [])
        )
        orders = arima_orders(forecasts, ticker)
        arima_labels = pd.Series(
            [arima_model_label(p, d, q) for p, d, q in orders.itertuples(index=False)],
            index=orders.index,
        )
        x_orders = arimax_orders(forecasts, ticker)
        arimax_labels = pd.Series(
            [
                arimax_model_label(p, d, q)
                for p, d, q in x_orders.itertuples(index=False)
            ],
            index=x_orders.index,
        )
        select_df = forecasts[value_columns].reset_index()
        select_df = select_df.melt(
            id_vars="pred_date",
            value_vars=value_columns,
            var_name="Series",
            value_name="Adjusted Close ($)",
        )
        select_df = select_df.dropna(subset=["Adjusted Close ($)"])
        select_df["Model"] = np.select(
            [
                select_df["Series"] == arima_col,
                select_df["Series"] == arimax_col,
                select_df["Series"] == naive_col,
            ],
            [
                select_df["pred_date"].map(arima_labels),
                select_df["pred_date"].map(arimax_labels),
                NAIVE_TOOLTIP,
            ],
            default=ACTUAL_TOOLTIP,
        )
        select_df["Series"] = select_df["Series"].apply(self.friendly_col_name)
        select_df["Adjusted Close ($)"] = select_df["Adjusted Close ($)"].round(2)
        select_df["Trading day"] = (
            select_df["pred_date"].dt.strftime("%Y-%m-%d").map(date_label)
        )
        select_df["pred_date"] = noon_timestamps(select_df["pred_date"])
        return select_df.rename(columns={"pred_date": "Date"})

    def timeseries_plot(self, forecasts, ticker):
        """
        Create a gr.LinePlot() with actual prices and ARIMA, ARIMAX (when
        the date has it, contract v54+), and naive forecasts for a ticker.
        Each series has a fixed color, and hovering
        a point shows the model behind it. The app calls this inside a
        gr.render() function so the plot is rebuilt from scratch whenever
        the selected date or ticker changes.

        Parameters
        ----------
        forecasts : pd.DataFrame
            Forecasts from data_loading.load_forecasts().

        ticker : str
            The ticker to be plotted.

        Returns
        -------
        gr.LinePlot
            An interactive LinePlot with ticker information.
        """
        long_df = self.long_df(forecasts, ticker)
        min_value = float(0.9 * long_df["Adjusted Close ($)"].min())
        max_value = float(1.1 * long_df["Adjusted Close ($)"].max())
        colors = {
            self.friendly_col_name(ticker): ACTUAL_COLOR,
            self.friendly_col_name(f"{ticker}{ARIMA_SUFFIX}"): ARIMA_COLOR,
            self.friendly_col_name(f"{ticker}{ARIMAX_SUFFIX}"): ARIMAX_COLOR,
            self.friendly_col_name(f"{ticker}{NAIVE_SUFFIX}"): NAIVE_COLOR,
        }
        # Only series present in the data, so the legend never lists a
        # series the date folder does not have (e.g. naive before v19).
        color_map = {
            series: color
            for series, color in colors.items()
            if series in set(long_df["Series"])
        }
        chart = gr.LinePlot(
            value=long_df,
            title=f"{ticker}: actual close vs. one-day-ahead forecasts",
            x="Date",
            x_title="Date (market close)",
            # A time axis, so the plot labels only as many dates as fit,
            # however long the backtest is. Weekends and NYSE holidays show
            # as small gaps between points; the lines join across them.
            sort="x",
            y="Adjusted Close ($)",
            color="Series",
            color_map=color_map,
            tooltip=["Trading day", "Series", "Model"],
            y_lim=[min_value, max_value],
            height=TIMESERIES_PLOT_HEIGHT,
        )
        return chart

    def price_history_markdown(self, metadata):
        """
        Generate the line under the Latest Optimization heading stating the
        price history both portfolios were estimated from.

        Parameters
        ----------
        metadata : OptimizationMetadata
            Loaded optimization metadata.

        Returns
        -------
        str
            E.g. "**Price history:** daily adjusted closes from 2025-10-23
            to 2026-10-23".
        """
        return (
            f"**Price history:** daily adjusted closes from {metadata.date_from} "
            f"to {metadata.date_to}"
        )

    def optimization_assumptions_markdown(self, metadata, show_random_sampling):
        """
        Generate the bullet list of assumptions behind the portfolio
        optimization, shown in a collapsed accordion below the weights
        table (whose label serves as the heading). Includes what the
        abbreviations in the weights table's column names mean
        (problem_types_markdown), how the two
        portfolios differ when the date has both portfolios' weights
        (contract v28+), and, when the plot is shown, a "Random portfolio
        sampling" part on what the plotted random portfolios mean
        (random_sampling_markdown).

        Parameters
        ----------
        metadata : OptimizationMetadata
            Loaded optimization metadata.

        show_random_sampling : bool
            True if the plot (and so its random portfolios) is shown.

        Returns
        -------
        str
            String of markdown
        """
        m = metadata
        lines = [
            "- **Estimation window:** expected returns and covariances are estimated "
            "from the price history shown under the Latest Optimization heading, so "
            "the optimum is noisy and sensitive to the dates chosen.",
            risk_free_rate_markdown(m),
            "- **Weights** are in percent and rounded, so they may not sum to exactly 100%.",
            problem_types_markdown(m),
        ]
        if m.min_var_weights is not None:
            # The contract's suggested wording near both portfolios' weights.
            lines.append(
                "- **Two portfolios:** the minimum variance portfolio uses only the "
                "estimated covariance of returns, not expected returns, so it is "
                "usually more stable from one date to the next than the max Sharpe "
                "portfolio. Both are estimated from about a year of daily data and "
                "share the same constraints (long-only, capped weights)."
            )
        if show_random_sampling:
            # A blank line ends the bullet list before the heading.
            lines += ["", random_sampling_markdown(m)]
        return os.linesep.join(lines)

    def portfolio_consistency_markdown(self, data):
        """
        Generate a warning if the optimization YAML and HDF5 files appear to
        come from different backend runs.

        Parameters
        ----------
        data : DateData
            Data for the selected date.

        Returns
        -------
        str
            Warning markdown, or an empty string if the files agree or
            either file is unavailable.
        """
        if data.metadata is None or data.plot_data is None:
            return ""
        if optimization_files_agree(data.metadata, data.plot_data):
            return ""
        return (
            "**Warning:** the plot and the table below appear to come from "
            "different backend runs. The backend may have been uploading new data "
            "for this date; reload the page in a minute to download it again."
        )

    def backtest_consistency_markdown(self, data):
        """
        Generate a warning if the back test's final optimization differs
        from the live optimization, which means the files come from
        different backend runs.

        Parameters
        ----------
        data : DateData
            Data for the selected date.

        Returns
        -------
        str
            Warning markdown, or an empty string if they agree or either
            file is unavailable.
        """
        if data.metadata is None or data.backtest_metadata is None:
            return ""
        if final_optimization_agrees(data.metadata, data.backtest_metadata):
            return ""
        return (
            "**Warning:** the back test and the latest optimization appear to come "
            "from different backend runs. The backend may have been uploading new "
            "data for this date; reload the page in a minute to download it again."
        )

    def date_warning_markdown(self, data):
        """
        Generate a warning if the files in the selected date folder do not
        describe that date.

        Parameters
        ----------
        data : DateData
            Data for the selected date.

        Returns
        -------
        str
            Warning markdown, or an empty string if everything agrees.
        """
        warnings = folder_date_warnings(
            data.date,
            data.metadata,
            data.forecasts,
            data.forecasts_metadata,
            data.backtest_metadata,
            data.backtest_daily,
        )
        if not warnings:
            return ""
        lines = [f"**Warning:** the files for {data.date} may describe another date."]
        lines += [f"- {warning}" for warning in warnings]
        return os.linesep.join(lines)

    def forecast_metrics_markdown(self, forecasts_metadata, unavailable_text, ticker):
        """
        Generate markdown of a ticker's forecast accuracy from
        all_forecasts_metadata.yml, in two parts: a table of RMSE, MAE, and
        MAPE for the ARIMA and naive forecasts and ARIMA directional
        accuracy, shown beside the plot, and a summary of relative MAE,
        skill, and what they mean, shown in a gray panel under the table
        and ending with a pointer to the methods accordion below the row. How to
        read the metrics (metrics_note_markdown) is in that accordion, to
        keep the panel short. Nothing is computed here;
        the backend publishes every metric so all surfaces report the same
        numbers.

        Parameters
        ----------
        forecasts_metadata : ForecastsMetadata | None
            Loaded forecasts metadata, if available.

        unavailable_text : str | None
            Explanation shown when forecasts_metadata is None.

        ticker : str
            The ticker.

        Returns
        -------
        tuple[str, str]
            Markdown for the table beside the plot and for the summary
            panel (empty when there are no metrics).
        """
        lines = ["### Forecast accuracy"]
        if forecasts_metadata is None:
            return os.linesep.join(lines + [unavailable_text or ""]), ""
        m = forecasts_metadata.metrics_for(ticker)
        if m is None:
            message = f"No accuracy metrics were published for {ticker}."
            return os.linesep.join(lines + [message]), ""
        if m.arima.directional_accuracy is None:
            direction = "n/a"
        else:
            direction = (
                f"{m.arima.directional_accuracy:.0%} "
                f"({format_value(m.arima.n_directional, 'd')} days)"
            )
        verdict = accuracy_verdict(m.relative_mae)
        lines += [
            f"Scored on {format_value(m.n_evaluated, 'd')} of "
            f"{forecasts_metadata.target_trading_days} trading days "
            f"({m.evaluation_start_date or 'n/a'} to {m.evaluation_end_date or 'n/a'}).",
            "",
            "| | ARIMA | Naive |",
            "| --- | ---: | ---: |",
            f"| RMSE ($/share) | {format_value(m.arima.rmse, '.2f')} "
            f"| {format_value(m.naive.rmse, '.2f')} |",
            f"| MAE ($/share) | {format_value(m.arima.mae, '.2f')} "
            f"| {format_value(m.naive.mae, '.2f')} |",
            f"| MAPE (%) | {format_value(m.arima.mape, '.2f')} "
            f"| {format_value(m.naive.mape, '.2f')} |",
            f"| Directional accuracy | {direction} | — |",
        ]
        summary = [
            "### ARIMA vs. naive",
            f"**Relative MAE (ARIMA ÷ naive):** {format_value(m.relative_mae, '.3f')}  ",
            f"**Skill (1 − relative MAE):** {format_value(m.skill, '.3f')}",
            "",
            verdict,
            "",
            "Click below for a full explanation of training and evaluation of "
            "the ARIMA and naive forecasts.",
        ]
        return os.linesep.join(lines), os.linesep.join(summary)

    def metrics_note_markdown(self, forecasts_metadata):
        """
        Generate the contract's suggested wording for interpreting the
        forecast accuracy metrics, shown under its own heading at the top of
        the methods accordion (see timeseries_intro_markdown). It names both
        the training window and the scoring window, read from the metadata,
        and keeps the contract's sample-size caveat for the latter.

        Parameters
        ----------
        forecasts_metadata : ForecastsMetadata | None
            Loaded forecasts metadata, if available.

        Returns
        -------
        str
            Markdown string for UI, or an empty string if no metrics are
            shown for this date.
        """
        if forecasts_metadata is None:
            return ""
        days = forecasts_metadata.target_trading_days
        return (
            "Accuracy over the last "
            f"{days} trading days, comparing each forecast with the actual close. "
            "Relative MAE below 1 (skill above 0) means ARIMA's errors were smaller "
            "than the naive forecast's. RMSE and MAE are in dollars per share; MAPE "
            "is in percent and can be compared across tickers. Directional accuracy "
            "is the share of days on which ARIMA predicted the direction of the move "
            "correctly; the naive forecast predicts no move, so it has none. "
            + metrics_windows_text(forecasts_metadata.training_window_returns, days)
        )

    def timeseries_intro_markdown(self, forecasts, forecasts_metadata, ticker_names=None):
        """
        Generate the explanatory markdown of the Timeseries Analysis
        section, shown below the plot and metrics inside a collapsed accordion
        (whose label serves as the heading). It starts with how to read the
        accuracy metrics (metrics_note_markdown; left out when the date has
        no forecasts metadata), then the contract's suggested wording on how
        the forecasts are made, why d = 1, and the naive baseline. Parts
        about model orders, ARIMAX (contract v54), and the naive forecast
        appear only when the date folder has those columns, and the
        "Reading the ARIMAX comparisons" part (arimax_reading_markdown) only
        when the metadata describes the ARIMAX model (v55).

        Parameters
        ----------
        forecasts : pd.DataFrame
            Forecasts from data_loading.load_forecasts().

        forecasts_metadata : ForecastsMetadata | None
            Loaded forecasts metadata, if available, for the metrics note,
            the training window length, and the order selection rule.

        ticker_names : dict[str, str] | None
            Symbol -> full name (contract v56), used to name the ARIMAX
            regressors; None if the date has no names.

        Returns
        -------
        str
            String of markdown
        """
        has_orders = any(
            str(column).endswith(ORDER_SUFFIXES) for column in forecasts.columns
        )
        has_naive = any(
            str(column).endswith(NAIVE_SUFFIX) for column in forecasts.columns
        )
        # Exact suffix (contract v54): "T_arimax" columns only.
        has_arimax = any(
            str(column).endswith(ARIMAX_SUFFIX) for column in forecasts.columns
        )
        window = training_window_text(
            forecasts_metadata.training_window_returns
            if forecasts_metadata is not None
            else None
        )
        how = (
            f"For every day and ticker, an ARIMA model is refit on {window}, and its "
            "orders p and q are chosen again, so they can change from one day to the "
            "next. If a close is missing from the data, the next day's ARIMA "
            "forecast is skipped and the line joins across the gap."
        )
        selection = order_selection_text(forecasts_metadata)
        if selection:
            how += f" {selection}"
        if has_arimax:
            how += (
                " An ARIMAX model is fit on the same window: a regression of the "
                "daily log return on lagged exogenous variables, with ARMA(p, q) "
                "errors, made from the same closes as the ARIMA forecast. Its orders "
                "are chosen the same way, except that (0, 0), a regression with no "
                "ARMA terms, is also a candidate. Its forecast is skipped when a "
                "regressor value it needs is missing."
            )
        if has_orders:
            how += " Hover over a forecast to see the model behind it."
        lines = []
        metrics_note = self.metrics_note_markdown(forecasts_metadata)
        if metrics_note:
            lines += ["### Reading the accuracy metrics", metrics_note]
        arimax_note = arimax_reading_markdown(forecasts_metadata, ticker_names)
        if arimax_note:
            lines.append(arimax_note)
        lines += [
            "### Walk-forward forecasts",
            "Each point represents a one-day-ahead forecast of adjusted closing price (US $). Models are refit at "
            "each trading day using a rolling window of historical log returns. Training and model selection use "
            "only data available before the forecast date, preventing temporal leakage. Historical predictions are "
            "evaluated against subsequently observed prices; the final point represents the next trading day's forecast. ",
            "### How these forecasts are made",
            how,
        ]
        if has_orders:
            lines += [
                "### Why d = 1",
                "The model is fit to daily log returns as ARIMA(p, 0, q). Turning "
                "prices into returns is one round of differencing, so the same model "
                "on log prices is ARIMA(p, 1, q). The tooltip shows the log-price "
                "version.",
            ]
        if has_naive:
            lines += [
                "### Naive forecast",
                "Today's close = yesterday's close (the most recent observed close). "
                "A model adds value only if its errors are smaller than the naive "
                "baseline's.",
            ]
        return os.linesep.join(lines)

    def run(self):
        """
        Run the Gradio app.

        The page is a single column: the page title (APP_TITLE_MD, a `#`
        heading), the links to the documentation (DOCS_LINKS_MD), the date
        dropdown and the individual assets accordion, then the Portfolio Optimization section, then the
        Timeseries Analysis section, each under a `#` heading. The Portfolio
        Optimization section stacks two parts under `##` headings: Historical Performance Back Test, then Latest
        Optimization. On every page load the available dates are listed and
        the newest is selected. Changing the date reloads both sections from
        that date's folder; changing the ticker redraws the time series plot. Plots
        are rebuilt with gr.render() rather than updated in place, because
        updating the value of an existing gr.LinePlot left the chart empty.
        Images in STATIC_FOLDER are served as static files.
        """
        # Make the accuracy table fill its half of the row beside the diagram
        # without breaking its column headers across lines, show the
        # date-selection title at the size of the "#" section
        # headings without making it a heading (the page title and the
        # section headings stay the only top-level headings), make the accordions' labels bold (its size
        # stays the default), let the individual assets table's column
        # titles wrap onto more than one line, and give the back test cards a large value (the
        # last line, under its label) and each portfolio's colors, and fit the
        # static diagrams to their columns with a 50% gray border.
        css = """
        .metrics-table table { width: 100% !important; }
        .metrics-table th { white-space: nowrap !important; }
        .date-title p {
            font-size: var(--text-xxl) !important;
            font-weight: var(--prose-header-text-weight, 600) !important;
        }
        .methods-accordion .label-wrap > span:first-child {
            font-weight: 700 !important;
        }
        .assets-table th, .assets-table th * {
            white-space: normal !important;
            text-overflow: clip !important;
            overflow-wrap: normal !important;
        }
        .backtest-card p { margin: 0 !important; }
        .backtest-card p:last-child {
            font-size: var(--text-xxl) !important;
            font-weight: 700 !important;
        }
        """
        css += f"""
        .max-sharpe-card {{ background: {BACKTEST_CARD_COLOR} !important; }}
        .max-sharpe-card p {{ color: white !important; }}
        .baseline-card {{ background: {BACKTEST_BASELINE_CARD_COLOR} !important; }}
        .baseline-card p {{ color: black !important; }}
        .static-diagram {{
            display: block;
            width: 100%;
            height: auto;
            border: 2px solid {DIAGRAM_BORDER_COLOR};
            box-sizing: border-box;
        }}
        """
        # Serve the page's static images directly from STATIC_FOLDER, without
        # copying them into Gradio's cache. Must be called before the Blocks
        # are created. Only this folder is exposed, never input/ or the
        # repo root.
        gr.set_static_paths(paths=[STATIC_FOLDER])
        # Gradio 6 takes custom CSS in launch(), not in the Blocks constructor;
        # the browser tab title stays in the constructor and is the display
        # name (APP_TITLE).
        with gr.Blocks(title=APP_TITLE) as app:
            # Available dates and marker ETags for this visitor's page load.
            marker_state = gr.State({})
            gr.Markdown(APP_TITLE_MD)
            gr.Markdown(DOCS_LINKS_MD)
            gr.Markdown(
                "Trading day selection (default is most recent day) and individual "
                "asset information",
                elem_classes=["date-title"],
            )
            date_dropdown = gr.Dropdown(
                choices=[],
                value=None,
                label="Data as of (NYSE trading day)",
                interactive=True,
            )
            listing_md = gr.Markdown("")
            date_warning_md = gr.Markdown("")

            # Two collapsed accordions under the date selector, because they
            # concern both sections, styled like the other accordions (their
            # labels serve as headings):
            # - Each ticker held on its own (contract v32). A table rather
            #   than points on the portfolio plot: under a binding weight cap
            #   single tickers are not feasible portfolios. Numeric columns,
            #   so clicking a header sorts by value. Absent for dates before
            #   v32 or without optimization metadata.
            # - When the date was computed and under which contract version
            #   (contract v48), with how a date computed after it relates to
            #   its data. Absent for files written before v48.
            @gr.render(
                inputs=[date_dropdown, marker_state],
                triggers=[date_dropdown.change],
            )
            def render_date_details(date, markers):
                data = self.selected_data(date, markers)
                if data is None or data.metadata is None:
                    return
                # The "Name" column (contract v56) appears only when the
                # date has ticker_names.yml and it loaded.
                assets = assets_df(data.metadata, data.ticker_names)
                if assets is not None:
                    with gr.Accordion(
                        "Information about and names of individual assets...",
                        open=False,
                        elem_classes=["methods-accordion"],
                    ):
                        gr.Markdown(assets_caption_markdown(data.metadata.constraints))
                        gr.DataFrame(
                            value=assets,
                            datatype=[
                                "str" if column in ("Ticker", "Name") else "number"
                                for column in assets.columns
                            ],
                            row_count=len(assets),
                            interactive=False,
                            column_widths=assets_column_widths(assets.columns),
                            # A long name wraps instead of being cut off on
                            # narrow screens; the header CSS (.assets-table)
                            # lets the numeric column titles wrap too.
                            wrap=True,
                            elem_classes=["assets-table"],
                        )
                computed_md = date_computed_markdown(data.metadata)
                if computed_md:
                    with gr.Accordion(
                        "About this date's data...",
                        open=False,
                        elem_classes=["methods-accordion"],
                    ):
                        gr.Markdown(computed_md)

            # Both sections are stacked on one page: Portfolio Optimization on
            # top, Timeseries Analysis below. Inner headings start at ## so
            # these # section headings stay the most prominent.
            gr.Markdown("# Portfolio Optimization")

            @gr.render(
                inputs=[date_dropdown, marker_state],
                triggers=[date_dropdown.change],
            )
            def render_portfolio(date, markers):
                data = self.selected_data(date, markers)
                if data is None:
                    return

                # Rendered here, not left in the page, so the plot is rebuilt
                # for each date. The heading stays when the files are missing
                # (dates before v36), with a message in place of each part.
                gr.Markdown(backtest_heading_markdown(data.backtest_metadata))
                backtest_warning_md = self.backtest_consistency_markdown(data)
                if backtest_warning_md:
                    gr.Markdown(backtest_warning_md)
                constraints = (
                    data.metadata.constraints if data.metadata is not None else None
                )
                if data.backtest_metadata is not None:
                    # Two columns: both portfolios' cards on the left, the
                    # rolling optimization diagram on the right. On narrow
                    # screens the diagram moves below the cards.
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=1, min_width=HALF_COLUMN_MIN_WIDTH):
                            for heading, metrics, card_class in backtest_card_rows(
                                data.backtest_metadata,
                                constraints_markdown(
                                    constraints, "Rebalance constraints"
                                ),
                            ):
                                gr.Markdown(heading)
                                # Panels narrower than Gradio's default
                                # minimum, so the cards stay on one row in
                                # the half-width column on most screens.
                                with gr.Row():
                                    for label, value in backtest_cards(metrics):
                                        with gr.Column(
                                            variant="panel",
                                            min_width=BACKTEST_CARD_MIN_WIDTH,
                                            elem_classes=["backtest-card", card_class],
                                        ):
                                            gr.Markdown(f"{label}\n\n{value}")
                            gr.Markdown(
                                backtest_metrics_note_markdown(data.backtest_metadata)
                            )
                        with gr.Column(scale=1, min_width=HALF_COLUMN_MIN_WIDTH):
                            gr.HTML(
                                diagram_html(BACKTEST_DIAGRAM_FILE, BACKTEST_DIAGRAM_ALT)
                            )
                else:
                    gr.Markdown(
                        f"**Back test results unavailable.** {data.backtest_metadata_error}"
                    )
                if data.backtest_daily is not None:
                    backtest_plot(data.backtest_daily)
                elif data.backtest_published:
                    gr.Markdown(
                        f"**Back test plot unavailable.** {data.backtest_daily_error}"
                    )

                latest_heading = "## Latest Optimization"
                if data.metadata is not None:
                    latest_heading += os.linesep + self.price_history_markdown(
                        data.metadata
                    )
                gr.Markdown(latest_heading)
                consistency_md = self.portfolio_consistency_markdown(data)
                if consistency_md:
                    gr.Markdown(consistency_md)

                with gr.Row():
                    if data.plot_data is not None:
                        gr.Plot(
                            portfolio_optimization_figure(
                                data.plot_data, data.metadata
                            )
                        )
                    else:
                        gr.Markdown(
                            f"**Portfolio plot unavailable.** {data.plot_data_error}"
                        )
                # The random portfolio caption must accompany the plot; it is
                # normally in the assumptions accordion, whose optimization
                # part needs the metadata, so it goes here when the metadata
                # did not load.
                caption_md = standalone_random_sampling_markdown(
                    data.plot_data is not None, data.metadata
                )
                if caption_md:
                    gr.Markdown(caption_md)

                with gr.Row():
                    if data.metadata is not None:
                        with gr.Column():
                            # Normally under the Max Sharpe Portfolio heading,
                            # which dates without a back test do not have.
                            constraints_md = constraints_markdown(constraints)
                            if constraints_md and data.backtest_metadata is None:
                                gr.Markdown(constraints_md)
                            gr.Markdown("## Latest Optimization Weights")
                            weights_df = portfolio_weights_df(data.metadata)
                            # Read-only results. A plain row count (not
                            # Gradio's default tuple) avoids a deprecation
                            # warning and is the form Gradio 6 expects.
                            gr.DataFrame(
                                value=weights_df,
                                row_count=len(weights_df),
                                interactive=False,
                            )
                    else:
                        gr.Markdown(
                            f"**Portfolio weights unavailable.** {data.metadata_error}"
                        )

                # Collapsed like the Timeseries Analysis accordion, and styled
                # the same way (bold label via the methods-accordion class).
                # It includes the contract's wording on the random portfolios
                # (the near-frontier share only for v32+ dates) when the plot
                # is shown, and the back test's assumptions for v36+ dates.
                # The investment-advice disclaimer is not repeated here; it
                # is shown once, at the bottom of the page.
                assumptions = []
                if data.metadata is not None:
                    assumptions.append(
                        self.optimization_assumptions_markdown(
                            data.metadata,
                            show_random_sampling=data.plot_data is not None,
                        )
                    )
                if data.backtest_metadata is not None:
                    assumptions.append(
                        backtest_assumptions_markdown(
                            data.backtest_metadata, data.forecasts_metadata
                        )
                    )
                if assumptions:
                    with gr.Accordion(
                        "Portfolio optimization, random sampling, and back testing "
                        "assumptions...",
                        open=False,
                        elem_classes=["methods-accordion"],
                    ):
                        # A blank line ends a bullet list before the next part.
                        gr.Markdown((os.linesep * 2).join(assumptions))

            gr.Markdown("---")

            gr.Markdown("# Timeseries Analysis")
            # Empty unless the forecasts cannot be loaded. The date is not
            # repeated here; the date dropdown at the top shows it.
            timeseries_status_md = gr.Markdown("")
            # A row with the ticker and the accuracy table (left half) beside
            # the rolling estimation diagram (right half); then a row with the
            # ARIMA and ARIMAX summary panels, half each; then the plot on its
            # own full-width row; then the full-width accordion explaining how to
            # read the metrics and how the forecasts are made. On narrow
            # screens the diagram moves below the metrics.
            with gr.Row(equal_height=False):
                with gr.Column(scale=1, min_width=HALF_COLUMN_MIN_WIDTH):
                    ticker_dropdown = gr.Dropdown(
                        choices=[],
                        value=None,
                        label="Ticker",
                        visible=False,
                    )
                    metrics_md = gr.Markdown("", elem_classes=["metrics-table"])

                # Shown only when the date has forecasts, like the methods
                # accordion below.
                with gr.Column(
                    scale=1, min_width=HALF_COLUMN_MIN_WIDTH, visible=False
                ) as forecast_diagram_column:
                    gr.HTML(diagram_html(FORECAST_DIAGRAM_FILE, FORECAST_DIAGRAM_ALT))

            # The two summary panels side by side, each half the page width:
            # ARIMA vs. naive on the left, ARIMAX vs. naive and ARIMA
            # (contract v55) on the right. Each is hidden when it has nothing
            # to show (no metrics for this date or ticker, or no ARIMAX
            # before v55), so no empty gray panel appears; the other panel
            # then takes the row. On narrow screens the right one moves below.
            with gr.Row(equal_height=True):
                with gr.Column(
                    scale=1,
                    min_width=HALF_COLUMN_MIN_WIDTH,
                    variant="panel",
                    visible=False,
                ) as summary_panel:
                    metrics_summary_md = gr.Markdown("")
                with gr.Column(
                    scale=1,
                    min_width=HALF_COLUMN_MIN_WIDTH,
                    variant="panel",
                    visible=False,
                ) as arimax_panel:
                    arimax_summary_md = gr.Markdown("")

            @gr.render(
                inputs=[date_dropdown, marker_state, ticker_dropdown],
                triggers=[date_dropdown.change, ticker_dropdown.change],
            )
            def render_timeseries_plot(date, markers, ticker):
                data = self.selected_data(date, markers)
                if data is None or data.forecasts is None:
                    return
                ticker = self.resolve_ticker(data.forecasts, ticker)
                self.timeseries_plot(data.forecasts, ticker)

            # The metrics and methods text is collapsed by default, like the
            # portfolio assumptions accordion.
            with gr.Accordion(
                "Reading the accuracy metrics, walk-forward ARIMA and ARIMAX, naive "
                "forecasting, and out-of-sample evaluation...",
                open=False,
                visible=False,
                elem_classes=["methods-accordion"],
            ) as methods_accordion:
                timeseries_intro_md = gr.Markdown("")

            # Since contract v53 the backend runs on a schedule, once per
            # trading day after the close, but a run can fail or be missed.
            gr.Markdown(
                f"Data format: interface contract v{CONTRACT_VERSION}. "
                "Data is normally updated each trading evening, but an update can be "
                "missed, so check the \"Data as of\" date at the top of the page."
            )

            gr.Markdown(DISCLAIMER_MD)

            def on_load():
                markers, error = self.list_dates()
                choices = [(date_label(date), date) for date in markers]
                newest = next(iter(markers), None)
                message = f"**No data to show.** {error}" if error else ""
                return gr.update(choices=choices, value=newest), markers, message

            def on_date_change(date, markers, ticker):
                data = self.selected_data(date, markers)
                hidden_tickers = gr.update(choices=[], value=None, visible=False)
                # The methods accordion and the rolling estimation diagram
                # are shown only when the date has forecasts.
                hidden_methods = gr.update(visible=False)
                if data is None:
                    return "", hidden_tickers, "", "", hidden_methods, hidden_methods
                warning_md = self.date_warning_markdown(data)
                if data.forecasts is None:
                    # Shown under the heading, not in the collapsed accordion.
                    return (
                        warning_md,
                        hidden_tickers,
                        f"**Forecasts unavailable.** {data.forecasts_error}",
                        "",
                        hidden_methods,
                        hidden_methods,
                    )
                tickers = forecast_tickers(data.forecasts.columns)
                return (
                    warning_md,
                    gr.update(
                        choices=tickers,
                        value=self.resolve_ticker(data.forecasts, ticker),
                        visible=True,
                    ),
                    "",
                    self.timeseries_intro_markdown(
                        data.forecasts, data.forecasts_metadata, data.ticker_names
                    ),
                    gr.update(visible=True),
                    gr.update(visible=True),
                )

            def on_ticker_text(date, markers, ticker):
                data = self.selected_data(date, markers)
                hidden = gr.update(visible=False)
                if data is None or data.forecasts is None:
                    return "", "", hidden, "", hidden
                ticker = self.resolve_ticker(data.forecasts, ticker)
                table_md, summary_md = self.forecast_metrics_markdown(
                    data.forecasts_metadata, data.forecasts_metadata_error, ticker
                )
                ticker_metrics = (
                    data.forecasts_metadata.metrics_for(ticker)
                    if data.forecasts_metadata is not None
                    else None
                )
                arimax_md = arimax_summary_markdown(ticker_metrics)
                return (
                    table_md,
                    summary_md,
                    gr.update(visible=bool(summary_md)),
                    arimax_md,
                    gr.update(visible=bool(arimax_md)),
                )

            app.load(
                on_load,
                outputs=[date_dropdown, marker_state, listing_md],
            )
            date_dropdown.change(
                on_date_change,
                inputs=[date_dropdown, marker_state, ticker_dropdown],
                outputs=[
                    date_warning_md,
                    ticker_dropdown,
                    timeseries_status_md,
                    timeseries_intro_md,
                    methods_accordion,
                    forecast_diagram_column,
                ],
            )
            gr.on(
                triggers=[date_dropdown.change, ticker_dropdown.change],
                fn=on_ticker_text,
                inputs=[date_dropdown, marker_state, ticker_dropdown],
                outputs=[
                    metrics_md,
                    metrics_summary_md,
                    summary_panel,
                    arimax_summary_md,
                    arimax_panel,
                ],
            )

        # The default theme, with its bundled Source Sans Pro replaced by IBM
        # Plex Sans, also bundled with Gradio: in the old font, some bold
        # capital A's looked smaller than the letters around them. The custom
        # CSS above uses weight 700, so that weight is loaded too.
        theme = gr.themes.Default(
            font=(
                gr.themes.LocalFont("IBM Plex Sans", weights=(400, 600, 700)),
                "ui-sans-serif",
                "system-ui",
                "sans-serif",
            )
        )
        app.launch(css=css, theme=theme)


if __name__ == "__main__":
    fsf = FSFinance()
    fsf.run()
