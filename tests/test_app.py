"""
Tests for the text helpers in app.py that describe how the forecasts are
made and scored and how ARIMA compared with the naive forecast, for the
date conversion and data behind the time series plot, for the portfolio weights
table, for the portfolio optimization plot (capital allocation line
clipping, NaN frontier points, legend placement, labels, and the maximum
return marker), for the text and tables built from the contract v32
portfolio sections (assets, constraints, random portfolios), and for the
back test's cards, plot data, and assumptions. No Gradio app is built, and
nothing under input/ or the network is touched.
"""

import os
import urllib.parse
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg

from app import (
    PORTFOLIO_PLOT_SUBTITLE,
    PORTFOLIO_PLOT_TITLE,
    RANDOM_PORTFOLIOS_CAPTION,
    capital_allocation_line,
    metrics_windows_text,
    date_label,
    noon_timestamps,
    order_selection_text,
    portfolio_optimization_figure,
    portfolio_plot_subtitle,
    portfolio_weights_df,
    problem_types_markdown,
    risk_free_rate_markdown,
    training_window_text,
)
from app import (
    assets_caption_markdown,
    assets_column_widths,
    assets_df,
    constraints_markdown,
    FSFinance,
    near_frontier_sentence,
    random_portfolios_details_markdown,
    random_sampling_markdown,
    standalone_random_sampling_markdown,
)
from app import (
    APP_TITLE,
    APP_TITLE_MD,
    DOCS_LINKS_MD,
    STATIC_FOLDER,
    MAX_CACHED_DATES,
    computed_at_label,
    date_computed_markdown,
    BACKTEST_COLORS,
    BACKTEST_DIAGRAM_ALT,
    BACKTEST_DIAGRAM_FILE,
    DIAGRAM_BORDER_COLOR,
    FORECAST_DIAGRAM_ALT,
    FORECAST_DIAGRAM_FILE,
    diagram_html,
    static_file_url,
    BACKTEST_UNPUBLISHED,
    BACKTEST_VALUE_COLUMN,
    DISCLAIMER_MD,
    DateData,
    backtest_assumptions_markdown,
    backtest_card_rows,
    backtest_cards,
    backtest_growth_df,
    backtest_heading_markdown,
    backtest_metrics_note_markdown,
    backtest_plot,
    forecasts_period_markdown,
    signed_percent,
)
from app import (
    FORECAST_SKILL_UNPUBLISHED,
    arimax_model_label,
    arimax_model_name,
    arimax_models_markdown,
    arimax_series_name,
    forecast_skill_markdown,
    regressors_text,
    symbol_label,
)
from data_loading import (
    ArimaxMetrics,
    Comparison,
    ExogenousVariable,
    ModelMetrics,
    TickerMetrics,
    BACKTEST_EQUAL_WEIGHT_WEALTH,
    BACKTEST_MAX_SHARPE_WEALTH,
    BacktestMetadata,
    BacktestMetrics,
    FinalOptimization,
    MaxReturnPortfolio,
    PortfolioConstraints,
    PortfolioPoint,
    RandomPortfolioStats,
    XYData,
    forecast_skill_rows,
)

RISK_FREE_RATE = 4.04
SHARPE_RATIO = 2.44
MAX_SHARPE_X = 12.44
MAX_SHARPE_Y = RISK_FREE_RATE + SHARPE_RATIO * MAX_SHARPE_X


def plot_data(cal_end_x, frontier_xs=None):
    """
    Build synthetic plot data. The capital allocation line runs from 0 to
    cal_end_x: MAX_SHARPE_X for a v31 file, further for an older file whose
    line overshoots the max Sharpe ratio point.
    """
    cal_xs = np.linspace(0.0, cal_end_x, 100)
    if frontier_xs is None:
        frontier_xs = np.linspace(7.0, cal_end_x, 20)
    frontier_xs = np.asarray(frontier_xs, dtype=float)
    return {
        "efficient_frontier": XYData(
            xs=frontier_xs, ys=np.linspace(12.0, 40.0, frontier_xs.size)
        ),
        "tangency_line": XYData(xs=cal_xs, ys=RISK_FREE_RATE + SHARPE_RATIO * cal_xs),
        "simulated_portfolios": XYData(
            xs=np.array([9.0, 11.0, 14.0]), ys=np.array([15.0, 20.0, 25.0])
        ),
        "max_sharpe_ratio": XYData(
            xs=np.array([MAX_SHARPE_X]), ys=np.array([MAX_SHARPE_Y])
        ),
        "min_var_portfolio": XYData(xs=np.array([7.0]), ys=np.array([12.0])),
    }


METADATA = SimpleNamespace(risk_free_rate=RISK_FREE_RATE, periods_per_year=252)


def title_text(ax):
    """Return the title annotation drawn above the subtitle."""
    matches = [text for text in ax.texts if text.get_text() == PORTFOLIO_PLOT_TITLE]
    assert len(matches) == 1
    return matches[0]


def line_by_label(ax, prefix):
    """Return the plotted line whose legend label starts with prefix."""
    matches = [line for line in ax.lines if line.get_label().startswith(prefix)]
    assert len(matches) == 1
    return matches[0]


@pytest.mark.parametrize("cal_end_x", [MAX_SHARPE_X, 30.0], ids=["v31", "pre_v31"])
def test_capital_allocation_line_ends_at_max_sharpe_point(cal_end_x):
    data = plot_data(cal_end_x)
    cal = capital_allocation_line(data["tangency_line"], data["max_sharpe_ratio"])
    # Starts at (0, risk-free rate), stops exactly at the max Sharpe point.
    assert cal.xs[0] == 0.0 and cal.ys[0] == pytest.approx(RISK_FREE_RATE)
    assert cal.xs[-1] == MAX_SHARPE_X and cal.ys[-1] == MAX_SHARPE_Y
    assert np.all(cal.xs <= MAX_SHARPE_X)
    # No duplicate end point and no point added beyond the file's own.
    assert np.all(np.diff(cal.xs) > 0)
    assert cal.xs.size <= data["tangency_line"].xs.size


def test_capital_allocation_line_treats_near_end_as_end():
    # A last point a hair past the max Sharpe risk (floating-point noise) is
    # replaced by the exact max Sharpe point, not kept beside it.
    xs = np.array([0.0, 6.0, MAX_SHARPE_X * (1 + 1e-12)])
    line = XYData(xs=xs, ys=RISK_FREE_RATE + SHARPE_RATIO * xs)
    point = XYData(xs=np.array([MAX_SHARPE_X]), ys=np.array([MAX_SHARPE_Y]))
    cal = capital_allocation_line(line, point)
    assert list(cal.xs) == [0.0, 6.0, MAX_SHARPE_X]
    assert cal.ys[-1] == MAX_SHARPE_Y


@pytest.mark.parametrize("cal_end_x", [MAX_SHARPE_X, 30.0], ids=["v31", "pre_v31"])
def test_plot_draws_clipped_capital_allocation_line(cal_end_x):
    fig = portfolio_optimization_figure(plot_data(cal_end_x), METADATA)
    ax = fig.axes[0]
    line = line_by_label(ax, "Capital allocation line")
    assert line.get_label() == "Capital allocation line (risk-free rate 4.04%)"
    assert line.get_xdata()[-1] == MAX_SHARPE_X
    assert line.get_ydata()[-1] == MAX_SHARPE_Y
    assert max(line.get_xdata()) <= MAX_SHARPE_X


def test_plot_limits_leave_no_room_for_old_line():
    # The pre-v31 line would reach 4.04 + 2.44 * 30 = 77.2% return; the
    # highest plotted point after clipping is the frontier's 40%.
    fig = portfolio_optimization_figure(plot_data(30.0), METADATA)
    ax = fig.axes[0]
    assert ax.get_ylim()[1] < 45.0
    assert ax.get_xlim()[1] < 32.0
    assert ax.get_xlim()[0] <= 0.0


def test_plot_breaks_frontier_at_nan():
    frontier_xs = [7.0, 8.0, np.nan, 10.0, 11.0, np.nan]
    fig = portfolio_optimization_figure(
        plot_data(MAX_SHARPE_X, frontier_xs), METADATA
    )
    ax = fig.axes[0]
    xdata = np.asarray(line_by_label(ax, "Efficient frontier").get_xdata(), dtype=float)
    # NaN stays in the line, which matplotlib draws as a break.
    assert list(np.isnan(xdata)) == [False, False, True, False, False, True]
    assert all(np.isfinite(ax.get_xlim())) and all(np.isfinite(ax.get_ylim()))


def test_plot_legend_outside_axes_and_not_clipped():
    fig = portfolio_optimization_figure(plot_data(30.0), METADATA)
    # Gradio saves the figure without tight bounding boxes, so check the
    # layout as drawn in a plain render.
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    ax = fig.axes[0]
    axes_box = ax.get_window_extent(renderer)
    legend_box = ax.get_legend().get_window_extent(renderer)
    figure_box = fig.bbox
    # Right of the axes, not over the data.
    assert legend_box.x0 >= axes_box.x1
    # Inside the saved image.
    assert legend_box.x1 <= figure_box.x1
    assert legend_box.y0 >= figure_box.y0 and legend_box.y1 <= figure_box.y1
    title_box = title_text(ax).get_window_extent(renderer)
    subtitle_box = ax._left_title.get_window_extent(renderer)
    for box in (
        title_box,
        subtitle_box,
        ax.xaxis.label.get_window_extent(renderer),
        ax.yaxis.label.get_window_extent(renderer),
    ):
        assert box.x0 >= figure_box.x0 and box.x1 <= figure_box.x1
        assert box.y0 >= figure_box.y0 and box.y1 <= figure_box.y1


def test_plot_area_square_and_titles_aligned_with_y_axis():
    fig = portfolio_optimization_figure(plot_data(30.0), METADATA)
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    ax = fig.axes[0]
    axes_box = ax.get_window_extent(renderer)
    # Square plot area (to within a pixel of rounding).
    assert axes_box.width == pytest.approx(axes_box.height, abs=1.0)
    # Title and subtitle start at the y-axis, title above the subtitle.
    title_box = title_text(ax).get_window_extent(renderer)
    subtitle_box = ax._left_title.get_window_extent(renderer)
    assert title_box.x0 == pytest.approx(axes_box.x0, abs=2.0)
    assert subtitle_box.x0 == pytest.approx(axes_box.x0, abs=2.0)
    assert title_box.y0 >= subtitle_box.y1
    assert subtitle_box.y0 >= axes_box.y1


def test_plot_titles_axes_and_legend_labels():
    fig = portfolio_optimization_figure(plot_data(MAX_SHARPE_X), METADATA)
    ax = fig.axes[0]
    assert title_text(ax).get_text() == "Mean–Variance Portfolio Optimization"
    # Two lines, split at the semicolon; no data date on the figure.
    assert ax.get_title(loc="left") == (
        "Expected returns and volatility estimated from daily simple returns;\n"
        "annualized using 252 trading days."
    )
    assert "Data as of" not in ax.get_title(loc="left")
    assert ax.get_xlabel() == "Annualized Volatility (σ, %)"
    assert ax.get_ylabel() == "Annualized Arithmetic Expected Return (%)"
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels == [
        "Efficient frontier",
        "Capital allocation line (risk-free rate 4.04%)",
        "Random portfolios",
        "Max Sharpe ratio portfolio",
        "Minimum variance portfolio",
    ]


def test_plot_legend_keys_opaque_but_points_keep_transparency():
    fig = portfolio_optimization_figure(plot_data(MAX_SHARPE_X), METADATA)
    ax = fig.axes[0]
    legend = ax.get_legend()
    labels = [text.get_text() for text in legend.get_texts()]
    key = legend.legend_handles[labels.index("Random portfolios")]
    assert key.get_alpha() == 1.0
    cloud = [c for c in ax.collections if c.get_label() == "Random portfolios"]
    assert len(cloud) == 1 and cloud[0].get_alpha() == pytest.approx(0.1)


def test_plot_without_metadata():
    # Fail soft: plot still drawn, with the fallback subtitle.
    fig = portfolio_optimization_figure(plot_data(MAX_SHARPE_X), None)
    ax = fig.axes[0]
    assert ax.get_title(loc="left") == PORTFOLIO_PLOT_SUBTITLE
    assert line_by_label(ax, "Capital allocation line").get_label() == (
        "Capital allocation line"
    )


def test_portfolio_plot_subtitle():
    assert portfolio_plot_subtitle(None) == (
        "Expected returns and volatility estimated from daily simple returns;\n"
        "annualized using 252 trading days."
    )
    assert portfolio_plot_subtitle(260).endswith("annualized using 260 trading days.")


def test_random_portfolios_caption_has_no_disclaimer():
    assert RANDOM_PORTFOLIOS_CAPTION == (
        "Random portfolios are sampled from the same constraints as the optimizer "
        "to illustrate the feasible region; they are not evidence that the frontier "
        "is correct."
    )
    assert "investment" not in RANDOM_PORTFOLIOS_CAPTION.lower()


def test_portfolio_weights_df_both_portfolios():
    metadata = SimpleNamespace(
        weights={"FXE": 3.1e-14, "QQQ": 60.00000000000006, "XLE": 39.99999999999994},
        min_var_weights={"FXE": 39.99999999999998, "QQQ": 1.2e-15, "XLE": 60.0},
        max_return=None,
    )
    df = portfolio_weights_df(metadata)
    assert list(df.columns) == [
        "Ticker",
        "Max Sharpe (NLP) Weight",
        "Min Variance (QP) Weight",
    ]
    # Sorted by max Sharpe weight, then minimum variance weight; noise shown as 0.
    assert df.values.tolist() == [
        ["QQQ", "60.00%", "0.00%"],
        ["XLE", "40.00%", "60.00%"],
        ["FXE", "0.00%", "40.00%"],
    ]


def test_portfolio_weights_df_before_v28():
    # No minimum variance weights: no column for them.
    metadata = SimpleNamespace(
        weights={"QQQ": 60.0, "XLE": 40.0}, min_var_weights=None, max_return=None
    )
    df = portfolio_weights_df(metadata)
    assert list(df.columns) == ["Ticker", "Max Sharpe (NLP) Weight"]
    assert df.values.tolist() == [["QQQ", "60.00%"], ["XLE", "40.00%"]]


def test_portfolio_weights_df_ticker_in_one_portfolio_only():
    metadata = SimpleNamespace(
        weights={"QQQ": 100.0},
        min_var_weights={"QQQ": 70.0, "GLD": 30.0},
        max_return=None,
    )
    df = portfolio_weights_df(metadata)
    assert df.values.tolist() == [
        ["QQQ", "100.00%", "70.00%"],
        ["GLD", "n/a", "30.00%"],
    ]


def test_noon_timestamps_keep_calendar_date():
    # Closes as load_forecasts() gives them (midnight), plus one with a
    # time of day, out of order and with a non-default index.
    # All in one format: pandas infers the format from the first string.
    dates = pd.Series(
        pd.to_datetime(["2026-10-09 00:00", "2026-10-08 17:00", "2026-10-12 00:00"]),
        index=[5, 3, 9],
    )
    result = noon_timestamps(dates)
    assert list(result) == list(
        pd.to_datetime(["2026-10-09 12:00", "2026-10-08 12:00", "2026-10-12 12:00"])
    )
    assert list(result.index) == [5, 3, 9]


def test_noon_timestamps_raise_no_warnings():
    # Adding a pd.Timedelta here raised a NumPy DeprecationWarning (generic
    # timedelta unit) that a future NumPy will turn into an error.
    dates = pd.Series(pd.to_datetime(["2026-10-08", "2026-10-09"]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        noon_timestamps(dates)


def test_training_window_text_fills_closes():
    # Closes = training_window_returns + 1, whatever the backend setting.
    assert training_window_text(251) == (
        "a window of the most recent closes before that day (252 trading days)"
    )
    assert training_window_text(20) == (
        "a window of the most recent closes before that day (21 trading days)"
    )


def test_training_window_text_without_metadata():
    # Before contract v21: no metadata, so the parenthesis is left out.
    assert training_window_text(None) == (
        "a window of the most recent closes before that day"
    )


def test_metrics_windows_text():
    # Contract v52 wording, with about a year of scored days.
    assert metrics_windows_text(251, 250) == (
        "ARIMA training windows are 252 trading days in length. These metrics "
        "come from one period of 250 trading days, so treat them as indicative. "
        "Consecutive forecasts are not independent, so the effective sample is "
        "smaller than the number of days."
    )


def test_metrics_windows_text_other_settings():
    # Older dates: 20 returns (21 closes) of training and 20 or 60 scored days.
    text = metrics_windows_text(20, 20)
    assert text.startswith("ARIMA training windows are 21 trading days in length.")
    assert "one period of 20 trading days" in text
    assert "one period of 60 trading days" in metrics_windows_text(251, 60)
    assert "modest" not in text


def year_of_forecasts(scored_days=250):
    """
    Build forecasts shaped like a contract v52 all_forecasts.csv for one
    ticker: scored_days rows with an actual close, then the live forecast
    row, whose actual close is empty.
    """
    rows = scored_days + 1
    dates = pd.bdate_range("2025-11-03", periods=rows, name="pred_date")
    prices = np.linspace(100.0, 150.0, rows)
    actual = prices.copy()
    actual[-1] = np.nan
    return pd.DataFrame(
        {
            "GLD_arima": prices + 0.5,
            "GLD_arima_p": pd.array([1] * rows, dtype="Int64"),
            "GLD_arima_d": pd.array([1] * rows, dtype="Int64"),
            "GLD_arima_q": pd.array([0] * rows, dtype="Int64"),
            "GLD_naive": prices - 0.5,
            "GLD": actual,
        },
        index=dates,
    )


def test_long_df_keeps_every_scored_day():
    # Contract v52: the chart shows the whole year of scored days, not a
    # fixed number of recent rows. long_df uses nothing set by __init__
    # (which would create input/), so the app object is not initialized.
    app = object.__new__(FSFinance)
    forecasts = year_of_forecasts()
    df = app.long_df(forecasts, "GLD")
    counts = df["Series"].value_counts()
    assert counts["GLD (Actual)"] == 250  # no actual close on the live row
    assert counts["GLD (ARIMA forecast)"] == 251
    assert counts["GLD (Naive forecast)"] == 251
    assert df["Trading day"].nunique() == 251
    assert df["Trading day"].min() == date_label("2025-11-03")
    # A date before contract v54 has no ARIMAX series.
    assert "GLD (ARIMAX forecast)" not in counts


def forecasts_with_arimax():
    """
    Build three rows of v54 forecasts for one ticker. The second row's
    ARIMAX forecast and orders are empty (a missing regressor value), and
    the first row's ARIMAX order is (0, 0).
    """
    dates = pd.bdate_range("2026-10-07", periods=3, name="pred_date")
    return pd.DataFrame(
        {
            "GLD_arima": [300.0, 302.0, 301.0],
            "GLD_arima_p": pd.array([1, 1, 0], dtype="Int64"),
            "GLD_arima_d": pd.array([1, 1, 1], dtype="Int64"),
            "GLD_arima_q": pd.array([1, 0, 1], dtype="Int64"),
            "GLD_arimax": [300.5, np.nan, 301.4],
            "GLD_arimax_p": pd.array([0, pd.NA, 1], dtype="Int64"),
            "GLD_arimax_d": pd.array([1, pd.NA, 1], dtype="Int64"),
            "GLD_arimax_q": pd.array([0, pd.NA, 1], dtype="Int64"),
            "GLD_naive": [299.0, 301.0, 300.0],
            "GLD": [301.0, 300.0, np.nan],
        },
        index=dates,
    )


def test_long_df_adds_arimax_series_with_its_own_orders():
    app = object.__new__(FSFinance)
    df = app.long_df(forecasts_with_arimax(), "GLD")
    arimax = df[df["Series"] == "GLD (ARIMAX forecast)"]
    # The empty forecast is dropped, as for ARIMA.
    assert len(arimax) == 2
    assert arimax["Model"].tolist() == [
        "ARIMAX(0, 1, 0) on log prices (regression on daily log returns, no "
        "ARMA terms)",
        "ARIMAX(1, 1, 1) on log prices (fit with ARMA(1, 1) errors on daily log "
        "returns)",
    ]
    # ARIMA's tooltips use ARIMA's orders, not ARIMAX's.
    arima = df[df["Series"] == "GLD (ARIMA forecast)"]
    assert arima["Model"].iloc[0].startswith("ARIMA(1, 1, 1) on log prices")


def test_long_df_plots_only_the_selected_arimax_model():
    # Contract v58: another model's columns, by exact name.
    app = object.__new__(FSFinance)
    forecasts = forecasts_with_arimax()
    forecasts["GLD_arimax_vix"] = [310.0, 311.0, 312.0]
    forecasts["GLD_arimax_vix_p"] = pd.array([1, 1, 1], dtype="Int64")
    forecasts["GLD_arimax_vix_d"] = pd.array([1, 1, 1], dtype="Int64")
    forecasts["GLD_arimax_vix_q"] = pd.array([1, 1, 1], dtype="Int64")
    df = app.long_df(forecasts, "GLD", "arimax_vix", "GLD (ARIMAX forecast, I:VIX)")
    series = set(df["Series"])
    assert "GLD (ARIMAX forecast, I:VIX)" in series
    # The S&P 500 model is not plotted, and no column is called "Actual"
    # by mistake.
    assert "GLD (ARIMAX forecast)" not in series
    assert series == {
        "GLD (Actual)",
        "GLD (ARIMA forecast)",
        "GLD (ARIMAX forecast, I:VIX)",
        "GLD (Naive forecast)",
    }
    vix = df[df["Series"] == "GLD (ARIMAX forecast, I:VIX)"]
    assert len(vix) == 3
    assert vix["Model"].iloc[0].startswith("ARIMAX(1, 1, 1) on log prices")


def test_friendly_col_name_tells_arimax_from_arima():
    app = object.__new__(FSFinance)
    assert app.friendly_col_name("GLD_arima") == "GLD (ARIMA forecast)"
    assert app.friendly_col_name("GLD_arimax") == "GLD (ARIMAX forecast)"
    assert app.friendly_col_name("GLD") == "GLD (Actual)"


def test_arimax_model_label_without_orders():
    assert arimax_model_label(pd.NA, pd.NA, pd.NA) == (
        "ARIMAX forecast (model orders not published for this date)"
    )


def spx(lag=1, transform="log_return", symbol="I:SPX"):
    """Build one ARIMAX regressor as the metadata describes it."""
    return ExogenousVariable(
        symbol=symbol, source="massive", transform=transform, lag_sessions=lag
    )


def test_regressors_text_reads_every_field():
    assert regressors_text([spx()]) == "the previous trading day's log return of I:SPX"
    assert regressors_text([spx(lag=2, symbol="I:NDX")]) == (
        "the log return of I:NDX from 2 trading days earlier"
    )
    assert regressors_text([spx(), spx(symbol="I:VIX", transform="level")]) == (
        "the previous trading day's log return of I:SPX and the previous "
        "trading day's level of I:VIX"
    )


def arimax_forecasts_metadata(models=None, target_trading_days=250):
    """Stand-in for ForecastsMetadata with only what the ARIMAX text reads."""
    return SimpleNamespace(
        arimax_models=models or {},
        target_trading_days=target_trading_days,
    )


def v58_models():
    """The three v58 ARIMAX models, one exogenous variable each."""
    return {
        "arimax": [spx()],
        "arimax_vix": [spx(symbol="I:VIX", transform="log_level")],
        "arimax_yield3m": [spx(lag=2, symbol="yield_3_month", transform="difference")],
    }


def test_arimax_models_lists_each_model_and_says_what_to_expect():
    text = arimax_models_markdown(arimax_forecasts_metadata(v58_models()))
    assert text.startswith("### ARIMAX models")
    assert "- **I:SPX:** the previous trading day's log return of I:SPX." in text
    assert "- **I:VIX:** the previous trading day's log level of I:VIX." in text
    assert (
        "- **yield_3_month:** the difference of yield_3_month from 2 trading days "
        "earlier."
    ) in text
    assert "do not show that one model is better" in text
    assert "exactly the same days" in text
    # Nothing hard-coded about the regressors, and no second disclaimer.
    assert "S&P" not in text
    assert DISCLAIMER_MD not in text
    assert "investment advice" not in text.lower()


SPX_NAMES = {"I:SPX": "Standard & Poor's 500 (indices)"}


def test_symbol_label_adds_the_name_when_known():
    assert symbol_label("I:SPX", SPX_NAMES) == "I:SPX (Standard & Poor's 500 (indices))"
    assert symbol_label("I:NDX", SPX_NAMES) == "I:NDX"
    assert symbol_label("I:SPX", None) == "I:SPX"


def test_regressors_text_names_each_regressor_it_can():
    assert regressors_text([spx(), spx(symbol="I:VIX")], SPX_NAMES) == (
        "the previous trading day's log return of I:SPX (Standard & Poor's 500 "
        "(indices)) and the previous trading day's log return of I:VIX"
    )


def test_arimax_models_names_the_regressor_from_ticker_names():
    text = arimax_models_markdown(
        arimax_forecasts_metadata({"arimax": [spx()]}), SPX_NAMES
    )
    assert (
        "- **I:SPX (Standard & Poor's 500 (indices)):** the previous trading day's "
        "log return of I:SPX (Standard & Poor's 500 (indices))."
    ) in text


def test_arimax_models_absent_before_v55():
    assert arimax_models_markdown(arimax_forecasts_metadata()) == ""
    assert arimax_models_markdown(None) == ""
    # A model whose regressors could not be read is not listed.
    assert arimax_models_markdown(arimax_forecasts_metadata({"arimax": []})) == ""


def test_arimax_model_name_and_series_name():
    assert arimax_model_name([spx()], SPX_NAMES) == (
        "I:SPX (Standard & Poor's 500 (indices))"
    )
    assert arimax_model_name([]) == "ARIMAX"
    assert arimax_series_name("GLD", [spx(symbol="I:VIX")]) == (
        "GLD (ARIMAX forecast, I:VIX)"
    )
    assert arimax_series_name("GLD", []) == "GLD (ARIMAX forecast)"


def ticker_metrics(arimax_models=None):
    """Build a ticker's metrics, optionally with ARIMAX model blocks."""
    return TickerMetrics(
        n_evaluated=250,
        evaluation_start_date="2025-11-04",
        evaluation_end_date="2026-10-30",
        arima=ModelMetrics(rmse=1.52, mae=1.21, mape=1.32),
        naive=ModelMetrics(rmse=1.58, mae=1.25, mape=1.37),
        relative_mae=0.968,
        skill=0.032,
        arimax_models=arimax_models or {},
    )


def vix_metrics(n_evaluated=248):
    """An ARIMAX block (v58 `arimax_vix`) with its own scored days."""
    return ArimaxMetrics(
        metrics=ModelMetrics(
            rmse=1.53, mae=1.22, mape=1.33, directional_accuracy=0.54, n_directional=240
        ),
        n_evaluated=n_evaluated,
        vs_naive=Comparison(relative_mae=0.976, skill=0.024),
        vs_arima=Comparison(relative_mae=1.004, skill=-0.004),
    )


def metrics_metadata(arimax_models=None):
    """Stand-in for ForecastsMetadata with one ticker, for the table."""
    return SimpleNamespace(
        target_trading_days=250,
        metrics_for=lambda ticker: ticker_metrics(arimax_models),
    )


def test_forecast_metrics_table_adds_the_selected_arimax_model():
    app = object.__new__(FSFinance)
    text = app.forecast_metrics_markdown(
        metrics_metadata({"arimax_vix": vix_metrics()}),
        None,
        "GLD",
        "arimax_vix",
        "I:VIX",
    )
    assert "| | ARIMA | ARIMAX | Naive |" in text
    assert "| MAE ($/share) | 1.21 | 1.22 | 1.25 |" in text
    assert "| Directional accuracy | n/a | 54% (240 days) | — |" in text
    # The model's own days, said because they differ from ARIMA's.
    assert "ARIMAX is the model on I:VIX, scored on 248 of these days." in text


def test_forecast_metrics_table_without_arimax_metrics():
    app = object.__new__(FSFinance)
    # No block for the selected model (e.g. a date before v55 or v58).
    text = app.forecast_metrics_markdown(
        metrics_metadata(), None, "GLD", "arimax_vix", "I:VIX"
    )
    assert "| | ARIMA | Naive |" in text
    assert "ARIMAX" not in text
    same_days = app.forecast_metrics_markdown(
        metrics_metadata({"arimax": vix_metrics(250)}), None, "GLD", "arimax", "I:SPX"
    )
    assert same_days.endswith("ARIMAX is the model on I:SPX.")


def skill_table():
    """One ticker's rows of a v58 forecast_skill.csv, ARIMA first."""
    return pd.DataFrame(
        {
            "ticker": ["XBI"] * 4,
            "exogenous_variable": ["n/a", "I:SPX", "I:VIX", "yield_3_month"],
            "ar_p": pd.array([1, 0, 1, pd.NA], dtype="Int64"),
            "ma_q": pd.array([0, 0, 0, pd.NA], dtype="Int64"),
            "order_share": [0.62, 0.71, 0.55, np.nan],
            "relative_mae": [0.998, 1.004, 0.999, np.nan],
            "n_evaluated": pd.array([248] * 4, dtype="Int64"),
        }
    )


def test_forecast_skill_markdown_shows_every_model_as_published():
    rows = forecast_skill_rows(skill_table(), "xbi")
    text = forecast_skill_markdown(rows, "XBI", SPX_NAMES)
    assert text.startswith("### Forecast skill vs. naive")
    assert "| ARIMA | none | (1, 0) | 62% | 0.998 |" in text
    assert (
        "| ARIMAX | I:SPX (Standard & Poor's 500 (indices)) | (0, 0) | 71% | 1.004 |"
    ) in text
    assert "| ARIMAX | I:VIX | (1, 0) | 55% | 0.999 |" in text
    # Empty cells are shown as n/a, not computed.
    assert "| ARIMAX | yield_3_month | n/a | n/a | n/a |" in text
    # The contract's wording, with the rows' scored days.
    assert "over the same 248 trading days" in text
    assert "One period of 248 trading days cannot show that one model is better." in text
    assert "investment advice" not in text.lower()


def test_forecast_skill_markdown_without_rows_for_the_ticker():
    rows = forecast_skill_rows(skill_table(), "GLD")
    assert forecast_skill_markdown(rows, "GLD").endswith(
        "No forecast skill rows were published for GLD."
    )


def test_forecast_skill_unpublished_names_the_contract_version():
    assert "v58" in FORECAST_SKILL_UNPUBLISHED


def test_order_selection_text_with_tie_break():
    fm = SimpleNamespace(
        arima_order_selection="lowest BIC",
        arima_order_selection_tie_break="fewer parameters (p + q), then lower p",
    )
    assert order_selection_text(fm) == (
        "Orders are chosen by lowest BIC. "
        "Ties go to fewer parameters (p + q), then lower p."
    )


def test_order_selection_text_without_tie_break():
    fm = SimpleNamespace(
        arima_order_selection="lowest BIC", arima_order_selection_tie_break=None
    )
    assert order_selection_text(fm) == "Orders are chosen by lowest BIC."


def test_order_selection_text_absent():
    fm = SimpleNamespace(arima_order_selection=None, arima_order_selection_tie_break=None)
    assert order_selection_text(fm) == ""
    assert order_selection_text(None) == ""


# Contract v32 portfolio sections


def random_stats(share=0.0004, tolerance=1.0):
    """Random portfolio statistics like the contract's v32 example."""
    return RandomPortfolioStats(
        count=10000,
        max_annualized_return=32.2,
        mean_annualized_return=11.3,
        equal_weight_annualized_return=11.2,
        return_std=5.9,
        return_std_uniform_without_cap=6.4,
        near_frontier_tolerance=tolerance,
        near_frontier_share=share,
    )


MAX_RETURN = MaxReturnPortfolio(
    point=PortfolioPoint(annualized_return=50.0, risk=35.0),
    weights={"FXE": 1e-15, "QQQ": 60.0, "XLE": 39.99999999999998},
)
CAPPED = PortfolioConstraints(
    long_only=True, fully_invested=True, weight_cap=40.00000000000001
)
UNCAPPED = PortfolioConstraints(long_only=True, fully_invested=True, weight_cap=100.0)


def v32_namespace(**overrides):
    """Metadata with every v32 section, for the app's text helpers."""
    values = dict(
        weights={"FXE": 3.1e-14, "QQQ": 60.00000000000006, "XLE": 39.99999999999994},
        min_var_weights={"FXE": 39.99999999999998, "QQQ": 1.2e-15, "XLE": 60.0},
        max_return=MAX_RETURN,
        assets={
            "FXE": PortfolioPoint(annualized_return=-2.104, risk=7.4567),
            "XLE": PortfolioPoint(annualized_return=38.9, risk=19.4),
            "QQQ": PortfolioPoint(annualized_return=30.2, risk=18.0),
        },
        constraints=CAPPED,
        random_portfolios=random_stats(),
        risk_free_rate_source=None,
        risk_free_rate_series=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_portfolio_weights_df_with_max_return():
    df = portfolio_weights_df(v32_namespace())
    assert list(df.columns) == [
        "Ticker",
        "Max Sharpe (NLP) Weight",
        "Min Variance (QP) Weight",
        "Max Return (LP) Weight",
    ]
    # Noise (1e-15) shown as zero, and the cap's 39.99999999999998 rounded.
    assert df.values.tolist() == [
        ["QQQ", "60.00%", "0.00%", "60.00%"],
        ["XLE", "40.00%", "60.00%", "40.00%"],
        ["FXE", "0.00%", "40.00%", "0.00%"],
    ]


def test_problem_types_markdown_explains_shown_columns_only():
    text = problem_types_markdown(v32_namespace())
    assert text.startswith("- **Problem types in the weights table:** ")
    assert "\n" not in text
    for abbreviation in ("NLP is a nonlinear", "QP a quadratic", "LP a linear"):
        assert abbreviation in text
    # Dates before v28 (no minimum variance) and v32 (no maximum return)
    # do not show those columns, so their abbreviations are left out.
    older = problem_types_markdown(
        v32_namespace(min_var_weights=None, max_return=None)
    )
    assert "NLP is a nonlinear" in older
    assert "QP" not in older
    assert "LP a linear" not in older


def test_assumptions_explain_problem_types():
    metadata = v32_namespace(risk_free_rate=4.04, risk_free_rate_date="2026-10-23")
    assert problem_types_markdown(metadata) in assumptions_markdown(
        metadata, False
    ).splitlines()


def test_risk_free_rate_markdown_before_v57_names_dtb3():
    metadata = v32_namespace(risk_free_rate=4.04, risk_free_rate_date="2026-10-23")
    text = risk_free_rate_markdown(metadata)
    assert text.startswith("- **Risk-free rate:** 4.04% per year, ")
    assert "Treasury bill rate (FRED series DTB3) observed 2026-10-23." in text
    assert "v57 or later use the 3-month constant-maturity" in text
    assert "\n" not in text
    assert text in assumptions_markdown(metadata, False).splitlines()


def test_risk_free_rate_markdown_v57_names_the_massive_yield():
    metadata = v32_namespace(
        risk_free_rate=4.1,
        risk_free_rate_date="2026-12-10",
        risk_free_rate_source="massive",
        risk_free_rate_series="yield_3_month",
    )
    text = risk_free_rate_markdown(metadata)
    assert text.startswith("- **Risk-free rate:** 4.10% per year, ")
    assert "Massive.com series yield_3_month) observed 2026-12-10." in text
    assert "before interface contract v57 used the 3-month Treasury bill rate" in text
    assert "Treasury bill rate (FRED series DTB3) observed" not in text


def test_risk_free_rate_markdown_names_an_unknown_series_as_given():
    metadata = v32_namespace(
        risk_free_rate=4.1,
        risk_free_rate_date="2026-12-10",
        risk_free_rate_source="other",
        risk_free_rate_series="yield_6_month",
    )
    text = risk_free_rate_markdown(metadata)
    assert "(source other, series yield_6_month) observed 2026-12-10." in text
    assert "Massive.com" not in text


def test_assets_df_numeric_and_sorted_by_return():
    df = assets_df(v32_namespace())
    assert list(df.columns) == [
        "Ticker",
        "Annualized return (%)",
        "Annualized volatility (σ, %)",
    ]
    assert df.values.tolist() == [
        ["XLE", 38.9, 19.4],
        ["QQQ", 30.2, 18.0],
        ["FXE", -2.1, 7.46],
    ]
    # Numbers, not text, so the table sorts by value in the browser.
    assert pd.api.types.is_float_dtype(df["Annualized return (%)"])


def test_assets_df_absent_before_v32():
    assert assets_df(v32_namespace(assets=None)) is None


def test_assets_df_names_are_the_second_column():
    names = {
        "XLE": "Energy Select Sector SPDR Fund (Exchange-Traded Fund)",
        "QQQ": "Invesco QQQ Trust (Exchange-Traded Fund)",
        # FXE is left unnamed; I:SPX is an exogenous variable, not an asset.
        "I:SPX": "Standard & Poor's 500 (indices)",
    }
    df = assets_df(v32_namespace(), names)
    assert list(df.columns) == [
        "Ticker",
        "Name",
        "Annualized return (%)",
        "Annualized volatility (σ, %)",
    ]
    assert df.values.tolist() == [
        ["XLE", names["XLE"], 38.9, 19.4],
        ["QQQ", names["QQQ"], 30.2, 18.0],
        ["FXE", "", -2.1, 7.46],
    ]


def test_assets_column_widths():
    with_names = assets_df(v32_namespace(), {"XLE": "Energy"}).columns
    assert assets_column_widths(with_names) == ["10%", "50%", "20%", "20%"]
    # Without names, Gradio sizes the columns to their contents.
    assert assets_column_widths(assets_df(v32_namespace()).columns) is None


@pytest.mark.parametrize("names", [None, {}])
def test_assets_df_has_no_name_column_without_ticker_names(names):
    assert "Name" not in assets_df(v32_namespace(), names).columns


def test_date_data_incomplete_when_published_ticker_names_failed():
    assert date_data().complete()
    assert date_data(
        ticker_names={"XLE": "Energy"}, ticker_names_published=True
    ).complete()
    assert not date_data(
        ticker_names=None,
        ticker_names_error="`2026-10-30/ticker_names.yml` could not be downloaded.",
        ticker_names_published=True,
    ).complete()


def test_constraints_markdown():
    assert constraints_markdown(CAPPED) == (
        "**Constraints:** long-only (no short positions), fully invested (weights "
        "sum to 100%), at most 40.0% in any one ticker."
    )
    assert constraints_markdown(UNCAPPED).endswith("no binding per-ticker weight cap.")
    assert constraints_markdown(None) == ""


def test_assets_caption_depends_on_cap():
    capped = assets_caption_markdown(CAPPED)
    assert "With at most 40.0% allowed in any one ticker" in capped
    assert "not a feasible portfolio" in capped
    for constraints in (UNCAPPED, None):
        caption = assets_caption_markdown(constraints)
        assert "not a feasible portfolio" not in caption
        assert "for reference" in caption


def test_near_frontier_sentence_tiny_share():
    # 0.0004 is 0.04%, which would round to 0.0%.
    assert near_frontier_sentence(random_stats()) == (
        "Less than 0.1% of the 10,000 random portfolios lie within 1 percentage "
        "point of the efficient frontier. Uniform draws cluster around the "
        "equal-weight portfolio and rarely reach the corners of the constraint "
        "set, where the frontier's high-return portfolios are."
    )


def test_near_frontier_sentence_other_shares():
    assert near_frontier_sentence(random_stats(share=0.1234, tolerance=0.5)).startswith(
        "Only 12.3% of the 10,000 random portfolios lie within 0.5 percentage points"
    )
    assert near_frontier_sentence(random_stats(share=0.0)).startswith(
        "None of the 10,000 random portfolios"
    )
    assert near_frontier_sentence(None) == ""


def test_random_sampling_markdown_keeps_illustrative_caption():
    metadata = v32_namespace()
    lines = random_sampling_markdown(metadata).splitlines()
    assert lines[0] == "### Random portfolio sampling"
    assert lines[1].startswith(f"{RANDOM_PORTFOLIOS_CAPTION} Less than 0.1%")
    # Then, after a blank line, the details (formerly their own accordion).
    assert lines[2] == ""
    assert lines[3:] == random_portfolios_details_markdown(metadata).splitlines()
    # Before v32, or without metadata: only the illustrative caption.
    for metadata in (v32_namespace(random_portfolios=None), None):
        assert random_sampling_markdown(metadata).splitlines() == [
            "### Random portfolio sampling",
            RANDOM_PORTFOLIOS_CAPTION,
        ]


def test_standalone_caption_when_plot_has_no_metadata():
    # Contract v34: the caption must accompany the plot. Without metadata
    # there is no assumptions accordion, so it goes under the plot.
    assert standalone_random_sampling_markdown(True, None).splitlines() == [
        "### Random portfolio sampling",
        RANDOM_PORTFOLIOS_CAPTION,
    ]


def test_no_standalone_caption_otherwise():
    # With metadata the accordion holds it; without the plot there are no
    # random portfolios to describe.
    assert standalone_random_sampling_markdown(True, v32_namespace()) == ""
    assert standalone_random_sampling_markdown(False, None) == ""
    assert standalone_random_sampling_markdown(False, v32_namespace()) == ""


def assumptions_markdown(metadata, show_random_sampling):
    # The method uses nothing from the app object, so no FSFinance (which
    # would create input/) is built.
    return FSFinance.optimization_assumptions_markdown(
        None, metadata, show_random_sampling
    )


def test_assumptions_include_random_sampling_when_plot_shown():
    metadata = v32_namespace(risk_free_rate=4.04, risk_free_rate_date="2026-10-23")
    lines = assumptions_markdown(metadata, True).splitlines()
    heading = lines.index("### Random portfolio sampling")
    # A blank line separates it from the bullet list above, and it comes last.
    assert lines[heading - 1] == ""
    assert lines[heading - 2].startswith("- **")
    assert lines[heading + 1].startswith(RANDOM_PORTFOLIOS_CAPTION)
    assert lines[heading + 2] == ""
    assert lines[heading + 3].startswith("Returns are annualized (arithmetic)")
    assert lines[-1].startswith("- **Return spread:**")


def test_assumptions_without_plot_leave_out_random_sampling():
    metadata = v32_namespace(risk_free_rate=4.04, risk_free_rate_date="2026-10-23")
    text = assumptions_markdown(metadata, False)
    assert "Random portfolio sampling" not in text
    assert RANDOM_PORTFOLIOS_CAPTION not in text
    assert "**Count:**" not in text


def test_random_portfolios_details_markdown():
    text = random_portfolios_details_markdown(v32_namespace())
    assert "**Count:** 10,000 random portfolios" in text
    assert "32.20% among the random portfolios, vs. 50.00% for the maximum return" in text
    assert "11.30% for the random portfolios, vs. 11.20% for the equal-weight" in text
    assert "5.90 percentage points, vs. 6.40 expected" in text
    assert "annualized (arithmetic), in percent" in text
    assert "investment" not in text.lower()
    # Without the maximum return portfolio, no comparison is made.
    no_max = random_portfolios_details_markdown(v32_namespace(max_return=None))
    assert "maximum return portfolio" not in no_max
    assert random_portfolios_details_markdown(v32_namespace(random_portfolios=None)) == ""


def test_plot_marks_max_return_portfolio():
    metadata = SimpleNamespace(
        risk_free_rate=RISK_FREE_RATE, periods_per_year=252, max_return=MAX_RETURN
    )
    fig = portfolio_optimization_figure(plot_data(MAX_SHARPE_X), metadata)
    ax = fig.axes[0]
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels[-1] == "Maximum return portfolio"
    marker = [c for c in ax.collections if c.get_label() == "Maximum return portfolio"]
    assert len(marker) == 1
    assert marker[0].get_offsets().tolist() == [[35.0, 50.0]]
    # The axis limits include the marker, which lies beyond the other data.
    assert ax.get_xlim()[1] > 35.0 and ax.get_ylim()[1] > 50.0


def test_plot_without_max_return_portfolio():
    fig = portfolio_optimization_figure(plot_data(MAX_SHARPE_X), METADATA)
    labels = [text.get_text() for text in fig.axes[0].get_legend().get_texts()]
    assert "Maximum return portfolio" not in labels


def backtest_metadata(**overrides):
    """
    Build back test metadata shaped like a contract v46+ file: a back test of
    about a year, with distinctive, mutually consistent window lengths
    (trading_days / rebalance_interval_sessions = rebalance_count).
    """
    values = dict(
        initial_wealth_date="2025-11-03",
        start_date="2025-11-04",
        end_date="2026-10-30",
        trading_days=250,
        training_window_returns=252,
        rebalance_interval_sessions=25,
        rebalance_count=10,
        fallback_count=0,
        max_sharpe=BacktestMetrics(
            cagr=10.84, cumulative_return=47.3, max_drawdown=-19.6
        ),
        equal_weight=BacktestMetrics(
            cagr=-2.5, cumulative_return=-0.6, max_drawdown=-4.8
        ),
    )
    return BacktestMetadata(**{**values, **overrides})


def short_backtest_metadata(**overrides):
    """
    Build back test metadata shaped like a date folder written before
    contract v46, whose back test is as short as the forecast evaluation.
    """
    values = dict(
        initial_wealth_date="2026-08-04",
        start_date="2026-08-05",
        end_date="2026-10-30",
        trading_days=60,
        rebalance_interval_sessions=20,
        rebalance_count=3,
    )
    return backtest_metadata(**{**values, **overrides})


def backtest_daily():
    """Build a two-row wealth table indexed by date."""
    return pd.DataFrame(
        {
            BACKTEST_MAX_SHARPE_WEALTH: [1.0, 1.123456],
            BACKTEST_EQUAL_WEIGHT_WEALTH: [1.0, 0.9],
        },
        index=pd.to_datetime(["2026-10-29", "2026-10-30"]),
    )


def date_data(**overrides):
    """Build complete data for one date; the files' contents are placeholders."""
    values = dict(
        date="2026-10-30",
        metadata=object(),
        metadata_error=None,
        plot_data={},
        plot_data_error=None,
        forecasts=object(),
        forecasts_error=None,
        forecasts_metadata=None,
        forecasts_metadata_error=None,
        forecasts_metadata_published=False,
        backtest_daily=None,
        backtest_daily_error=BACKTEST_UNPUBLISHED,
        backtest_metadata=None,
        backtest_metadata_error=BACKTEST_UNPUBLISHED,
        backtest_published=False,
    )
    return DateData(**{**values, **overrides})


@pytest.mark.parametrize(
    "value, expected",
    [
        (10.84, "+10.8%"),
        (47.3, "+47.3%"),
        (-19.6, "−19.6%"),
        (0.0, "0.0%"),
        (-0.04, "0.0%"),
    ],
)
def test_signed_percent(value, expected):
    assert signed_percent(value) == expected


def test_price_history_bolds_only_its_label():
    metadata = SimpleNamespace(date_from="2025-10-29", date_to="2026-10-30")
    # The method uses nothing from the app object, so none is built.
    assert FSFinance.price_history_markdown(None, metadata) == (
        "**Price history:** daily adjusted closes from 2025-10-29 to 2026-10-30"
    )


def test_backtest_heading_has_dates_without_times():
    assert backtest_heading_markdown(backtest_metadata()) == (
        "## Historical Performance Back Test: 2025-11-03 to 2026-10-30"
    )


def test_backtest_heading_uses_each_dates_own_window():
    # An older (pre-v46) date has a short back test; its heading shows its
    # own dates, not those of a newer date or of the forecasts.
    assert backtest_heading_markdown(short_backtest_metadata()) == (
        "## Historical Performance Back Test: 2026-08-04 to 2026-10-30"
    )


def test_backtest_heading_without_metadata_has_no_dates():
    assert backtest_heading_markdown(None) == "## Historical Performance Back Test"


def test_backtest_cards_order_and_values():
    # Cumulative return first: it is the headline comparison.
    assert backtest_cards(backtest_metadata().max_sharpe) == [
        ("Cumulative Return", "+47.3%"),
        ("CAGR", "+10.8%"),
        ("Max Drawdown", "−19.6%"),
    ]


def test_backtest_volatility_card_is_last_and_unsigned():
    metrics = BacktestMetrics(
        cagr=10.84,
        cumulative_return=47.3,
        max_drawdown=-19.6,
        annualized_volatility=12.74,
    )
    assert backtest_cards(metrics)[-1] == (
        "Annualized Volatility (realized)",
        "12.7%",
    )
    assert len(backtest_cards(metrics)) == 4


def test_backtest_metrics_note_reads_the_number_of_returns_from_the_file():
    metrics = BacktestMetrics(
        cagr=1.0, cumulative_return=1.0, max_drawdown=-1.0, annualized_volatility=9.0
    )
    note = backtest_metrics_note_markdown(
        backtest_metadata(trading_days=60, max_sharpe=metrics)
    )
    assert note == (
        "***Calculated from 60 out-of-sample daily portfolio returns.*** *cumulative "
        "return and CAGR: higher is better; maximum drawdown: closer to 0% is "
        "better; annualized volatility (realized): lower is better.*"
    )


def test_backtest_metrics_note_mentions_volatility_only_when_shown():
    note = backtest_metrics_note_markdown(backtest_metadata(trading_days=20))
    assert "Calculated from 20 out-of-sample" in note
    assert "volatility" not in note
    assert note.endswith("closer to 0% is better.*")


def test_backtest_card_rows_show_max_sharpe_above_baseline():
    metadata = backtest_metadata()
    rows = backtest_card_rows(metadata)
    assert [row[0].splitlines()[0] for row in rows] == [
        "### Max Sharpe Portfolio",
        "### Equal-Weight Baseline Portfolio",
    ]
    assert [row[1:] for row in rows] == [
        (metadata.max_sharpe, "max-sharpe-card"),
        (metadata.equal_weight, "baseline-card"),
    ]


def test_constraints_label():
    assert constraints_markdown(CAPPED).startswith("**Constraints:** long-only")
    assert constraints_markdown(CAPPED, "Rebalance constraints") == (
        "**Rebalance constraints:** long-only (no short positions), fully invested "
        "(weights sum to 100%), at most 40.0% in any one ticker."
    )


def test_backtest_constraints_go_under_the_max_sharpe_heading_only():
    rows = backtest_card_rows(backtest_metadata(), "**Constraints:** long-only.")
    assert rows[0][0].splitlines() == [
        "### Max Sharpe Portfolio",
        "**Constraints:** long-only.",
    ]
    assert "Constraints" not in rows[1][0]


def test_backtest_baseline_rebalancing_line_is_always_shown():
    for constraints_md in ("", "**Constraints:** long-only."):
        heading = backtest_card_rows(backtest_metadata(), constraints_md)[1][0]
        assert heading.splitlines() == [
            "### Equal-Weight Baseline Portfolio",
            "**Rebalancing:** long-only (no short positions), fully invested (weights "
            "sum to 100%), weights split equally among tickers.",
        ]


def test_backtest_growth_df():
    growth = backtest_growth_df(backtest_daily())
    assert set(growth["Series"]) == set(BACKTEST_COLORS)
    assert len(growth) == 4
    max_sharpe = growth[growth["Series"] == "Max Sharpe portfolio"]
    # Rounded for the tooltip, but not so far that the line turns stepped.
    assert max_sharpe[BACKTEST_VALUE_COLUMN].tolist() == [1.0, 1.1235]
    # Closes at noon, so the date is the same in any viewer's time zone.
    assert max_sharpe["Date"].dt.hour.tolist() == [12, 12]
    assert max_sharpe["Trading day"].tolist() == [
        "2026-10-29 (Thu)",
        "2026-10-30 (Fri)",
    ]


# Gradio 6.30.0's LinePlot makes these pandas calls itself for any datetime
# column.
@pytest.mark.filterwarnings("ignore:is_categorical_dtype:DeprecationWarning")
@pytest.mark.filterwarnings("ignore:The default formatting of datetime")
def test_backtest_plot_uses_data_limits_and_fixed_colors():
    chart = backtest_plot(backtest_daily())
    assert chart.color_map == BACKTEST_COLORS
    assert chart.y_lim == pytest.approx([0.95 * 0.9, 1.05 * 1.1235])


def test_backtest_assumptions_fill_settings_from_the_file():
    text = backtest_assumptions_markdown(backtest_metadata())
    assert text.startswith("### Back testing")
    assert "Growth of $1 over the last 250 trading days." in text
    assert "Every 25 trading days" in text
    assert "previous 252 daily returns" in text
    assert "only 10 rebalancing decisions" in text
    assert "weights can drift past the per-ticker weight cap" in text
    # The disclaimer is shown once, at the bottom of the page.
    assert DISCLAIMER_MD not in text
    assert "investment advice" not in text.lower()


def test_backtest_assumptions_use_the_v46_suggested_wording():
    text = backtest_assumptions_markdown(backtest_metadata())
    assert (
        "Growth of $1 over the last 250 trading days. Every 25 trading days, the "
        "max Sharpe ratio portfolio is re-optimized on the previous 252 daily "
        "returns, using only data available at that date, and the baseline is reset "
        "to equal weights; between those dates no trades are made and weights drift. "
        "Execution is idealized, with no transaction costs. This is one period of "
        "250 trading days for a fixed set of tickers chosen with hindsight, so it "
        "does not show that either portfolio is better."
    ) in text
    # The pre-v46 wording called every back test a short period.
    assert "short period" not in text
    assert "scales a short window" not in text


def test_backtest_assumptions_explain_cagr_for_any_length():
    text = backtest_assumptions_markdown(backtest_metadata())
    assert "it scales the 250-trading-day window to a full year." in text
    assert "for a window close to a year, CAGR is close to cumulative return" in text
    assert "Prefer cumulative return as the headline figure." in text


def forecasts_period(**overrides):
    """
    Forecasts metadata with only the fields forecasts_period_markdown
    reads, scoring the same days as backtest_metadata() (contract v52).
    """
    values = dict(
        target_trading_days=250,
        evaluation_start_date="2025-11-04",
        evaluation_end_date="2026-10-30",
    )
    return SimpleNamespace(**{**values, **overrides})


def test_backtest_assumptions_without_forecasts_metadata():
    text = backtest_assumptions_markdown(backtest_metadata())
    assert "**Forecasts' period:**" in text
    assert "separate settings, so they can start on different dates" in text
    # All dates were recomputed with year-long back tests, so the text does
    # not claim that older dates have shorter ones.
    assert "shorter back tests" not in text
    assert "v46" not in text


def test_forecasts_period_same_days():
    text = forecasts_period_markdown(backtest_metadata(), forecasts_period())
    assert text == (
        "- **Same period as the forecasts:** the back test and the forecast "
        "accuracy metrics under Timeseries Analysis cover the same 250 trading "
        "days (2025-11-04 to 2026-10-30). Their lengths are separate settings, "
        "so they can differ if either setting changes."
    )
    # The bullet is part of the accordion text.
    assert text in backtest_assumptions_markdown(
        backtest_metadata(), forecasts_period()
    ).splitlines()


def test_forecasts_period_different_days():
    # A date written before contract v52: 60 scored forecast days.
    text = forecasts_period_markdown(
        backtest_metadata(),
        forecasts_period(target_trading_days=60, evaluation_start_date="2026-08-05"),
    )
    assert text.startswith("- **Not the forecasts' period:**")
    assert "250 trading days (2025-11-04 to 2026-10-30)" in text
    assert "cover 60 (2026-08-05 to 2026-10-30)" in text


def test_forecasts_period_same_length_different_start():
    # Equal lengths are not enough: the first days must match too.
    text = forecasts_period_markdown(
        backtest_metadata(), forecasts_period(evaluation_start_date="2025-11-05")
    )
    assert text.startswith("- **Not the forecasts' period:**")


def test_forecasts_period_missing_dates():
    text = forecasts_period_markdown(
        backtest_metadata(),
        forecasts_period(evaluation_start_date=None, evaluation_end_date=None),
    )
    assert "(n/a to n/a)" in text


def test_backtest_assumptions_fill_each_dates_own_settings():
    # Switching dates rebuilds the text from that date's file, so an older
    # short back test and a newer long one each show their own numbers.
    long_text = backtest_assumptions_markdown(backtest_metadata())
    short_text = backtest_assumptions_markdown(short_backtest_metadata())
    assert "Growth of $1 over the last 60 trading days." in short_text
    assert "Every 20 trading days" in short_text
    assert "only 3 rebalancing decisions" in short_text
    assert "the 60-trading-day window" in short_text
    for number in ("250 trading days", "Every 25 trading days", "only 10 "):
        assert number not in short_text
        assert number in long_text


def test_backtest_metrics_note_uses_each_dates_own_length():
    assert "Calculated from 250 out-of-sample" in backtest_metrics_note_markdown(
        backtest_metadata()
    )
    assert "Calculated from 60 out-of-sample" in backtest_metrics_note_markdown(
        short_backtest_metadata()
    )


def test_app_title_is_the_display_name_and_a_top_level_heading():
    assert APP_TITLE == "AliciaData Finance"
    assert APP_TITLE_MD == "# AliciaData Finance"


def test_docs_links_are_body_text_with_both_links():
    assert DOCS_LINKS_MD == (
        "Documentation on [dashboard operation]"
        "(https://github.com/akey7/aliciadata-finance-frontend/blob/main/docs/"
        "DASHBOARD_GUIDE.md) and a [full explanation of methods and results]"
        "(https://akey7.github.io/posts/aliciadata-finance/) are available."
    )
    # Normal text, not a heading.
    assert not DOCS_LINKS_MD.startswith("#")


def test_computed_at_label():
    assert computed_at_label("2026-11-14T12:00:00Z") == "2026-11-14 12:00 UTC"
    # Anything not in the contract's form is shown unchanged.
    assert computed_at_label("yesterday") == "yesterday"


def test_date_computed_markdown_states_when_and_how():
    metadata = SimpleNamespace(
        date_to="2025-03-14", computed_at="2026-11-14T12:00:00Z", contract_version=48
    )
    text = date_computed_markdown(metadata)
    assert text.startswith(
        "**Computed:** 2026-11-14 12:00 UTC.  **Data format:** interface contract v48."
    )
    assert "Every result for 2025-03-14 uses only prices up to that trading day" in text
    assert "prices as adjusted at that time" in text
    # The disclaimer is shown once, at the bottom of the page.
    assert DISCLAIMER_MD not in text
    assert "investment advice" not in text.lower()


def test_date_computed_markdown_with_one_value():
    metadata = SimpleNamespace(
        date_to="2026-11-12", computed_at=None, contract_version=48
    )
    text = date_computed_markdown(metadata)
    assert text.startswith("**Data format:** interface contract v48.")
    assert "Computed:" not in text


def test_date_computed_markdown_empty_before_v48():
    metadata = SimpleNamespace(
        date_to="2026-11-12", computed_at=None, contract_version=None
    )
    assert date_computed_markdown(metadata) == ""
    assert date_computed_markdown(None) == ""


def cache_only_app(loaded):
    """
    Build an FSFinance object with only its cache, without running
    __init__ (which creates input/ and an S3 client). load_date is replaced
    by a stub that records each date it loads.
    """
    import threading
    from collections import OrderedDict

    fsf = FSFinance.__new__(FSFinance)
    fsf._cache = OrderedDict()
    fsf._cache_lock = threading.Lock()

    def load_date(
        date,
        forecasts_metadata_published,
        backtest_published,
        ticker_names_published,
        forecast_skill_published,
    ):
        loaded.append(date)
        return SimpleNamespace(date=date, complete=lambda: True)

    fsf.load_date = load_date
    return fsf


def test_date_cache_keeps_at_most_max_cached_dates():
    loaded = []
    fsf = cache_only_app(loaded)
    etags = ("m", "f", None, None, None, None, None)
    dates = [f"2026-01-{day:02d}" for day in range(1, MAX_CACHED_DATES + 2)]
    for date in dates:
        fsf.date_data(date, etags)
    assert len(fsf._cache) == MAX_CACHED_DATES
    # The least recently used date was dropped and is loaded again.
    assert dates[0] not in fsf._cache
    fsf.date_data(dates[0], etags)
    assert loaded.count(dates[0]) == 2


def test_date_cache_reuse_makes_a_date_most_recent():
    loaded = []
    fsf = cache_only_app(loaded)
    etags = ("m", "f", None, None, None, None, None)
    dates = [f"2026-01-{day:02d}" for day in range(1, MAX_CACHED_DATES + 1)]
    for date in dates:
        fsf.date_data(date, etags)
    # Reusing the oldest date keeps it; the next oldest is dropped instead.
    fsf.date_data(dates[0], etags)
    fsf.date_data("2026-02-01", etags)
    assert dates[0] in fsf._cache
    assert dates[1] not in fsf._cache
    assert loaded.count(dates[0]) == 1


def test_date_cache_reloads_a_date_whose_files_changed():
    loaded = []
    fsf = cache_only_app(loaded)
    fsf.date_data("2026-01-02", ("m1", "f", None, None, None, None, None))
    fsf.date_data("2026-01-02", ("m2", "f", None, None, None, None, None))
    assert loaded == ["2026-01-02", "2026-01-02"]


def test_date_cache_reloads_a_date_whose_ticker_names_appeared():
    loaded = []
    fsf = cache_only_app(loaded)
    fsf.date_data("2026-01-02", ("m", "f", None, None, None, None, None))
    fsf.date_data("2026-01-02", ("m", "f", None, None, None, "n", None))
    assert loaded == ["2026-01-02", "2026-01-02"]


def test_date_cache_reloads_a_date_whose_forecast_skill_changed():
    loaded = []
    fsf = cache_only_app(loaded)
    fsf.date_data("2026-01-02", ("m", "f", None, None, None, None, None))
    fsf.date_data("2026-01-02", ("m", "f", None, None, None, None, "s1"))
    fsf.date_data("2026-01-02", ("m", "f", None, None, None, None, "s2"))
    assert loaded == ["2026-01-02"] * 3


def test_date_data_incomplete_when_published_forecast_skill_failed():
    assert not date_data(forecast_skill_published=True).complete()
    assert date_data(
        forecast_skill_published=True, forecast_skill=pd.DataFrame()
    ).complete()


def test_static_folder_is_the_repo_static_folder():
    # An absolute path next to app.py, so Gradio serves the same folder
    # whatever the working directory, and the folder is in the repo.
    assert os.path.isabs(STATIC_FOLDER)
    assert os.path.basename(STATIC_FOLDER) == "static"
    assert os.path.isdir(STATIC_FOLDER)


def test_static_file_url_points_at_the_served_folder():
    prefix = "/gradio_api/file="
    url = static_file_url("rolling_optimization.png")
    assert url.startswith(prefix)
    # Compared as a decoded path rather than as text, because on Windows the
    # separators are backslashes and the drive letter's colon is encoded.
    path = urllib.parse.unquote(url[len(prefix) :])
    assert path == os.path.join(STATIC_FOLDER, "rolling_optimization.png")


@pytest.mark.parametrize(
    "filename, alt, alt_start",
    [
        (BACKTEST_DIAGRAM_FILE, BACKTEST_DIAGRAM_ALT, "Diagram of the rolling back test"),
        (FORECAST_DIAGRAM_FILE, FORECAST_DIAGRAM_ALT, "Diagram of the rolling forecasts"),
    ],
)
def test_diagrams_are_existing_static_images_with_alt_text(filename, alt, alt_start):
    assert os.path.isfile(os.path.join(STATIC_FOLDER, filename))
    diagram = diagram_html(filename, alt)
    assert diagram.startswith('<img class="static-diagram" ')
    assert f'src="{static_file_url(filename)}"' in diagram
    assert f'alt="{alt_start}' in diagram


def test_diagram_border_is_50_percent_gray():
    assert DIAGRAM_BORDER_COLOR == "#808080"


def test_backtest_assumptions_explain_volatility_only_when_shown():
    assert "Realized versus estimated" not in backtest_assumptions_markdown(
        backtest_metadata()
    )
    metrics = BacktestMetrics(
        cagr=1.0, cumulative_return=1.0, max_drawdown=-1.0, annualized_volatility=9.0
    )
    text = backtest_assumptions_markdown(backtest_metadata(max_sharpe=metrics))
    assert "Realized versus estimated volatility" in text
    assert "with only 250 returns" in text


def test_backtest_assumptions_mention_fallback_only_when_used():
    assert "Fallback" not in backtest_assumptions_markdown(backtest_metadata())
    text = backtest_assumptions_markdown(
        backtest_metadata(fallback_count=1, fallback_assumption="previous weights")
    )
    assert "1 of the 10 rebalances did not use a new optimization" in text
    assert "(previous weights)" in text


def test_backtest_consistency_warning():
    metadata = SimpleNamespace(
        date_to="2026-10-30",
        optimum=PortfolioPoint(annualized_return=30.0, risk=12.0),
        sharpe_ratio=2.2,
    )

    def warning(final):
        data = date_data(
            metadata=metadata,
            backtest_metadata=backtest_metadata(final_optimization=final),
        )
        # The method uses nothing from the app object, so none is built.
        return FSFinance.backtest_consistency_markdown(None, data)

    same = FinalOptimization("2026-10-30", PortfolioPoint(30.0, 12.0), 2.2)
    other = FinalOptimization("2026-10-30", PortfolioPoint(31.0, 12.0), 2.2)
    assert warning(same) == ""
    assert warning(None) == ""
    assert "different backend runs" in warning(other)
    # Nothing to compare without both files.
    assert FSFinance.backtest_consistency_markdown(None, date_data()) == ""


def test_date_without_backtest_can_be_complete():
    assert date_data().complete()


def test_date_with_failed_backtest_is_not_complete():
    published = dict(backtest_published=True, backtest_metadata=backtest_metadata())
    assert not date_data(**published).complete()
    assert date_data(**published, backtest_daily=backtest_daily()).complete()
