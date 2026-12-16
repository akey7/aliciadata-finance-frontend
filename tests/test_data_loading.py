"""
Tests for data_loading.py against synthetic files that follow
docs/INTERFACE_CONTRACT.md. All files are written to pytest's tmp_path;
nothing under input/ is read or written.
"""

import math

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml

from data_loading import (
    BACKTEST_EQUAL_WEIGHT_WEALTH,
    BACKTEST_MAX_SHARPE_WEALTH,
    PLOT_GROUPS,
    DataLoadError,
    arima_orders,
    arimax_column,
    arimax_model_keys,
    arimax_orders,
    available_dates,
    forecast_skill_rows,
    load_forecast_skill,
    clean_weights,
    final_optimization_agrees,
    folder_date_warnings,
    forecast_tickers,
    key_date,
    load_backtest_daily,
    load_backtest_metadata,
    load_forecasts_metadata,
    marker_dates,
    naive_column,
    last_actual_date,
    live_forecast_date,
    load_forecasts,
    load_optimization_metadata,
    load_plot_data,
    load_ticker_names,
    optimization_files_agree,
)


def v7_metadata() -> dict:
    """
    Return a contract v7 optimization_metadata.yml document, based on the
    contract's example, plus an unknown key that readers must ignore.
    """
    return {
        "annualization": {"method": "arithmetic", "periods_per_year": 252},
        "date_updated": {"date_from": "2025-10-07", "date_to": "2026-10-09"},
        "min_var_portfolio": {"annualized_return": 12.85, "risk": 6.89},
        "optimum_portfolio": {
            "annualized_return": 34.34,
            "risk": 12.44,
            "sharpe_ratio": 2.435,
            "weights": {
                "FXE": 3.055998668072217e-14,
                "QQQ": 60.00000000000006,
                "XLE": 39.99999999999994,
            },
        },
        "risk_free_rate": {
            "daily_risk_free_rate": 0.01607142857142857,
            "risk_free_rate": 4.05,
            "risk_free_rate_date": "2026-10-08 00:00:00",
        },
        "tickers": ["XLE", "QQQ", "FXE"],
        "some_future_key": {"ignored": True},
    }


def write_yaml(path, document) -> str:
    """
    Write a YAML document and return its path as a string.
    """
    with open(path, "w", encoding="utf-8") as file:
        yaml.safe_dump(document, file)
    return str(path)


def write_h5(path, attrs=None, skip_dataset=None) -> str:
    """
    Write a contract v7 plot data file and return its path as a string.

    Parameters
    ----------
    attrs : dict | None
        Root attributes. Defaults to the contract v7 attributes.

    skip_dataset : str | None
        A "group/dataset" path to leave out.
    """
    if attrs is None:
        attrs = {
            "return_units": "percent_per_year",
            "risk_units": "percent_per_year",
            "return_type": "simple",
            "annualization": "arithmetic",
            "periods_per_year": np.int64(252),
        }
    points = {
        "efficient_frontier": ([6.89, np.nan, 13.0], [12.85, 20.0, 35.0]),
        "tangency_line": ([0.0, 6.0, 12.44], [4.05, 18.66, 34.34]),
        "simulated_portfolios": ([7.0, 8.0, 9.0, 10.0], [10.0, 11.0, 12.0, 13.0]),
        "max_sharpe_ratio": ([12.44], [34.34]),
        "min_var_portfolio": ([6.89], [12.85]),
    }
    with h5py.File(path, "w") as hf:
        for key, value in attrs.items():
            hf.attrs[key] = value
        for group, (xs, ys) in points.items():
            for name, values in (("xs", xs), ("ys", ys)):
                if f"{group}/{name}" != skip_dataset:
                    hf.create_dataset(f"{group}/{name}", data=np.array(values))
        hf.create_dataset("unknown_group/xs", data=np.array([1.0]))
    return str(path)


def write_csv(path, text) -> str:
    """
    Write CSV text and return its path as a string.
    """
    path.write_text(text, encoding="utf-8")
    return str(path)


FORECASTS_CSV = (
    "pred_date,GLD_arima,GLD,NVDA_arima,NVDA,extra_column\n"
    "2026-10-07 17:00:00,300.0,301.0,180.0,182.0,x\n"
    "2026-10-08 17:00:00,302.0,300.0,181.0,179.0,y\n"
    "2026-10-09 17:00:00,301.0,,180.5,,z\n"
)


# optimization_metadata.yml


def test_metadata_loads_v7_fields(tmp_path):
    path = write_yaml(tmp_path / "m.yml", v7_metadata())
    metadata = load_optimization_metadata(path)
    assert metadata.date_to == "2026-10-09"
    assert metadata.risk_free_rate == 4.05
    assert metadata.risk_free_rate_date == "2026-10-08"
    assert metadata.sharpe_ratio == 2.435
    assert metadata.min_var.risk == 6.89
    assert metadata.periods_per_year == 252
    assert set(metadata.tickers) == {"XLE", "QQQ", "FXE"}


def test_metadata_rejects_pre_v4(tmp_path):
    document = v7_metadata()
    del document["annualization"]
    path = write_yaml(tmp_path / "m.yml", document)
    with pytest.raises(DataLoadError, match="predates interface contract v4"):
        load_optimization_metadata(path)


def test_metadata_reports_missing_key_path(tmp_path):
    document = v7_metadata()
    del document["optimum_portfolio"]["sharpe_ratio"]
    path = write_yaml(tmp_path / "m.yml", document)
    with pytest.raises(DataLoadError, match="optimum_portfolio.sharpe_ratio"):
        load_optimization_metadata(path)


def test_metadata_missing_file(tmp_path):
    with pytest.raises(DataLoadError, match="not available"):
        load_optimization_metadata(str(tmp_path / "missing.yml"))


def test_metadata_invalid_yaml(tmp_path):
    path = tmp_path / "m.yml"
    path.write_text("a: [unclosed", encoding="utf-8")
    with pytest.raises(DataLoadError, match="not valid YAML"):
        load_optimization_metadata(str(path))


def test_metadata_min_var_weights_absent_before_v28(tmp_path):
    metadata = load_optimization_metadata(write_yaml(tmp_path / "m.yml", v7_metadata()))
    assert metadata.min_var_weights is None


def test_metadata_loads_min_var_weights(tmp_path):
    # Contract v28: same form and floating-point noise as the max Sharpe map.
    document = v7_metadata()
    document["min_var_portfolio"]["weights"] = {
        "FXE": 39.99999999999998,
        "QQQ": 1.2e-15,
        "XLE": 60.0,
    }
    metadata = load_optimization_metadata(write_yaml(tmp_path / "m.yml", document))
    assert metadata.min_var_weights == {
        "FXE": 39.99999999999998,
        "QQQ": 1.2e-15,
        "XLE": 60.0,
    }
    assert metadata.weights["QQQ"] == 60.00000000000006  # max Sharpe map unchanged


@pytest.mark.parametrize("bad_weights", [{}, {"FXE": "lots"}, [1, 2]])
def test_metadata_ignores_malformed_min_var_weights(tmp_path, bad_weights):
    # Optional key: a malformed map is ignored and the rest of the file loads.
    document = v7_metadata()
    document["min_var_portfolio"]["weights"] = bad_weights
    metadata = load_optimization_metadata(write_yaml(tmp_path / "m.yml", document))
    assert metadata.min_var_weights is None
    assert metadata.min_var.risk == 6.89


def test_metadata_rejects_malformed_max_sharpe_weights(tmp_path):
    # Required key: still an error.
    document = v7_metadata()
    document["optimum_portfolio"]["weights"] = {"FXE": "lots"}
    path = write_yaml(tmp_path / "m.yml", document)
    with pytest.raises(DataLoadError, match="optimum_portfolio.weights"):
        load_optimization_metadata(path)


def v32_metadata() -> dict:
    """
    Return a contract v32 optimization_metadata.yml document: the v7
    document plus the four optional v32 sections, with unknown keys inside
    them that readers must ignore.
    """
    document = v7_metadata()
    document["assets"] = {
        "FXE": {"annualized_return": -2.1, "risk": 7.5},
        "QQQ": {"annualized_return": 30.2, "risk": 18.0, "future_stat": 1},
        "XLE": {"annualized_return": 38.9, "risk": 19.4},
    }
    document["constraints"] = {
        "fully_invested": True,
        "long_only": True,
        "weight_cap": 40.00000000000001,
        "weight_cap_multiple": 4,
    }
    document["max_return_portfolio"] = {
        "annualized_return": 38.1,
        "risk": 15.4,
        "weights": {"FXE": 1e-15, "QQQ": 60.0, "XLE": 39.99999999999998},
    }
    document["random_portfolios"] = {
        "count": 10000,
        "equal_weight_annualized_return": 11.2,
        "max_annualized_return": 32.2,
        "mean_annualized_return": 11.3,
        "near_frontier_share": 0.0004,
        "near_frontier_tolerance": 1.0,
        "random_seed": 20261025,
        "return_std": 5.9,
        "return_std_uniform_without_cap": 6.4,
        "sampling": "uniform on the constraint set",
    }
    return document


def test_metadata_loads_v32_sections(tmp_path):
    metadata = load_optimization_metadata(write_yaml(tmp_path / "m.yml", v32_metadata()))
    assert metadata.max_return.point.annualized_return == 38.1
    assert metadata.max_return.point.risk == 15.4
    # Weights exactly as delivered; noise is cleaned only for display.
    assert metadata.max_return.weights == {
        "FXE": 1e-15,
        "QQQ": 60.0,
        "XLE": 39.99999999999998,
    }
    # Uppercase ticker keys, as in the file.
    assert set(metadata.assets) == {"FXE", "QQQ", "XLE"}
    assert metadata.assets["XLE"].annualized_return == 38.9
    assert metadata.assets["XLE"].risk == 19.4
    assert metadata.constraints.long_only is True
    assert metadata.constraints.fully_invested is True
    assert metadata.constraints.weight_cap == 40.00000000000001
    stats = metadata.random_portfolios
    assert stats.count == 10000 and isinstance(stats.count, int)
    assert stats.max_annualized_return == 32.2
    assert stats.mean_annualized_return == 11.3
    assert stats.equal_weight_annualized_return == 11.2
    assert stats.return_std == 5.9
    assert stats.return_std_uniform_without_cap == 6.4
    assert stats.near_frontier_tolerance == 1.0
    assert stats.near_frontier_share == 0.0004


def test_metadata_v32_sections_absent_before_v32(tmp_path):
    metadata = load_optimization_metadata(write_yaml(tmp_path / "m.yml", v7_metadata()))
    assert metadata.max_return is None
    assert metadata.assets is None
    assert metadata.constraints is None
    assert metadata.random_portfolios is None
    # The rest of the file is unaffected.
    assert metadata.sharpe_ratio == 2.435


@pytest.mark.parametrize(
    "section, bad_value",
    [
        ("max_return_portfolio", {"annualized_return": 38.1, "risk": 15.4}),
        (
            "max_return_portfolio",
            {"annualized_return": "high", "risk": 15.4, "weights": {"QQQ": 100}},
        ),
        ("assets", {}),
        ("assets", {"QQQ": {"annualized_return": 30.2}}),
        ("assets", {"QQQ": [1, 2]}),
        ("constraints", {"long_only": "yes", "fully_invested": True, "weight_cap": 40}),
        ("constraints", {"long_only": True, "fully_invested": True}),
        ("random_portfolios", {"count": 10000}),
        ("random_portfolios", "not a mapping"),
    ],
)
def test_metadata_ignores_malformed_v32_section(tmp_path, section, bad_value):
    # Each v32 section is optional on its own: a malformed one is dropped,
    # and the other sections and the rest of the file still load.
    document = v32_metadata()
    document[section] = bad_value
    metadata = load_optimization_metadata(write_yaml(tmp_path / "m.yml", document))
    fields = {
        "max_return_portfolio": "max_return",
        "assets": "assets",
        "constraints": "constraints",
        "random_portfolios": "random_portfolios",
    }
    for key, field in fields.items():
        if key == section:
            assert getattr(metadata, field) is None
        else:
            assert getattr(metadata, field) is not None
    assert metadata.sharpe_ratio == 2.435


@pytest.mark.parametrize(
    "field, value", [("near_frontier_share", 1.5), ("count", 10.5), ("count", 0)]
)
def test_metadata_ignores_out_of_range_random_portfolios(tmp_path, field, value):
    document = v32_metadata()
    document["random_portfolios"][field] = value
    metadata = load_optimization_metadata(write_yaml(tmp_path / "m.yml", document))
    assert metadata.random_portfolios is None
    assert metadata.max_return is not None


def test_metadata_asset_ticker_with_dot(tmp_path):
    # Ticker keys are read directly, so a dot is not a nested key.
    document = v32_metadata()
    document["assets"]["BRK.B"] = {"annualized_return": 12.0, "risk": 16.0}
    metadata = load_optimization_metadata(write_yaml(tmp_path / "m.yml", document))
    assert metadata.assets["BRK.B"].risk == 16.0


def test_metadata_loads_v48_computed_at_and_contract_version(tmp_path):
    document = v7_metadata()
    document["computed_at"] = "2026-11-14T12:00:00Z"
    document["contract_version"] = 48
    metadata = load_optimization_metadata(write_yaml(tmp_path / "m.yml", document))
    assert metadata.computed_at == "2026-11-14T12:00:00Z"
    assert metadata.contract_version == 48


def test_metadata_unquoted_computed_at_reads_as_the_contract_form(tmp_path):
    # An unquoted ISO timestamp loads as a datetime; it is turned back into
    # the contract's UTC string.
    path = tmp_path / "m.yml"
    write_yaml(path, v7_metadata())
    with open(path, "a", encoding="utf-8") as file:
        file.write("computed_at: 2026-11-14T12:00:00Z\n")
    metadata = load_optimization_metadata(str(path))
    assert metadata.computed_at == "2026-11-14T12:00:00Z"


def test_metadata_v48_keys_absent_before_v48(tmp_path):
    metadata = load_optimization_metadata(write_yaml(tmp_path / "m.yml", v7_metadata()))
    assert metadata.computed_at is None
    assert metadata.contract_version is None


@pytest.mark.parametrize("bad_version", ["forty-eight", 48.5, True, [48]])
def test_metadata_ignores_malformed_contract_version(tmp_path, bad_version):
    document = v7_metadata()
    document["contract_version"] = bad_version
    metadata = load_optimization_metadata(write_yaml(tmp_path / "m.yml", document))
    assert metadata.contract_version is None


def test_metadata_loads_v57_risk_free_rate_source_and_series(tmp_path):
    document = v7_metadata()
    document["risk_free_rate"]["source"] = "massive"
    document["risk_free_rate"]["series"] = "yield_3_month"
    metadata = load_optimization_metadata(write_yaml(tmp_path / "m.yml", document))
    assert metadata.risk_free_rate_source == "massive"
    assert metadata.risk_free_rate_series == "yield_3_month"
    assert metadata.risk_free_rate == 4.05


def test_metadata_v57_risk_free_rate_keys_absent_before_v57(tmp_path):
    metadata = load_optimization_metadata(write_yaml(tmp_path / "m.yml", v7_metadata()))
    assert metadata.risk_free_rate_source is None
    assert metadata.risk_free_rate_series is None


def test_clean_weights_zeroes_noise_only():
    cleaned = clean_weights(
        {"FXE": 3.055998668072217e-14, "XLE": 39.99999999999994, "NEG": -1e-9}
    )
    assert cleaned["FXE"] == 0.0
    assert cleaned["NEG"] == 0.0
    assert cleaned["XLE"] == 39.99999999999994


# portfolio_optimization_plot_data.h5


def test_plot_data_loads_all_groups(tmp_path):
    plot_data = load_plot_data(write_h5(tmp_path / "p.h5"))
    assert set(plot_data) == set(PLOT_GROUPS)
    assert plot_data["simulated_portfolios"].xs.shape == (4,)
    assert math.isnan(plot_data["efficient_frontier"].xs[1])


def test_plot_data_rejects_pre_v4(tmp_path):
    path = write_h5(tmp_path / "p.h5", attrs={"some_other_attr": "x"})
    with pytest.raises(DataLoadError, match="predates interface contract v4"):
        load_plot_data(path)


def test_plot_data_rejects_wrong_units(tmp_path):
    attrs = {
        "annualization": "arithmetic",
        "return_units": "percent_per_day",
        "risk_units": "percent_per_year",
    }
    path = write_h5(tmp_path / "p.h5", attrs=attrs)
    with pytest.raises(DataLoadError, match="return_units"):
        load_plot_data(path)


def test_plot_data_reports_missing_dataset(tmp_path):
    path = write_h5(tmp_path / "p.h5", skip_dataset="tangency_line/ys")
    with pytest.raises(DataLoadError, match="tangency_line/ys"):
        load_plot_data(path)


def test_plot_data_not_hdf5(tmp_path):
    path = tmp_path / "p.h5"
    path.write_text("not hdf5", encoding="utf-8")
    with pytest.raises(DataLoadError, match="not a readable HDF5"):
        load_plot_data(str(path))


def test_optimization_files_agree(tmp_path):
    metadata = load_optimization_metadata(write_yaml(tmp_path / "m.yml", v7_metadata()))
    plot_data = load_plot_data(write_h5(tmp_path / "p.h5"))
    assert optimization_files_agree(metadata, plot_data)

    document = v7_metadata()
    document["optimum_portfolio"]["risk"] = 15.0
    other = load_optimization_metadata(write_yaml(tmp_path / "m2.yml", document))
    assert not optimization_files_agree(other, plot_data)


# all_forecasts.csv


def test_forecast_tickers_ignores_unpaired_columns():
    columns = ["GLD_arima", "GLD", "NVDA_arima", "QQQ", "extra_column"]
    assert forecast_tickers(columns) == ["GLD"]


def test_forecasts_load_and_dates(tmp_path):
    df = load_forecasts(write_csv(tmp_path / "f.csv", FORECASTS_CSV))
    assert forecast_tickers(df.columns) == ["GLD", "NVDA"]
    assert df.index[0] == pd.Timestamp("2026-10-07")
    assert pd.isna(df.loc[pd.Timestamp("2026-10-09"), "GLD"])
    assert last_actual_date(df) == pd.Timestamp("2026-10-08")
    assert live_forecast_date(df) == pd.Timestamp("2026-10-09")


def test_forecasts_no_live_row(tmp_path):
    text = FORECASTS_CSV.replace("301.0,,180.5,,z", "301.0,299.0,180.5,181.0,z")
    df = load_forecasts(write_csv(tmp_path / "f.csv", text))
    assert live_forecast_date(df) is None
    assert last_actual_date(df) == pd.Timestamp("2026-10-09")


def test_forecasts_missing_pred_date(tmp_path):
    path = write_csv(tmp_path / "f.csv", "date,GLD_arima,GLD\n2026-10-07,1,2\n")
    with pytest.raises(DataLoadError, match="pred_date"):
        load_forecasts(path)


def test_forecasts_without_ticker_pairs(tmp_path):
    path = write_csv(tmp_path / "f.csv", "pred_date,GLD\n2026-10-07,1\n")
    with pytest.raises(DataLoadError, match="no ticker"):
        load_forecasts(path)


def test_forecasts_non_numeric_column(tmp_path):
    path = write_csv(
        tmp_path / "f.csv", "pred_date,GLD_arima,GLD\n2026-10-07,abc,2\n"
    )
    with pytest.raises(DataLoadError, match="GLD_arima"):
        load_forecasts(path)


# Date prefixes and availability


@pytest.mark.parametrize(
    "key, expected",
    [
        ("2026-10-09/all_forecasts.csv", "2026-10-09"),
        ("2026-10-09/", "2026-10-09"),
        ("all_forecasts.csv", None),  # stale root-level object (contract v8 and earlier)
        ("2026-13-40/all_forecasts.csv", None),  # impossible date
        ("2026-1-9/all_forecasts.csv", None),  # not zero-padded
        ("x2026-10-09/all_forecasts.csv", None),
        ("2026-10-09all_forecasts.csv", None),
    ],
)
def test_key_date(key, expected):
    assert key_date(key) == expected


def test_marker_dates_requires_exact_key():
    keys = [
        "2026-10-09/optimization_metadata.yml",
        "2026-10-08/portfolio_optimization_plot_data.h5",  # no marker
        "2026-10-07/nested/optimization_metadata.yml",  # nested too deep
        "optimization_metadata.yml",  # stale root-level object
        "2026-02-30/optimization_metadata.yml",  # impossible date
    ]
    assert marker_dates(keys, "optimization_metadata.yml") == {"2026-10-09"}


def test_available_dates_needs_both_buckets_newest_first():
    portfolio_keys = [
        "2026-10-09/optimization_metadata.yml",
        "2026-10-09/portfolio_optimization_plot_data.h5",
        "2026-10-06/optimization_metadata.yml",
        "2026-09-30/optimization_metadata.yml",
        "2026-10-02/portfolio_optimization_plot_data.h5",  # .yml not uploaded yet
        "optimization_metadata.yml",
    ]
    forecast_keys = [
        "2026-10-09/all_forecasts.csv",
        "2026-10-06/all_forecasts.csv",
        "2026-10-02/all_forecasts.csv",
        "2026-10-01/all_forecasts.csv",  # forecasts only
        "all_forecasts.csv",
    ]
    assert available_dates(portfolio_keys, forecast_keys) == [
        "2026-10-09",
        "2026-10-06",
    ]


def test_available_dates_empty():
    assert available_dates([], ["2026-10-09/all_forecasts.csv"]) == []


def test_folder_date_warnings(tmp_path):
    metadata = load_optimization_metadata(write_yaml(tmp_path / "m.yml", v7_metadata()))
    forecasts = load_forecasts(write_csv(tmp_path / "f.csv", FORECASTS_CSV))
    # v7_metadata() has date_to 2026-10-09; FORECASTS_CSV has actuals through 2026-10-08.
    assert folder_date_warnings("2026-10-09", metadata, None) == []
    assert folder_date_warnings("2026-10-08", None, forecasts) == []
    assert folder_date_warnings("2026-10-09", None, None) == []
    warnings = folder_date_warnings("2026-10-09", metadata, forecasts)
    assert len(warnings) == 1
    assert "all_forecasts.csv" in warnings[0]
    assert len(folder_date_warnings("2026-10-07", metadata, forecasts)) == 2


# all_forecasts.csv, contract v16-v21 columns

# Six columns per ticker. NVDA's close is treated as missing before
# 2026-10-08, so that row has an empty forecast and empty orders (v20),
# while its naive forecast is still present. The last row is the live one.
V21_FORECASTS_CSV = (
    "pred_date,GLD_arima,GLD_arima_p,GLD_arima_d,GLD_arima_q,GLD_naive,GLD,"
    "NVDA_arima,NVDA_arima_p,NVDA_arima_d,NVDA_arima_q,NVDA_naive,NVDA\n"
    "2026-10-07 17:00:00,300.0,1,1,0,299.0,301.0,180.0,0,1,1,181.0,182.0\n"
    "2026-10-08 17:00:00,302.0,1,1,1,301.0,300.0,,,,,182.0,179.0\n"
    "2026-10-09 17:00:00,301.0,0,1,1,300.0,,180.5,1,1,0,179.0,\n"
)


def test_v21_forecasts_tickers_by_exact_suffix(tmp_path):
    df = load_forecasts(write_csv(tmp_path / "f.csv", V21_FORECASTS_CSV))
    # Order and naive columns must not be mistaken for tickers or forecasts.
    assert forecast_tickers(df.columns) == ["GLD", "NVDA"]
    assert last_actual_date(df) == pd.Timestamp("2026-10-08")
    assert live_forecast_date(df) == pd.Timestamp("2026-10-09")


def test_v21_order_columns_are_nullable_integers(tmp_path):
    df = load_forecasts(write_csv(tmp_path / "f.csv", V21_FORECASTS_CSV))
    orders = arima_orders(df, "NVDA")
    assert list(orders.columns) == ["p", "d", "q"]
    assert str(orders["p"].dtype) == "Int64"
    first = orders.loc[pd.Timestamp("2026-10-07")]
    assert (first["p"], first["d"], first["q"]) == (0, 1, 1)
    assert orders.loc[pd.Timestamp("2026-10-08")].isna().all()
    assert pd.isna(df.loc[pd.Timestamp("2026-10-08"), "NVDA_arima"])


def test_v21_naive_column(tmp_path):
    df = load_forecasts(write_csv(tmp_path / "f.csv", V21_FORECASTS_CSV))
    assert naive_column(df, "GLD") == "GLD_naive"
    assert df["NVDA_naive"].notna().all()


def test_older_forecasts_have_no_optional_columns(tmp_path):
    df = load_forecasts(write_csv(tmp_path / "f.csv", FORECASTS_CSV))
    assert naive_column(df, "GLD") is None
    assert arima_orders(df, "GLD").isna().all().all()
    assert arimax_column(df, "GLD") is None
    assert arimax_orders(df, "GLD").isna().all().all()


# all_forecasts.csv, contract v54 ARIMAX columns

# Ten columns per ticker, with ARIMA and ARIMAX orders that differ on every
# row, so reading one set in place of the other would fail the tests. GLD's
# ARIMAX is (0, 0) on the first row (a regression with no ARMA terms), and
# empty on the second (a missing regressor value) while its ARIMA is present.
V54_FORECASTS_CSV = (
    "pred_date,GLD_arima,GLD_arima_p,GLD_arima_d,GLD_arima_q,"
    "GLD_arimax,GLD_arimax_p,GLD_arimax_d,GLD_arimax_q,GLD_naive,GLD,"
    "NVDA_arima,NVDA_arima_p,NVDA_arima_d,NVDA_arima_q,"
    "NVDA_arimax,NVDA_arimax_p,NVDA_arimax_d,NVDA_arimax_q,NVDA_naive,NVDA\n"
    "2026-10-07 17:00:00,300.0,1,1,1,300.5,0,1,0,299.0,301.0,"
    "180.0,0,1,1,180.2,1,1,0,181.0,182.0\n"
    "2026-10-08 17:00:00,302.0,1,1,0,,,,,301.0,300.0,"
    "181.0,1,1,0,181.3,0,1,1,182.0,179.0\n"
    "2026-10-09 17:00:00,301.0,0,1,1,301.4,1,1,1,300.0,,"
    "180.5,1,1,0,180.6,1,1,1,179.0,\n"
)


def test_v54_arimax_columns_are_not_read_as_arima(tmp_path):
    df = load_forecasts(write_csv(tmp_path / "f.csv", V54_FORECASTS_CSV))
    # "GLD_arimax" ends with "_arimax", not "_arima": one ticker each.
    assert forecast_tickers(df.columns) == ["GLD", "NVDA"]
    arima = arima_orders(df, "GLD").loc[pd.Timestamp("2026-10-07")]
    assert (arima["p"], arima["d"], arima["q"]) == (1, 1, 1)
    arimax = arimax_orders(df, "GLD").loc[pd.Timestamp("2026-10-07")]
    assert (arimax["p"], arimax["d"], arimax["q"]) == (0, 1, 0)
    assert last_actual_date(df) == pd.Timestamp("2026-10-08")


def test_v54_arimax_columns_load_as_numbers(tmp_path):
    df = load_forecasts(write_csv(tmp_path / "f.csv", V54_FORECASTS_CSV))
    assert arimax_column(df, "GLD") == "GLD_arimax"
    assert df["GLD_arimax"].dtype == float
    assert str(df["GLD_arimax_p"].dtype) == "Int64"
    # Empty where a regressor value was missing, while ARIMA is present.
    second = pd.Timestamp("2026-10-08")
    assert pd.isna(df.loc[second, "GLD_arimax"])
    assert df.loc[second, "GLD_arima"] == 302.0
    assert arimax_orders(df, "GLD").loc[second].isna().all()


# forecast_skill.csv, contract v58. The yield row's order is empty, and an
# unknown column is ignored.
FORECAST_SKILL_CSV = (
    "ticker,exogenous_variable,ar_p,ma_q,order_share,relative_mae,n_evaluated,extra\n"
    "XBI,n/a,1,0,0.62,0.998,250,x\n"
    "XBI,I:SPX,0,0,0.71,1.004,250,x\n"
    "XBI,I:VIX,1,0,0.55,0.999,250,x\n"
    "XBI,yield_3_month,,,,,250,x\n"
    "gld,n/a,1,1,0.5,1.01,248,x\n"
)


def test_load_forecast_skill_keeps_na_as_text(tmp_path):
    df = load_forecast_skill(write_csv(tmp_path / "s.csv", FORECAST_SKILL_CSV))
    assert list(df.columns) == [
        "ticker",
        "exogenous_variable",
        "ar_p",
        "ma_q",
        "order_share",
        "relative_mae",
        "n_evaluated",
    ]
    # "n/a" is the ARIMA row's value, not a missing cell.
    assert df["exogenous_variable"].tolist()[0] == "n/a"
    assert str(df["ar_p"].dtype) == "Int64"
    assert str(df["n_evaluated"].dtype) == "Int64"
    assert df["relative_mae"].dtype == float
    yield_row = df.iloc[3]
    assert pd.isna(yield_row["ar_p"]) and pd.isna(yield_row["relative_mae"])
    # Rows in file order, tickers matched case-insensitively.
    xbi = forecast_skill_rows(df, "xbi")
    assert xbi["exogenous_variable"].tolist() == [
        "n/a",
        "I:SPX",
        "I:VIX",
        "yield_3_month",
    ]
    assert forecast_skill_rows(df, "GLD")["n_evaluated"].tolist() == [248]


@pytest.mark.parametrize(
    "text, message",
    [
        ("ticker,exogenous_variable\nXBI,n/a\n", "missing column"),
        (
            "ticker,exogenous_variable,ar_p,ma_q,order_share,relative_mae,n_evaluated\n",
            "has no rows",
        ),
        (
            "ticker,exogenous_variable,ar_p,ma_q,order_share,relative_mae,n_evaluated\n"
            "XBI,,1,0,0.5,1.0,250\n",
            "empty `exogenous_variable`",
        ),
        (
            "ticker,exogenous_variable,ar_p,ma_q,order_share,relative_mae,n_evaluated\n"
            "XBI,n/a,1.5,0,0.5,1.0,250\n",
            "`ar_p` is not numeric",
        ),
        (
            "ticker,exogenous_variable,ar_p,ma_q,order_share,relative_mae,n_evaluated\n"
            "XBI,n/a,1,0,0.5,n/a,250\n",
            "`relative_mae` is not numeric",
        ),
        (
            "ticker,exogenous_variable,ar_p,ma_q,order_share,relative_mae,n_evaluated\n"
            "XBI,n/a,1,0,0.5,1.0,\n",
            "empty `n_evaluated`",
        ),
    ],
)
def test_load_forecast_skill_rejects_bad_files(tmp_path, text, message):
    with pytest.raises(DataLoadError, match=message):
        load_forecast_skill(write_csv(tmp_path / "s.csv", text))


def test_load_forecast_skill_missing_file(tmp_path):
    with pytest.raises(DataLoadError):
        load_forecast_skill(str(tmp_path / "absent.csv"))


def test_forecast_tickers_with_both_column_sets():
    columns = [
        "GLD_arima",
        "GLD_arima_p",
        "GLD_arimax",
        "GLD_arimax_p",
        "GLD_naive",
        "GLD",
        # An ARIMAX forecast alone does not make a ticker.
        "QQQ_arimax",
        "QQQ",
    ]
    assert forecast_tickers(columns) == ["GLD"]


# all_forecasts.csv, contract v58: one more ARIMAX model per exogenous
# variable. GLD_arimax_vix's orders differ from GLD_arimax's on every row.
V58_FORECASTS_CSV = (
    "pred_date,GLD_arima,GLD_arima_p,GLD_arima_d,GLD_arima_q,"
    "GLD_arimax,GLD_arimax_p,GLD_arimax_d,GLD_arimax_q,"
    "GLD_arimax_vix,GLD_arimax_vix_p,GLD_arimax_vix_d,GLD_arimax_vix_q,"
    "GLD_naive,GLD\n"
    "2026-10-07,300.0,1,1,1,300.5,0,1,0,300.7,1,1,1,299.0,301.0\n"
    "2026-10-08,302.0,1,1,0,301.1,0,1,0,,,,,301.0,\n"
)


def test_v58_arimax_models_by_exact_column_name(tmp_path):
    path = write_csv(tmp_path / "f.csv", V58_FORECASTS_CSV)
    df = load_forecasts(path, ["arimax", "arimax_vix"])
    assert forecast_tickers(df.columns) == ["GLD"]
    assert arimax_column(df, "GLD", "arimax_vix") == "GLD_arimax_vix"
    assert arimax_column(df, "GLD", "arimax_yield3m") is None
    assert df["GLD_arimax_vix"].dtype == float
    assert str(df["GLD_arimax_vix_p"].dtype) == "Int64"
    first = pd.Timestamp("2026-10-07")
    vix = arimax_orders(df, "GLD", "arimax_vix").loc[first]
    assert (vix["p"], vix["d"], vix["q"]) == (1, 1, 1)
    spx = arimax_orders(df, "GLD").loc[first]
    assert (spx["p"], spx["d"], spx["q"]) == (0, 1, 0)
    # Empty only where its own variable was missing.
    second = pd.Timestamp("2026-10-08")
    assert pd.isna(df.loc[second, "GLD_arimax_vix"])
    assert df.loc[second, "GLD_arimax"] == 301.1


def test_malformed_arimax_columns_are_dropped(tmp_path):
    text = (
        "pred_date,GLD_arima,GLD_arimax,GLD_arimax_p,GLD\n"
        "2026-10-07,300,abc,0.5,301\n"
    )
    df = load_forecasts(write_csv(tmp_path / "f.csv", text))
    assert "GLD_arimax" not in df.columns
    assert "GLD_arimax_p" not in df.columns
    assert forecast_tickers(df.columns) == ["GLD"]


def test_pre_v18_orders_without_d(tmp_path):
    text = "pred_date,GLD_arima,GLD_arima_p,GLD_arima_q,GLD\n2026-10-07,300,1,0,301\n"
    df = load_forecasts(write_csv(tmp_path / "f.csv", text))
    orders = arima_orders(df, "GLD").iloc[0]
    assert orders["p"] == 1 and orders["q"] == 0 and pd.isna(orders["d"])


def test_malformed_optional_columns_are_dropped(tmp_path):
    text = (
        "pred_date,GLD_arima,GLD_arima_p,GLD_naive,GLD\n"
        "2026-10-07,300,1.5,abc,301\n"
    )
    df = load_forecasts(write_csv(tmp_path / "f.csv", text))
    # Non-whole order and non-numeric naive value: both ignored, file still loads.
    assert "GLD_arima_p" not in df.columns
    assert "GLD_naive" not in df.columns
    assert forecast_tickers(df.columns) == ["GLD"]


# all_forecasts_metadata.yml (contract v21, with v24 values)


def v24_forecasts_metadata() -> dict:
    """
    Return an all_forecasts_metadata.yml document based on the contract v24
    example (a one-year training window and the lowest-BIC order rule), with
    lowercase ticker keys, a null metric, and an unknown key.
    """
    return {
        "evaluation_window": {
            "end_date": "2026-10-08",
            "start_date": "2026-09-10",
            "target_trading_days": 20,
        },
        "forecast_window": {
            "forecast_date": "2026-10-09",
            "horizon_trading_days": 1,
            "training_window_end_date": "2026-10-08",
            "training_window_returns": 251,
            "training_window_start_date": "2025-10-07",
        },
        "models": {
            "arima": {
                "d": 1,
                "description": "ARIMA(p, 0, q) on daily log returns",
                "order_selection": "lowest BIC, each candidate order fit once on "
                "the whole training window",
                "order_selection_subwindow_returns": 251,
                "order_selection_tie_break": "fewer parameters (p + q), then lower p",
            },
            "naive": {"description": "the most recent observed close (random walk)"},
        },
        "ticker_metrics": {
            "gld": {
                "arima": {
                    "directional_accuracy": 0.55,
                    "mae": 1.21,
                    "mape": 1.32,
                    "n_directional": 20,
                    "rmse": 1.52,
                },
                "evaluation_end_date": "2026-10-08",
                "evaluation_start_date": "2026-09-10",
                "n_evaluated": 20,
                "naive": {"mae": 1.25, "mape": 1.37, "rmse": 1.58},
                "relative_mae": 0.968,
                "skill": 0.032,
            },
            "nvda": {
                "arima": {"directional_accuracy": None, "mae": 2.0, "n_directional": 0},
                "n_evaluated": 19,
                "naive": {"mae": 2.5},
                "relative_mae": 0.8,
                "skill": None,
            },
        },
        "units": {
            "directional_accuracy": "fraction",
            "mae": "usd_per_share",
            "mape": "percent",
            "relative_mae": "ratio",
            "rmse": "usd_per_share",
            "skill": "ratio",
        },
        "some_future_key": [1, 2, 3],
    }


def test_forecasts_metadata_loads(tmp_path):
    fm = load_forecasts_metadata(write_yaml(tmp_path / "fm.yml", v24_forecasts_metadata()))
    assert fm.forecast_date == "2026-10-09"
    assert fm.training_window_end_date == "2026-10-08"
    assert fm.training_window_returns == 251
    assert fm.target_trading_days == 20
    assert fm.arima_order_selection.startswith("lowest BIC")
    assert fm.arima_order_selection_tie_break == "fewer parameters (p + q), then lower p"
    gld = fm.metrics_for("GLD")  # uppercase lookup of a lowercase key
    assert gld.arima.rmse == 1.52
    assert gld.naive.mape == 1.37
    assert gld.arima.n_directional == 20
    assert gld.skill == 0.032


def test_forecasts_metadata_nulls_and_missing_values(tmp_path):
    fm = load_forecasts_metadata(write_yaml(tmp_path / "fm.yml", v24_forecasts_metadata()))
    nvda = fm.metrics_for("nvda")
    assert nvda.arima.directional_accuracy is None
    assert nvda.skill is None
    assert nvda.arima.rmse is None  # key absent
    assert nvda.evaluation_start_date is None
    assert fm.metrics_for("QQQ") is None


def v55_forecasts_metadata() -> dict:
    """
    Return the v24-based document with the contract v55 ARIMAX blocks:
    models.arimax and an arimax block for gld only (nvda has none). Its
    vs_arima ratio deliberately differs from arimax.mae / arima.mae, to
    show the value is read, not computed.
    """
    document = v24_forecasts_metadata()
    document["models"]["arimax"] = {
        "d": 1,
        "description": "regression of daily log returns on lagged exogenous "
        "variables with ARMA(p, q) errors",
        "excluded_orders": [],
        "exogenous_variables": [
            {
                "lag_sessions": 1,
                "source": "massive",
                "symbol": "I:SPX",
                "transform": "log_return",
            }
        ],
        "fit_returns": 250,
    }
    document["ticker_metrics"]["gld"]["arimax"] = {
        "directional_accuracy": 0.54,
        "mae": 1.22,
        "mape": 1.33,
        "n_directional": 19,
        "n_evaluated": 19,
        "rmse": 1.53,
        "vs_arima": {"relative_mae": 1.004, "skill": -0.004},
        "vs_naive": {"relative_mae": 0.976, "skill": 0.024},
    }
    return document


def test_forecasts_metadata_loads_v55_arimax(tmp_path):
    fm = load_forecasts_metadata(write_yaml(tmp_path / "fm.yml", v55_forecasts_metadata()))
    gld = fm.metrics_for("GLD")
    arimax = gld.arimax_models["arimax"]
    assert arimax.n_evaluated == 19
    assert arimax.metrics.mae == 1.22
    assert arimax.metrics.directional_accuracy == 0.54
    assert arimax.vs_naive.skill == 0.024
    # Read as published, not arimax.mae / arima.mae (1.22 / 1.21 = 1.008).
    assert arimax.vs_arima.relative_mae == 1.004
    assert arimax.vs_arima.skill == -0.004
    # ARIMA's own numbers are unchanged.
    assert gld.relative_mae == 0.968
    assert fm.metrics_for("nvda").arimax_models == {}
    assert list(fm.arimax_models) == ["arimax"]
    [variable] = fm.arimax_models["arimax"]
    assert variable.symbol == "I:SPX"
    assert variable.transform == "log_return"
    assert variable.lag_sessions == 1


def test_forecasts_metadata_arimax_absent_before_v55(tmp_path):
    fm = load_forecasts_metadata(write_yaml(tmp_path / "fm.yml", v24_forecasts_metadata()))
    assert fm.metrics_for("gld").arimax_models == {}
    assert fm.arimax_models == {}
    assert arimax_model_keys(fm) == ["arimax"]
    assert arimax_model_keys(None) == ["arimax"]


@pytest.mark.parametrize(
    "bad_block",
    ["not a mapping", {"mae": "abc"}, {"vs_arima": {"skill": "x"}}],
)
def test_forecasts_metadata_ignores_malformed_arimax(tmp_path, bad_block):
    document = v55_forecasts_metadata()
    document["ticker_metrics"]["gld"]["arimax"] = bad_block
    fm = load_forecasts_metadata(write_yaml(tmp_path / "fm.yml", document))
    gld = fm.metrics_for("gld")
    assert "arimax" not in gld.arimax_models
    assert gld.relative_mae == 0.968  # the rest of the file still loads


def test_forecasts_metadata_ignores_malformed_regressors(tmp_path):
    document = v55_forecasts_metadata()
    document["models"]["arimax"]["exogenous_variables"] = "I:SPX"
    fm = load_forecasts_metadata(write_yaml(tmp_path / "fm.yml", document))
    # The model is still offered, without regressors to name.
    assert fm.arimax_models == {"arimax": []}
    document["models"]["arimax"]["exogenous_variables"] = [{"lag_sessions": 1}]
    fm = load_forecasts_metadata(write_yaml(tmp_path / "fm2.yml", document))
    assert fm.arimax_models == {"arimax": []}  # no symbol to name


def v58_forecasts_metadata() -> dict:
    """
    Return the v55 document with the contract v58 models: arimax_vix and
    arimax_yield3m, each with one regressor, written before `arimax` to
    show "arimax" still comes first. gld has an arimax_vix block only.
    """
    document = v55_forecasts_metadata()
    models = document["models"]
    for key, symbol, transform, lag in (
        ("arimax_yield3m", "yield_3_month", "difference", 2),
        ("arimax_vix", "I:VIX", "log_level", 1),
    ):
        models[key] = {
            **models["arimax"],
            "exogenous_variables": [
                {
                    "lag_sessions": lag,
                    "source": "massive",
                    "symbol": symbol,
                    "transform": transform,
                }
            ],
        }
    document["models"] = {
        "arimax_yield3m": models.pop("arimax_yield3m"),
        "arimax_vix": models.pop("arimax_vix"),
        **models,
        # Not a model key: an order column suffix would be ambiguous.
        "arimax_p": {"exogenous_variables": []},
    }
    document["ticker_metrics"]["gld"]["arimax_vix"] = {
        "mae": 1.20,
        "n_evaluated": 17,
        "vs_arima": {"relative_mae": 0.991, "skill": 0.009},
        "vs_naive": {"relative_mae": 0.96, "skill": 0.04},
    }
    return document


def test_forecasts_metadata_loads_v58_models(tmp_path):
    # Written unsorted (write_yaml sorts keys), so the models come before
    # "arimax" in the file and the order rule is tested.
    path = tmp_path / "fm.yml"
    with open(path, "w", encoding="utf-8") as file:
        yaml.safe_dump(v58_forecasts_metadata(), file, sort_keys=False)
    fm = load_forecasts_metadata(str(path))
    assert list(fm.arimax_models) == ["arimax", "arimax_yield3m", "arimax_vix"]
    assert arimax_model_keys(fm) == ["arimax", "arimax_yield3m", "arimax_vix"]
    [vix] = fm.arimax_models["arimax_vix"]
    assert (vix.symbol, vix.transform, vix.lag_sessions) == ("I:VIX", "log_level", 1)
    gld = fm.metrics_for("gld")
    assert set(gld.arimax_models) == {"arimax", "arimax_vix"}
    assert gld.arimax_models["arimax_vix"].n_evaluated == 17
    assert gld.arimax_models["arimax_vix"].vs_naive.relative_mae == 0.96


def test_forecasts_metadata_order_selection_is_optional(tmp_path):
    # Files before v23 have no tie-break; any file may lack the rule.
    document = v24_forecasts_metadata()
    del document["models"]["arima"]["order_selection_tie_break"]
    fm = load_forecasts_metadata(write_yaml(tmp_path / "fm.yml", document))
    assert fm.arima_order_selection is not None
    assert fm.arima_order_selection_tie_break is None

    del document["models"]
    fm = load_forecasts_metadata(write_yaml(tmp_path / "fm2.yml", document))
    assert fm.arima_order_selection is None
    assert fm.arima_order_selection_tie_break is None


def test_forecasts_metadata_rejects_wrong_units(tmp_path):
    document = v24_forecasts_metadata()
    document["units"]["mape"] = "fraction"
    path = write_yaml(tmp_path / "fm.yml", document)
    with pytest.raises(DataLoadError, match="mape"):
        load_forecasts_metadata(path)


def test_forecasts_metadata_requires_ticker_metrics(tmp_path):
    document = v24_forecasts_metadata()
    del document["ticker_metrics"]
    path = write_yaml(tmp_path / "fm.yml", document)
    with pytest.raises(DataLoadError, match="ticker_metrics"):
        load_forecasts_metadata(path)


def test_forecasts_metadata_non_numeric_metric(tmp_path):
    document = v24_forecasts_metadata()
    document["ticker_metrics"]["gld"]["arima"]["rmse"] = "big"
    path = write_yaml(tmp_path / "fm.yml", document)
    with pytest.raises(DataLoadError, match="ticker_metrics.gld.arima.rmse"):
        load_forecasts_metadata(path)


def test_forecasts_metadata_missing_file(tmp_path):
    with pytest.raises(DataLoadError, match="not available"):
        load_forecasts_metadata(str(tmp_path / "missing.yml"))


def test_folder_date_warnings_forecasts_metadata(tmp_path):
    forecasts = load_forecasts(write_csv(tmp_path / "f.csv", FORECASTS_CSV))
    fm = load_forecasts_metadata(write_yaml(tmp_path / "fm.yml", v24_forecasts_metadata()))
    # Folder 2026-10-08: actuals through 10-08, training window ends 10-08,
    # and the live forecast is for 10-09 in both files.
    assert folder_date_warnings("2026-10-08", None, forecasts, fm) == []

    document = v24_forecasts_metadata()
    document["forecast_window"]["forecast_date"] = "2026-10-10"
    document["forecast_window"]["training_window_end_date"] = "2026-10-07"
    other = load_forecasts_metadata(write_yaml(tmp_path / "fm2.yml", document))
    warnings = folder_date_warnings("2026-10-08", None, forecasts, other)
    assert len(warnings) == 2
    assert all("all_forecasts_metadata.yml" in warning for warning in warnings)


BACKTEST_DAILY_CSV = """date,max_sharpe_daily_return,equal_weight_daily_return,max_sharpe_wealth,equal_weight_wealth,unknown
2026-10-07,,,1.0,1.0,x
2026-10-09,0.5,-0.2,1.01,0.998,x
2026-10-08,0.5,0.0,1.005,1.0,x
"""


def v38_backtest_metadata() -> dict:
    """
    Return a contract v38 portfolio_backtest_metadata.yml document that
    agrees with v7_metadata(), plus an unknown key that readers must ignore.
    """
    return {
        "annualization": {"method": "compounded", "periods_per_year": 252},
        "assumptions": {"fallback": "rebalance to the previous target weights"},
        "evaluation_window": {
            "end_date": "2026-10-09",
            "initial_wealth_date": "2026-10-07",
            "start_date": "2026-10-08",
            "trading_days": 2,
        },
        "final_optimization": {
            "annualized_return": 34.34,
            "date": "2026-10-09",
            "risk": 12.44,
            "sharpe_ratio": 2.435,
        },
        "metrics": {
            "equal_weight": {
                "cagr": -20.0,
                "cumulative_return": -0.2,
                "max_drawdown": -0.2,
            },
            "max_sharpe": {
                "cagr": 14.6,
                "cumulative_return": 3.3,
                "max_drawdown": -6.1,
            },
        },
        "rebalances": [{"date": "2026-10-07", "status": "optimized"}],
        "schedule": {
            "fallback_count": 0,
            "rebalance_count": 1,
            "rebalance_interval_sessions": 2,
            "training_window_returns": 252,
        },
        "units": {
            "cagr": "percent",
            "cumulative_return": "percent",
            "max_drawdown": "percent",
            "wealth": "usd",
        },
        "some_future_key": {"ignored": True},
    }


def test_load_backtest_daily(tmp_path):
    daily = load_backtest_daily(write_csv(tmp_path / "d.csv", BACKTEST_DAILY_CSV))
    # Sorted by date, with only the wealth columns kept.
    assert list(daily.columns) == [
        BACKTEST_MAX_SHARPE_WEALTH,
        BACKTEST_EQUAL_WEIGHT_WEALTH,
    ]
    assert [day.date().isoformat() for day in daily.index] == [
        "2026-10-07",
        "2026-10-08",
        "2026-10-09",
    ]
    assert daily[BACKTEST_MAX_SHARPE_WEALTH].iloc[0] == 1.0
    assert daily[BACKTEST_EQUAL_WEIGHT_WEALTH].iloc[-1] == 0.998


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "readable CSV"),
        ("day,max_sharpe_wealth,equal_weight_wealth\n2026-10-07,1,1\n", "`date` column"),
        ("date,max_sharpe_wealth,equal_weight_wealth\nsoon,1,1\n", "`date` column"),
        ("date,max_sharpe_wealth\n2026-10-07,1\n", "equal_weight_wealth"),
        ("date,max_sharpe_wealth,equal_weight_wealth\n2026-10-07,a,1\n", "not numeric"),
        ("date,max_sharpe_wealth,equal_weight_wealth\n2026-10-07,,1\n", "empty wealth"),
        ("date,max_sharpe_wealth,equal_weight_wealth\n", "no rows"),
    ],
)
def test_load_backtest_daily_rejects_bad_files(tmp_path, text, message):
    with pytest.raises(DataLoadError, match=message):
        load_backtest_daily(write_csv(tmp_path / "d.csv", text))


def test_load_backtest_daily_missing_file(tmp_path):
    with pytest.raises(DataLoadError, match="not available"):
        load_backtest_daily(str(tmp_path / "missing.csv"))


def test_load_backtest_metadata(tmp_path):
    m = load_backtest_metadata(write_yaml(tmp_path / "b.yml", v38_backtest_metadata()))
    assert m.initial_wealth_date == "2026-10-07"
    assert m.start_date == "2026-10-08"
    assert m.end_date == "2026-10-09"
    assert (m.trading_days, m.rebalance_interval_sessions) == (2, 2)
    assert (m.training_window_returns, m.rebalance_count) == (252, 1)
    assert m.fallback_count == 0
    assert m.max_sharpe.cagr == 14.6
    assert m.max_sharpe.cumulative_return == 3.3
    assert m.max_sharpe.max_drawdown == -6.1
    assert m.equal_weight.cagr == -20.0
    assert m.equal_weight.cumulative_return == -0.2
    assert m.equal_weight.max_drawdown == -0.2
    assert m.fallback_assumption == "rebalance to the previous target weights"
    assert m.final_optimization.point.risk == 12.44


def v42_backtest_metadata() -> dict:
    """
    Return a portfolio_backtest_metadata.yml document with the contract v42
    realized volatility of both portfolios.
    """
    document = v38_backtest_metadata()
    document["metrics"]["max_sharpe"]["annualized_volatility"] = 11.5
    document["metrics"]["equal_weight"]["annualized_volatility"] = 12.7
    document["units"]["annualized_volatility"] = "percent_per_year"
    return document


def test_load_backtest_metadata_volatility(tmp_path):
    m = load_backtest_metadata(write_yaml(tmp_path / "b.yml", v42_backtest_metadata()))
    assert m.max_sharpe.annualized_volatility == 11.5
    assert m.equal_weight.annualized_volatility == 12.7


def test_load_backtest_metadata_before_v42_has_no_volatility(tmp_path):
    m = load_backtest_metadata(write_yaml(tmp_path / "b.yml", v38_backtest_metadata()))
    assert m.max_sharpe.annualized_volatility is None
    assert m.equal_weight.annualized_volatility is None


def test_load_backtest_metadata_ignores_bad_volatility(tmp_path):
    wrong_units = v42_backtest_metadata()
    wrong_units["units"]["annualized_volatility"] = "percent_per_day"
    m = load_backtest_metadata(write_yaml(tmp_path / "b.yml", wrong_units))
    assert m.max_sharpe.annualized_volatility is None
    assert m.max_sharpe.cagr == 14.6

    not_a_number = v42_backtest_metadata()
    not_a_number["metrics"]["max_sharpe"]["annualized_volatility"] = "high"
    m = load_backtest_metadata(write_yaml(tmp_path / "b2.yml", not_a_number))
    assert m.max_sharpe.annualized_volatility is None
    assert m.equal_weight.annualized_volatility == 12.7


def test_load_backtest_metadata_before_v38(tmp_path):
    document = v38_backtest_metadata()
    del document["final_optimization"]
    del document["assumptions"]
    m = load_backtest_metadata(write_yaml(tmp_path / "b.yml", document))
    assert m.final_optimization is None
    assert m.fallback_assumption is None


def test_load_backtest_metadata_ignores_malformed_final_optimization(tmp_path):
    document = v38_backtest_metadata()
    del document["final_optimization"]["risk"]
    m = load_backtest_metadata(write_yaml(tmp_path / "b.yml", document))
    assert m.final_optimization is None
    assert m.max_sharpe.cagr == 14.6


def test_load_backtest_metadata_rejects_wrong_annualization(tmp_path):
    document = v38_backtest_metadata()
    document["annualization"]["method"] = "arithmetic"
    with pytest.raises(DataLoadError, match="annualization"):
        load_backtest_metadata(write_yaml(tmp_path / "b.yml", document))


def test_load_backtest_metadata_rejects_wrong_units(tmp_path):
    document = v38_backtest_metadata()
    document["units"]["max_drawdown"] = "fraction"
    with pytest.raises(DataLoadError, match="expected `percent`"):
        load_backtest_metadata(write_yaml(tmp_path / "b.yml", document))


def test_load_backtest_metadata_requires_metrics(tmp_path):
    document = v38_backtest_metadata()
    del document["metrics"]["max_sharpe"]["cagr"]
    with pytest.raises(DataLoadError, match="metrics.max_sharpe.cagr"):
        load_backtest_metadata(write_yaml(tmp_path / "b.yml", document))


# ---------------------------------------------------------------------------
# ticker_names.yml (contract v56)
# ---------------------------------------------------------------------------


def test_load_ticker_names(tmp_path):
    # The contract's example: tickers and an exogenous variable with a colon.
    path = tmp_path / "ticker_names.yml"
    path.write_text(
        "I:SPX: Standard & Poor's 500 (indices)\n"
        "NVDA: NVIDIA Corp (Common Stock)\n"
        "VOO: Vanguard S&P 500 ETF (Exchange-Traded Fund)\n",
        encoding="utf-8",
    )
    assert load_ticker_names(str(path)) == {
        "I:SPX": "Standard & Poor's 500 (indices)",
        "NVDA": "NVIDIA Corp (Common Stock)",
        "VOO": "Vanguard S&P 500 ETF (Exchange-Traded Fund)",
    }


def test_load_ticker_names_skips_malformed_entries(tmp_path):
    path = write_yaml(
        tmp_path / "ticker_names.yml",
        {"XLE": "Energy Select Sector SPDR Fund (Exchange-Traded Fund)", "QQQ": "", "FXE": 3},
    )
    assert load_ticker_names(path) == {
        "XLE": "Energy Select Sector SPDR Fund (Exchange-Traded Fund)"
    }


def test_load_ticker_names_missing_file(tmp_path):
    with pytest.raises(DataLoadError, match="not available"):
        load_ticker_names(str(tmp_path / "ticker_names.yml"))


def test_load_ticker_names_rejects_non_mapping(tmp_path):
    path = write_yaml(tmp_path / "ticker_names.yml", ["XLE", "QQQ"])
    with pytest.raises(DataLoadError, match="not a YAML mapping"):
        load_ticker_names(path)


def test_final_optimization_agrees(tmp_path):
    metadata = load_optimization_metadata(write_yaml(tmp_path / "m.yml", v7_metadata()))
    backtest = load_backtest_metadata(
        write_yaml(tmp_path / "b.yml", v38_backtest_metadata())
    )
    assert final_optimization_agrees(metadata, backtest)

    other_run = v38_backtest_metadata()
    other_run["final_optimization"]["sharpe_ratio"] = 2.6
    assert not final_optimization_agrees(
        metadata, load_backtest_metadata(write_yaml(tmp_path / "b2.yml", other_run))
    )
    other_date = v38_backtest_metadata()
    other_date["final_optimization"]["date"] = "2026-10-08"
    assert not final_optimization_agrees(
        metadata, load_backtest_metadata(write_yaml(tmp_path / "b3.yml", other_date))
    )
    # Files before v38 have nothing to compare.
    before_v38 = v38_backtest_metadata()
    del before_v38["final_optimization"]
    assert final_optimization_agrees(
        metadata, load_backtest_metadata(write_yaml(tmp_path / "b4.yml", before_v38))
    )


def test_folder_date_warnings_backtest(tmp_path):
    backtest = load_backtest_metadata(
        write_yaml(tmp_path / "b.yml", v38_backtest_metadata())
    )
    daily = load_backtest_daily(write_csv(tmp_path / "d.csv", BACKTEST_DAILY_CSV))
    assert folder_date_warnings("2026-10-09", None, None, None, backtest, daily) == []
    warnings = folder_date_warnings("2026-10-08", None, None, None, backtest, daily)
    assert len(warnings) == 2
    assert "portfolio_backtest_metadata.yml" in warnings[0]
    assert "portfolio_backtest_daily.csv" in warnings[1]
