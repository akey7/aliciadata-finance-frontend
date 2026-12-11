# Dashboard Guide

This guide explains how to read **AliciaData Finance**, the dashboard at [https://aliciadata.com](https://aliciadata.com). It walks through the page from top to bottom: what each control selects, what each plot and table shows, and which direction is better for each metric.

The dashboard only displays results. A separate backend computes every optimization, back test, forecast, and metric, and publishes the results by date; the dashboard downloads and displays them.

This guide deliberately stays brief on methods. For how the results are computed, how the metrics are defined, why the methods were chosen, and their limitations and future directions, see the **[Methods and Results](https://akey7.github.io/posts/aliciadata-finance/)** document.

## Other documentation

- **[README](../README.md):** a short overview of the project, with links to the live dashboard and the backend repository.
- **[Architecture and Installation](ARCHITECTURE_AND_INSTALLATION.md):** how the app is built, configured, tested, and deployed, for engineers who want to run or change it.
- **[Interface Contract](INTERFACE_CONTRACT.md):** the exact files, fields, and units the backend publishes and the dashboard reads.
- **[Methods and Results](https://akey7.github.io/posts/aliciadata-finance/)** (external): the full discussion of methods, metrics, results, and limitations.

## Layout of the page

The dashboard is a single page, read from top to bottom:

1. **AliciaData Finance:** links to this guide and to the Methods and Results document, then the date selector, the information about and names of individual assets, and when the selected date was computed.
2. **Portfolio Optimization:**
   - **Historical Performance Back Test:** how an optimized portfolio did over about the last year of trading days, compared with an equal-weight baseline.
   - **Latest Optimization:** the optimized portfolios estimated from the most recent data.
3. **Timeseries Analysis:** two kinds of one-day-ahead price forecasts for one ticker, ARIMA and ARIMAX, compared with a naive baseline forecast and with each other.

Both sections answer the same kind of question: **does the model do better than a simple baseline?** In Portfolio Optimization the baseline is a portfolio that holds every ticker in equal amounts. In Timeseries Analysis it is a forecast that tomorrow's close equals today's.

## Selecting a date

![The top of the page: the AliciaData Finance title, the line linking to the dashboard documentation and to the full explanation of methods and results, the "Trading day selection" title, and the "Data as of (NYSE trading day)" date dropdown](images/dashboard-guide/01-date-selector.png)

The line under the title links to this guide and to the [Methods and Results](https://akey7.github.io/posts/aliciadata-finance/) document.

The **Data as of (NYSE trading day)** dropdown selects which backend run the whole page shows. Each entry is the last trading day of price data in that run, shown with its weekday, such as `2026-11-06 (Fri)`. The newest date is selected when the page opens, and older dates stay available for comparison.

Changing the date reloads **both** sections from that date's results, so everything on the page always comes from the same run. The dates are NYSE trading days, so weekends and market holidays are skipped. A new date is normally added each trading evening, after the market closes, but an update can be missed, so the newest date may be a few days old. Check this dropdown to see how current the data is.

Every date's results use only the prices up to that day, as if the data ended then, so you can step back through the dates to see how the results changed over time. The collapsed **About this date's data...** accordion under the dropdown says when the selected date was computed.

### Information about and names of individual assets

![The opened individual assets accordion: a table of tickers with their full names, annualized return, and annualized volatility](images/dashboard-guide/02-individual-assets.png)

This collapsed accordion lists every ticker in the selected run, each held on its own. These are the same tickers that are optimized in Portfolio Optimization and forecast in Timeseries Analysis.

The **Name** column, second in the table, gives each ticker's full name and, in parentheses, what kind of security it is, such as an exchange-traded fund or a common stock. Use it to see what a short ticker symbol stands for. The names come from the market data provider and are fetched when the backend computes each date. The column appears only for dates whose results include the names. Older dates show the table without it.

Each ticker also has its **annualized return (%)** (higher is better) and **annualized volatility (σ, %)** (lower is better). Click a column header to sort by it. The table helps explain where the portfolios in the Latest Optimization plot sit.

### Why you cannot choose your own tickers

Neither the date dropdown nor the ticker dropdown (see "Timeseries Analysis") lets you type in a ticker of your own. **This is a deliberate design choice.** The set of tickers is configured separately in the backend, which computes every result from that fixed set ahead of time. Because each run's inputs are fixed and recorded, the results shown for any date can be reproduced exactly. The dashboard only displays them; it does not compute new ones on request.

## Portfolio Optimization

This section compares an optimized portfolio, the **maximum Sharpe ratio portfolio** (labeled "Max Sharpe"), with a naive **equal-weight baseline** that simply holds every ticker in equal amounts. For how the two are constructed and compared, see the [Methods and Results](https://akey7.github.io/posts/aliciadata-finance/) document.

### Historical Performance Back Test

![The Historical Performance Back Test heading with its date range of about a year. On the left, the blue Max Sharpe Portfolio cards and the gray Equal-Weight Baseline Portfolio cards (Cumulative Return, CAGR, Max Drawdown, and Annualized Volatility (realized)), with the note below them. On the right, a diagram of the rolling optimization: each optimization, labeled "250 days", is followed by a short out-of-sample period, and each one starts later than the one before](images/dashboard-guide/03-backtest-cards.png)

The heading shows the period the back test covers. Over that period, the max Sharpe portfolio was periodically re-optimized using only the data available at each point in time, and the baseline was periodically reset to equal weights. The results are out of sample: each portfolio is scored on days that came after the data it was built from.

The diagram beside the cards shows this schedule. Each bar is one optimization: the blue part is the previous trading year or so of data it uses (the exact window for the selected date is in the accordion below the weights table), and the orange part is the out-of-sample days that follow, during which the portfolio is held. The next optimization starts later and again uses only the data available at that point.

Each portfolio has a row of cards. The blue cards are the max Sharpe portfolio, and the gray cards are the equal-weight baseline:

| Card | Better when |
| --- | --- |
| **Cumulative Return** | Higher |
| **CAGR** | Higher |
| **Max Drawdown** | Closer to 0% |
| **Annualized Volatility (realized)** | Lower |

Cumulative return is the main comparison. Over a back test of about a year, CAGR comes out close to cumulative return. The note below the cards states how many daily returns the metrics were calculated from. The volatility card appears only for dates whose results include it.

![The Growth of $1 plot over about a year: the value of $1 invested in the max Sharpe portfolio (blue) and the equal-weight baseline (gray) at each market close](images/dashboard-guide/04-growth-of-1.png)

The **Growth of $1** plot shows what $1 invested in each portfolio at the start of the period was worth at each later market close. The blue line is the max Sharpe portfolio and the gray line is the equal-weight baseline, so the plot compares the optimized portfolio against the naive baseline day by day. A line that ends higher grew more over the period. Hover over the plot to see the trading day and each portfolio's value.

### Latest Optimization

![The Mean–Variance Portfolio Optimization plot: random portfolios, the efficient frontier, the capital allocation line, and the marked portfolios, with the legend](images/dashboard-guide/05-portfolio-optimization-plot.png)

This part shows the portfolios estimated from the price history ending on the selected date. The line under the heading gives the dates of that price history.

The **Mean–Variance Portfolio Optimization** plot places portfolios by their annualized volatility (horizontal axis, lower is better) and annualized expected return (vertical axis, higher is better), so portfolios further **up and to the left** are better:

- **Random portfolios** (the cloud of points): portfolios drawn at random under the same rules as the optimizer. They are centered on the equal-weight portfolio, so the cloud shows roughly where the naive baseline and portfolios like it sit.
- **Efficient frontier** (the curve): the highest expected return available at each level of volatility.
- **Max Sharpe ratio portfolio:** the portfolio with the best return for its volatility, after subtracting the risk-free rate.
- **Minimum variance portfolio:** the portfolio with the lowest volatility.
- **Maximum return portfolio**, shown for dates whose results include it: the portfolio with the highest expected return.
- **Capital allocation line:** the line from the risk-free rate (given in the legend) to the max Sharpe ratio portfolio. A steeper line means more return per unit of volatility.

Comparing the marked portfolios with the cloud shows how far the optimized portfolios are from portfolios like the naive baseline.

![The Latest Optimization Weights table: each ticker's weight in the max Sharpe, minimum variance, and maximum return portfolios](images/dashboard-guide/06-latest-weights.png)

The **Latest Optimization Weights** table gives each ticker's share of each portfolio, in percent: **Max Sharpe (NLP) Weight**, **Min Variance (QP) Weight**, and, when available, **Max Return (LP) Weight**. The abbreviation in each column name is the type of optimization problem that portfolio solves (nonlinear, quadratic, or linear program), which the accordion below also explains. Each portfolio's weights add up to 100%. A weight of 0.00% means the portfolio does not hold that ticker.

The collapsed **Portfolio optimization, random sampling, and back testing assumptions...** accordion lists the settings behind this section's results. For the methods themselves, see the [Methods and Results](https://akey7.github.io/posts/aliciadata-finance/) document.

## Timeseries Analysis

This section compares two kinds of one-day-ahead price forecasts with a **naive forecast**, which predicts that each day's close equals the most recent close before it:

- **ARIMA** forecasts each ticker from its own past prices.
- **ARIMAX** is the same kind of model with one or more outside series added as regressors, each taken from a day before the forecast (currently the previous trading day's return of a market index, named in the accordion by its data symbol followed by its full name, such as "I:SPX (Standard & Poor's 500 (indices))"). Comparing ARIMAX with ARIMA shows whether those extra inputs helped.

A model adds value only when its errors are smaller than the naive forecast's. For how the forecasts are made and compared, see the [Methods and Results](https://akey7.github.io/posts/aliciadata-finance/) document.

### Choosing a ticker

The **Ticker** dropdown selects which ticker the plot and the accuracy metrics show. It lists only the tickers in the selected date's results. As explained in "Why you cannot choose your own tickers", other tickers cannot be entered.

### Forecast accuracy

![The top of Timeseries Analysis. On the left, the Ticker dropdown and the Forecast accuracy table comparing the ARIMA and naive forecasts. On the right, a diagram of the walk-forward fitting (each fit, labeled "250 days", is scored on the next day, and each one starts a day later than the one before). Below them, side by side, the gray ARIMA vs. naive panel (relative MAE and skill) and the gray ARIMAX vs. naive and ARIMA panel (relative MAE and skill against each, and the number of days scored)](images/dashboard-guide/08-forecast-accuracy.png)

The diagram on the right shows how the forecasts are made. Each bar is one fit: the blue part is the previous trading year or so of closes the model is fitted on (the exact window for the selected date is in the accordion below the plot), and the orange part is the next day, the one it forecasts and is scored on. The window then moves forward one day for the next fit. ARIMA and ARIMAX are both fitted this way, on the same windows.

The **Forecast accuracy** table scores the ARIMA and naive forecasts on the same recent trading days, side by side. The line above it gives the number of days and their dates. These are the same trading days as the back test in Portfolio Optimization, about a year ending on the selected date. Their lengths are set separately, though, so the back test's accordion checks and says whether the two cover the same days.

| Metric | Units | Better when |
| --- | --- | --- |
| **RMSE** | Dollars per share | Lower |
| **MAE** | Dollars per share | Lower |
| **MAPE** | Percent | Lower |
| **Directional accuracy** (ARIMA only) | Percent of days | Higher |

RMSE and MAE are in each ticker's own price units, so use them to compare ARIMA with the naive forecast for one ticker, not to compare tickers. MAPE is in percent, so it can be compared across tickers. The naive forecast predicts no change, so it has no directional accuracy.

Below the table and the diagram, two gray panels sit side by side.

The **ARIMA vs. naive** panel, on the left, sums up that comparison in two numbers and a sentence:

| Metric | Better when |
| --- | --- |
| **Relative MAE** | Below 1 (ARIMA's errors were smaller than the naive forecast's) |
| **Skill** | Above 0 (ARIMA beat the naive forecast) |

The **ARIMAX vs. naive and ARIMA** panel, on the right, gives the same two numbers for ARIMAX twice:

| Metric | Better when |
| --- | --- |
| **Relative MAE (ARIMAX ÷ naive)** | Below 1 (ARIMAX's errors were smaller than the naive forecast's) |
| **Skill vs. naive** | Above 0 |
| **Relative MAE (ARIMAX ÷ ARIMA)** | Below 1 (the added regressors made the forecast more accurate than ARIMA alone) |
| **Skill vs. ARIMA** | Above 0 |

Its last line gives the number of days ARIMAX was scored on. All three forecasts are compared on those days, which can be fewer than ARIMA's if a regressor's value was missing. The ARIMAX panel has no verdict sentence: values close to 1 (skill close to 0) are expected, and a difference of a few percent over one period does not show that either model is better. The accordion below the plot explains how to read it. If the selected date has no ARIMAX results, the ARIMA panel takes the full row.

All of these numbers are scale-free, so they can also be compared across tickers.

### Forecast plot

![The full-width forecast plot for one ticker (GLD) over about a year: the actual close (blue), the ARIMA forecast (orange), the ARIMAX forecast (green), and the naive forecast (gray) at each market close. The three forecast lines lie almost on top of one another, a day behind the actual close](images/dashboard-guide/07-forecast-plot.png)

The plot runs the full width of the page, below the metrics. It shows, for each trading day, four lines:

- **Actual** (blue): the ticker's adjusted closing price.
- **ARIMA forecast** (orange): the model's forecast of that close, made using only data from before that day.
- **ARIMAX forecast** (green): the ARIMAX model's forecast of that close, also made using only data from before that day. It is shown for dates whose results include it.
- **Naive forecast** (gray): the most recent observed close before that day.

Where the forecast lines stay closer to the actual line, the forecasts were more accurate. Expect the ARIMA and ARIMAX lines to lie very close together. Every day except the last has an actual close, so those forecasts can be checked. The **last point** is the forecast for the next trading day, which has not happened yet, so it has no actual close.

Hover over an ARIMA or ARIMAX point to see the model behind that day's forecast. Both models are refit every day, so their settings can change from one day to the next. An ARIMAX point labeled "no ARMA terms" was made by the regressors and a constant alone.

The collapsed **Reading the accuracy metrics, walk-forward ARIMA and ARIMAX, naive forecasting, and out-of-sample evaluation...** accordion below the plot gives the training and scoring windows for the selected date, names the ARIMAX regressors, and explains how to read the ARIMAX comparisons. For how the metrics are calculated, see the [Methods and Results](https://akey7.github.io/posts/aliciadata-finance/) document.

---

**Not investment advice.** Every value shown is a backtest or model output computed from historical prices, and none of it predicts future results or recommends any investment.
