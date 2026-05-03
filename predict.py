"""
Simple next-day close predictor from OHLCV history.

Uses a time-ordered train/test split (no random shuffle). Outputs metrics and a
one-step forecast. This is for learning and experimentation only — not financial advice.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error


@dataclass
class RunResult:
    ticker: str
    train_rows: int
    test_rows: int
    mae_test: float
    mape_test_pct: float
    direction_accuracy_pct: float
    last_close: float
    predicted_next_close: float
    predicted_return: float


@dataclass
class ChartContext:
    """Data needed to draw actual vs predicted next closes on the test window."""

    ticker: str
    period: str
    history_dates: pd.Series
    history_close: np.ndarray
    split_date: pd.Timestamp
    test_next_dates: pd.Series
    actual_next_close: np.ndarray
    predicted_next_close: np.ndarray
    last_date: pd.Timestamp
    last_close: float
    forecast_close: float
    test_mae_dollars: float


def download_history(ticker: str, period: str) -> pd.DataFrame:
    df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
    if df.empty or len(df) < 60:
        raise RuntimeError(f"No usable data for {ticker!r} (period={period!r}).")
    # yfinance may return MultiIndex columns depending on version
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.rename_axis("Date").reset_index()


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    c = out["Close"].astype(float)
    out["ret_1"] = c.pct_change()
    out["ret_5"] = c.pct_change(5)
    out["vol_10"] = out["ret_1"].rolling(10).std()
    out["ma_ratio_10"] = c / c.rolling(10).mean() - 1.0
    out["ma_ratio_20"] = c / c.rolling(20).mean() - 1.0
    if "Volume" in out.columns:
        v = out["Volume"].astype(float)
        out["vol_z_20"] = (v - v.rolling(20).mean()) / (v.rolling(20).std() + 1e-9)
    else:
        out["vol_z_20"] = 0.0
    # Next trading day simple return (more stable to model than raw close)
    out["target"] = c.shift(-1) / c - 1.0
    out["next_date"] = out["Date"].shift(-1)
    return out


def time_series_split(X: np.ndarray, y: np.ndarray, test_ratio: float):
    n = len(X)
    split = int(n * (1.0 - test_ratio))
    if split < 50 or n - split < 10:
        raise RuntimeError("Not enough rows after split; use a longer --period.")
    return (X[:split], X[split:], y[:split], y[split:])


def run(
    ticker: str,
    period: str = "2y",
    test_ratio: float = 0.2,
    random_state: int = 42,
) -> tuple[RunResult, ChartContext]:
    raw = download_history(ticker, period)
    feat = add_features(raw)
    feature_cols = [
        "ret_1",
        "ret_5",
        "vol_10",
        "ma_ratio_10",
        "ma_ratio_20",
        "vol_z_20",
    ]
    train_mask = feat[feature_cols + ["target", "next_date"]].notna().all(axis=1)
    ft = feat.loc[train_mask].reset_index(drop=True)
    X = ft[feature_cols].to_numpy(dtype=float)
    y = ft["target"].to_numpy(dtype=float)
    X_train, X_test, y_train, y_test = time_series_split(X, y, test_ratio)
    split_idx = len(X_train)

    model = GradientBoostingRegressor(
        random_state=random_state,
        max_depth=2,
        learning_rate=0.03,
        n_estimators=120,
        subsample=0.85,
        min_samples_leaf=15,
    )
    model.fit(X_train, y_train)
    pred_test = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred_test)
    mape = float(
        np.mean(np.abs((y_test - pred_test) / np.maximum(np.abs(y_test), 1e-6))) * 100.0
    )
    dir_acc = float((np.sign(y_test) == np.sign(pred_test)).mean() * 100.0)

    test_close_t = ft["Close"].iloc[split_idx:].to_numpy(dtype=float)
    actual_next = test_close_t * (1.0 + y_test)
    pred_next = test_close_t * (1.0 + pred_test)
    test_mae_dollars = float(np.mean(np.abs(actual_next - pred_next)))

    # Latest bar with valid features (includes most recent close; target may be NaN)
    infer = feat.dropna(subset=feature_cols).tail(1)
    X_last = infer[feature_cols].to_numpy(dtype=float)
    pred_ret = float(model.predict(X_last)[0])
    last_close = float(infer["Close"].iloc[0])
    next_close = last_close * (1.0 + pred_ret)
    predicted_return = float(next_close / last_close - 1.0)
    last_date = pd.Timestamp(infer["Date"].iloc[0])

    history_dates = raw["Date"]
    history_close = raw["Close"].astype(float).to_numpy()
    split_date = pd.Timestamp(ft["Date"].iloc[split_idx])
    test_next_dates = ft["next_date"].iloc[split_idx:].reset_index(drop=True)

    result = RunResult(
        ticker=ticker.upper(),
        train_rows=int(len(X_train)),
        test_rows=int(len(X_test)),
        mae_test=float(mae),
        mape_test_pct=float(mape),
        direction_accuracy_pct=float(dir_acc),
        last_close=last_close,
        predicted_next_close=next_close,
        predicted_return=predicted_return,
    )
    chart = ChartContext(
        ticker=ticker.upper(),
        period=period,
        history_dates=history_dates,
        history_close=history_close,
        split_date=split_date,
        test_next_dates=test_next_dates,
        actual_next_close=actual_next,
        predicted_next_close=pred_next,
        last_date=last_date,
        last_close=last_close,
        forecast_close=next_close,
        test_mae_dollars=test_mae_dollars,
    )
    return result, chart


def save_chart(chart: ChartContext, out_path: str | Path) -> Path:
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(11, 7),
        gridspec_kw={"height_ratios": [1.1, 1], "hspace": 0.28},
    )
    fig.suptitle(
        f"{chart.ticker} — how close are next-day predictions? (period={chart.period})",
        fontsize=13,
        fontweight="bold",
    )

    dates = pd.to_datetime(chart.history_dates)
    ax1.plot(dates, chart.history_close, color="#1a365d", linewidth=1.2, label="Close")
    ax1.axvline(chart.split_date, color="#c53030", linestyle="--", linewidth=1, label="Train / test split")
    ax1.axvspan(dates.min(), chart.split_date, alpha=0.12, color="green", label="Train window")
    ax1.axvspan(chart.split_date, dates.max(), alpha=0.10, color="orange", label="Test window (history)")
    ax1.scatter(
        [chart.last_date],
        [chart.last_close],
        color="#1a365d",
        s=36,
        zorder=5,
        label="Latest close",
    )
    # Forecast: place slightly after last_date on the axis for visibility
    fd = chart.last_date + pd.Timedelta(days=3)
    ax1.scatter([fd], [chart.forecast_close], color="#b83280", s=40, zorder=5, marker="D", label="1-step forecast")
    ax1.plot([chart.last_date, fd], [chart.last_close, chart.forecast_close], color="#b83280", linestyle=":", linewidth=1.2)
    ax1.set_ylabel("Price")
    ax1.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax1.grid(True, alpha=0.25)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.tick_params(axis="x", rotation=0)

    next_days = pd.to_datetime(chart.test_next_dates)
    ax2.plot(next_days, chart.actual_next_close, color="#276749", linewidth=1.5, label="Actual next close")
    ax2.plot(next_days, chart.predicted_next_close, color="#c05621", linewidth=1.2, alpha=0.9, label="Predicted next close")
    ax2.fill_between(
        next_days,
        chart.actual_next_close,
        chart.predicted_next_close,
        color="gray",
        alpha=0.2,
        label="Gap (error)",
    )
    ax2.set_ylabel("Next-day close (test set)")
    ax2.set_xlabel("Date (aligned to following day)")
    ax2.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax2.grid(True, alpha=0.25)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=25, ha="right")

    err_pct = (
        np.mean(
            np.abs(chart.actual_next_close - chart.predicted_next_close)
            / np.maximum(np.abs(chart.actual_next_close), 1e-9)
        )
        * 100.0
    )
    fig.text(
        0.5,
        0.02,
        f"Test avg |error| on next close: ${chart.test_mae_dollars:.2f}  ·  mean abs % error: {err_pct:.2f}%  ·  "
        "Closer overlap = better fit on held-out days (not a guarantee of future performance).",
        ha="center",
        fontsize=9,
        color="#4a5568",
    )

    fig.subplots_adjust(bottom=0.14, top=0.90)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path.resolve()


def save_combined_chart(
    chart_list: list[ChartContext],
    result_list: list[RunResult],
    out_path: str | Path,
) -> Path:
    """One figure: all tickers’ closes (rebased to 100) and test-set $ error comparison."""
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    if not chart_list or len(chart_list) != len(result_list):
        raise ValueError("chart_list and result_list must match and be non-empty")
    out_path = Path(out_path)
    period = chart_list[0].period
    n = len(chart_list)
    colors = [plt.cm.tab10(i % 10) for i in range(n)]
    ticker_colors = {chart_list[i].ticker: colors[i] for i in range(n)}

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(11, 7.8),
        gridspec_kw={"height_ratios": [1.25, 1], "hspace": 0.36},
    )
    fig.suptitle(
        f"All tickers — rebased prices & test-window prediction error (period={period})",
        fontsize=13,
        fontweight="bold",
    )

    for i, chart in enumerate(chart_list):
        color = colors[i]
        dates = pd.to_datetime(chart.history_dates)
        c = chart.history_close.astype(float)
        base = float(c[0])
        norm = (c / base) * 100.0
        ax1.plot(dates, norm, label=chart.ticker, linewidth=1.4, color=color)
        norm_last = (chart.last_close / base) * 100.0
        norm_fc = (chart.forecast_close / base) * 100.0
        fd = chart.last_date + pd.Timedelta(days=3)
        ax1.scatter(
            [chart.last_date],
            [norm_last],
            color=color,
            s=30,
            zorder=5,
            edgecolors="white",
            linewidths=0.5,
        )
        ax1.scatter(
            [fd],
            [norm_fc],
            color=color,
            s=34,
            zorder=5,
            marker="D",
            edgecolors="white",
            linewidths=0.5,
        )
        ax1.plot(
            [chart.last_date, fd],
            [norm_last, norm_fc],
            color=color,
            linestyle=":",
            linewidth=1.0,
            alpha=0.9,
        )

    ax1.set_ylabel("Close (rebased to 100 at first bar)")
    ax1.legend(loc="upper left", fontsize=8, ncol=min(4, max(1, n)))
    ax1.grid(True, alpha=0.25)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    labels = [c.ticker for c in chart_list]
    errors = [c.test_mae_dollars for c in chart_list]
    order = np.argsort(errors)[::-1]
    y_pos = np.arange(len(labels))
    ax2.barh(
        y_pos,
        [errors[j] for j in order],
        color=[ticker_colors[labels[j]] for j in order],
        alpha=0.88,
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([labels[j] for j in order])
    ax2.set_xlabel("Test avg |error| on next-day close ($) — shorter bar is better")
    ax2.grid(True, axis="x", alpha=0.25)
    ax2.invert_yaxis()

    pred_lines = "  ·  ".join(
        f"{r.ticker}: next-close est {r.predicted_return * 100:+.2f}%"
        for r in result_list
    )
    fig.text(
        0.5,
        0.02,
        f"{pred_lines}  ·  Not financial advice.",
        ha="center",
        fontsize=8,
        color="#4a5568",
    )
    fig.subplots_adjust(bottom=0.14, top=0.90)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path.resolve()


def _normalize_tickers(
    positionals: list[str],
    watchlist_path: Path | None,
) -> list[str]:
    out: list[str] = []
    for t in positionals:
        u = t.strip().upper()
        if u:
            out.append(u)
    if watchlist_path is not None:
        text = Path(watchlist_path).read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            u = line.strip().upper()
            if u and not u.startswith("#"):
                out.append(u)
    # de-dupe, preserve order
    seen: set[str] = set()
    unique: list[str] = []
    for t in out:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    return unique or ["AAPL"]


def _plot_path_for_ticker(plot_template: str, ticker: str, multi: bool) -> Path:
    if "{ticker}" in plot_template:
        return Path(plot_template.format(ticker=ticker.upper()))
    p = Path(plot_template)
    if multi:
        return p.parent / f"{p.stem}_{ticker.upper()}{p.suffix}"
    return p


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Next-day close predictor (experimental). "
        "Live orders use Alpaca; paper trading is default (not financial advice).",
    )
    p.add_argument(
        "tickers",
        nargs="*",
        default=[],
        metavar="TICKER",
        help="One or more symbols (default: AAPL if none and no --watchlist)",
    )
    p.add_argument(
        "--watchlist",
        type=Path,
        default=None,
        metavar="FILE",
        help="Text file with one ticker per line (# comments allowed)",
    )
    p.add_argument("--period", default="2y", help="yfinance period (e.g. 1y, 2y, 5y)")
    p.add_argument("--test-ratio", type=float, default=0.2, help="Fraction of latest data for test")
    p.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    p.add_argument(
        "--plot",
        nargs="?",
        const="stock_predictor_chart.png",
        default=None,
        metavar="PATH",
        help="Save chart: multiple tickers → one combined image unless path contains {ticker}",
    )
    p.add_argument(
        "--execute",
        choices=("buy", "sell"),
        default=None,
        help="Alpaca market order side when rules pass (use with --submit to place)",
    )
    p.add_argument(
        "--submit",
        action="store_true",
        help="Actually submit orders to Alpaca (otherwise only print the execution plan)",
    )
    p.add_argument("--qty", type=int, default=1, help="Shares per order (integer)")
    p.add_argument(
        "--min-edge",
        type=float,
        default=0.0,
        metavar="R",
        help="Min predicted return to act; buy needs edge>=R, sell needs edge<=-R (e.g. 0.002 = 0.2%%)",
    )
    p.add_argument(
        "--live",
        action="store_true",
        help="Use Alpaca live trading (real money). Paper is the default.",
    )
    p.add_argument(
        "--accept-live-risk",
        action="store_true",
        help="Required with --live. You accept real-money risk.",
    )
    args = p.parse_args(argv)

    tickers = _normalize_tickers(args.tickers, args.watchlist)
    multi = len(tickers) > 1

    if args.live and not args.accept_live_risk:
        print("Refusing --live without --accept-live-risk.", file=sys.stderr)
        return 1
    if args.submit and args.execute is None:
        print("--submit requires --execute buy or --execute sell.", file=sys.stderr)
        return 1
    if args.qty < 1:
        print("--qty must be at least 1.", file=sys.stderr)
        return 1

    results: list[RunResult] = []
    charts: list[tuple[str, ChartContext]] = []
    errors: list[tuple[str, str]] = []

    for sym in tickers:
        try:
            result, chart = run(sym, period=args.period, test_ratio=args.test_ratio)
            results.append(result)
            charts.append((sym, chart))
        except RuntimeError as e:
            errors.append((sym, str(e)))

    if args.json:
        payload: dict | list = [asdict(r) for r in results]
        if errors:
            payload = {"ok": payload, "errors": [{"ticker": t, "error": m} for t, m in errors]}
        print(json.dumps(payload, indent=2))
        return 1 if errors and not results else 0

    for sym, msg in errors:
        print(f"[{sym}] skipped: {msg}", file=sys.stderr)

    sep = "-" * 52
    for result, (_, chart) in zip(results, charts, strict=True):
        print(sep)
        print(f"Ticker: {result.ticker}")
        print(f"Train / test rows: {result.train_rows} / {result.test_rows}")
        print(f"Test MAE (next-day return): {result.mae_test:.6f}")
        print(f"Test MAPE (return, vs |actual|): {result.mape_test_pct:.2f}%")
        print(f"Test direction accuracy: {result.direction_accuracy_pct:.2f}%")
        print(f"Test avg |error| on next close ($): {chart.test_mae_dollars:.2f}")
        print(f"Last close: {result.last_close:.4f}")
        print(f"Model next close (1 step): {result.predicted_next_close:.4f}")
        print(f"Predicted return: {result.predicted_return * 100:.4f}%")

    if args.plot:
        plot_arg = args.plot
        chart_ctxs = [c for _, c in charts]
        if multi and "{ticker}" not in plot_arg:
            path = save_combined_chart(chart_ctxs, results, plot_arg)
            print(f"Combined chart (all tickers): {path}")
        else:
            for _, chart in charts:
                path = save_chart(chart, _plot_path_for_ticker(plot_arg, chart.ticker, multi))
                print(f"Chart saved ({chart.ticker}): {path}")

    if args.execute:
        client = None
        if args.submit:
            from alpaca_exec import make_client, submit_market_order

            try:
                client = make_client(paper=not args.live)
            except RuntimeError as e:
                print(f"Alpaca: {e}", file=sys.stderr)
                return 1
        mode = "PAPER" if not args.live else "LIVE"
        print(sep)
        print(f"Execution plan ({mode})  side={args.execute.upper()}  qty={args.qty}  min_edge={args.min_edge}")
        for result in results:
            edge = result.predicted_return
            if args.execute == "buy" and edge < args.min_edge:
                print(f"  {result.ticker}: skip (edge {edge:.6f} < min {args.min_edge})")
                continue
            if args.execute == "sell" and edge > -args.min_edge:
                print(f"  {result.ticker}: skip (edge {edge:.6f} > -min {-args.min_edge})")
                continue
            if not args.submit:
                print(
                    f"  {result.ticker}: would {args.execute.upper()} {args.qty} "
                    f"(edge {edge:.6f}) — add --submit to place"
                )
                continue
            assert client is not None
            try:
                oid = submit_market_order(
                    client,
                    result.ticker,
                    "buy" if args.execute == "buy" else "sell",
                    args.qty,
                )
                print(f"  {result.ticker}: submitted order id {oid}")
            except Exception as e:
                print(f"  {result.ticker}: order failed: {e}", file=sys.stderr)

    return 1 if errors and not results else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
