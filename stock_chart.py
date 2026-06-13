from __future__ import annotations

import argparse
import re
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf

from stock_screener import PatternResult, evaluate_patterns


PATTERN_FIELDS = {
    "VCP": "vcp_candidate",
    "3-C": "three_c_candidate",
    "Double Bottom": "double_bottom_candidate",
    "Power Play": "power_play_candidate",
}
PATTERN_STYLES = {
    "VCP": ("^", "#2ca02c"),
    "3-C": ("s", "#9467bd"),
    "Double Bottom": ("$W$", "#ff7f0e"),
    "Power Play": ("*", "#d62728"),
}


def normalize_ticker(value: str) -> str:
    ticker = value.strip().upper()
    if not ticker:
        raise ValueError("Ticker cannot be empty.")
    if not re.fullmatch(r"[A-Z0-9.^&=-]+", ticker):
        raise ValueError(f"Invalid Yahoo Finance ticker: {ticker}")
    return ticker


def download_history(ticker: str, years: int) -> pd.DataFrame:
    end = pd.Timestamp.now(tz=None).normalize() + pd.Timedelta(days=1)
    start = end - pd.DateOffset(years=years)
    downloaded = yf.download(
        ticker,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=True,
        actions=False,
        progress=False,
        threads=False,
    )
    if downloaded.empty:
        raise ValueError(f"No Yahoo Finance price history returned for {ticker}.")
    if isinstance(downloaded.columns, pd.MultiIndex):
        if ticker in downloaded.columns.get_level_values(1):
            downloaded = downloaded.xs(ticker, axis=1, level=1)
        else:
            downloaded.columns = downloaded.columns.get_level_values(0)
    required = ["High", "Low", "Close", "Volume"]
    missing = [column for column in required if column not in downloaded]
    if missing:
        raise ValueError("Yahoo response is missing: " + ", ".join(missing))
    return downloaded.apply(pd.to_numeric, errors="coerce").dropna(subset=required)


def detect_pattern_events(
    prices: pd.DataFrame, step: int = 5, cooldown: int = 30
) -> list[tuple[pd.Timestamp, str, float]]:
    events: list[tuple[pd.Timestamp, str, float]] = []
    last_event_index = {name: -cooldown for name in PATTERN_FIELDS}
    previous = {name: False for name in PATTERN_FIELDS}

    for end in range(120, len(prices) + 1, step):
        result = evaluate_patterns(prices.iloc[:end])
        for name, field in PATTERN_FIELDS.items():
            detected = bool(getattr(result, field))
            if (
                detected
                and not previous[name]
                and end - last_event_index[name] >= cooldown
            ):
                events.append(
                    (
                        pd.Timestamp(prices.index[end - 1]),
                        name,
                        float(prices["Close"].iloc[end - 1]),
                    )
                )
                last_event_index[name] = end
            previous[name] = detected
    return events


def screening_context(ticker: str, path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        frame = pd.read_csv(path, dtype=str)
    except (OSError, pd.errors.ParserError):
        return {}
    if "ticker" not in frame:
        return {}
    matches = frame[frame["ticker"].str.upper() == ticker]
    if matches.empty:
        return {}
    row = matches.iloc[0]
    return {
        name: str(row[name])
        for name in ("rs_rank", "fundamental_score", "technical_pass", "final_pass")
        if name in row and pd.notna(row[name])
    }


def result_summary(result: PatternResult, context: dict[str, str]) -> str:
    lines = []
    if result.pattern_score:
        lines.append("CURRENT SPECIAL SETUP")
        lines.append(result.pattern_candidates)
    else:
        lines.append("No current conservative setup")

    if context:
        lines.append("")
        if "rs_rank" in context:
            lines.append(f"RS rank: {context['rs_rank']}")
        if "fundamental_score" in context:
            lines.append(f"Fundamentals: {context['fundamental_score']}/5")

    lines.append("")
    if result.vcp_candidate:
        lines.append(
            "VCP ranges: "
            f"{result.vcp_range_1:.1%} > {result.vcp_range_2:.1%} "
            f"> {result.vcp_range_3:.1%}"
        )
        lines.append(f"Volume ratio: {result.vcp_volume_ratio:.1%}")
    if result.three_c_candidate:
        lines.append(f"3-C tightness: {result.three_c_tightness:.1%}")
        lines.append(f"Volume ratio: {result.three_c_volume_ratio:.1%}")
    if result.double_bottom_candidate:
        lines.append(f"Double-bottom pivot: {result.double_bottom_pivot:.2f}")
        lines.append(
            f"Middle rally: {result.double_bottom_middle_rally:.1%}"
        )
    if result.power_play_candidate:
        lines.append(f"Power-play gain: {result.power_play_gain:.1%}")
        lines.append(
            f"Flag correction: {result.power_play_flag_correction:.1%}"
        )
    return "\n".join(lines)


def plot_history(
    ticker: str,
    prices: pd.DataFrame,
    result: PatternResult,
    events: list[tuple[pd.Timestamp, str, float]],
    context: dict[str, str],
    output: Path,
    show: bool = False,
) -> None:
    chart = prices.copy()
    chart["MA50"] = chart["Close"].rolling(50).mean()
    chart["MA150"] = chart["Close"].rolling(150).mean()
    chart["MA200"] = chart["Close"].rolling(200).mean()

    figure, (price_axis, volume_axis) = plt.subplots(
        2,
        1,
        figsize=(16, 9),
        sharex=True,
        gridspec_kw={"height_ratios": [4, 1]},
    )
    figure.subplots_adjust(right=0.78, hspace=0.05)

    price_axis.plot(chart.index, chart["Close"], color="#1f77b4", linewidth=1.1)
    price_axis.plot(chart.index, chart["MA50"], label="MA50", linewidth=0.9)
    price_axis.plot(chart.index, chart["MA150"], label="MA150", linewidth=0.9)
    price_axis.plot(chart.index, chart["MA200"], label="MA200", linewidth=1.0)
    price_axis.axvspan(
        chart.index[max(0, len(chart) - 120)],
        chart.index[-1],
        color="#f2c94c",
        alpha=0.08,
        label="Latest 120 sessions",
    )

    for date, name, close in events:
        marker, color = PATTERN_STYLES[name]
        price_axis.scatter(
            date,
            close,
            marker=marker,
            color=color,
            s=65,
            zorder=5,
            label=f"{name} event",
        )

    if result.double_bottom_candidate and result.double_bottom_pivot:
        price_axis.axhline(
            result.double_bottom_pivot,
            color="#ff7f0e",
            linestyle="--",
            linewidth=1,
            label="Double-bottom pivot",
        )

    volume_colors = [
        "#2ca02c" if close >= previous else "#d62728"
        for close, previous in zip(
            chart["Close"], chart["Close"].shift(1).fillna(chart["Close"].iloc[0])
        )
    ]
    volume_axis.bar(
        chart.index,
        chart["Volume"],
        color=volume_colors,
        width=1.0,
        alpha=0.55,
    )
    volume_axis.plot(
        chart.index,
        chart["Volume"].rolling(50).mean(),
        color="#333333",
        linewidth=0.8,
        label="50-day average volume",
    )

    handles, labels = price_axis.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    price_axis.legend(unique.values(), unique.keys(), loc="upper left", fontsize=8)
    price_axis.set_title(
        f"{ticker}: {chart.index[0].date()} to {chart.index[-1].date()}"
    )
    price_axis.set_ylabel("Adjusted price")
    volume_axis.set_ylabel("Volume")
    volume_axis.legend(loc="upper left", fontsize=8)
    volume_axis.xaxis.set_major_locator(mdates.YearLocator())
    volume_axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    price_axis.grid(alpha=0.2)
    volume_axis.grid(alpha=0.15)

    figure.text(
        0.80,
        0.82,
        result_summary(result, context),
        va="top",
        fontsize=10,
        family="monospace",
        bbox={"boxstyle": "round", "facecolor": "#f7f7f7", "alpha": 0.9},
    )
    figure.text(
        0.80,
        0.20,
        "Heuristic research output.\nConfirm candidates manually;\nnot a trading signal.",
        va="bottom",
        fontsize=9,
        color="#555555",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(figure)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot long-term Yahoo Finance history and chart-pattern candidates."
    )
    parser.add_argument("ticker", nargs="?", help="Yahoo symbol, e.g. KTKBANK.NS")
    parser.add_argument("--years", type=int, default=6)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--screening-results",
        type=Path,
        default=Path("screening_results.csv"),
    )
    parser.add_argument("--cache-dir", type=Path, default=Path(".yfinance-cache"))
    parser.add_argument("--show", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raw_ticker = args.ticker or input("Enter Yahoo Finance ticker: ")
    try:
        ticker = normalize_ticker(raw_ticker)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    if args.years < 1:
        print("--years must be at least 1.", file=sys.stderr)
        return 2

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(args.cache_dir.resolve()))
    output = args.output or Path("charts") / f"{ticker}_{args.years}y.png"

    print(f"Downloading {args.years} years of history for {ticker}...")
    try:
        prices = download_history(ticker, args.years)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    latest = evaluate_patterns(prices)
    events = detect_pattern_events(prices)
    context = screening_context(ticker, args.screening_results)
    plot_history(ticker, prices, latest, events, context, output, args.show)

    print(f"Saved chart to {output}")
    print(f"Historical pattern events marked: {len(events)}")
    if latest.pattern_score:
        print(f"Current special setup: {latest.pattern_candidates}")
        print(asdict(latest))
    else:
        print("No current conservative chart-pattern setup detected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
