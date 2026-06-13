from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yfinance as yf


TRADING_DAYS_52_WEEKS = 252


@dataclass
class TechnicalResult:
    ticker: str
    price: float
    ma50: float
    ma150: float
    ma200: float
    ma200_past: float
    low_52w: float
    high_52w: float
    return_12m: float
    rs_rank: float
    above_ma150_ma200: bool
    ma150_above_ma200: bool
    ma200_rising: bool
    ma50_above_ma150_ma200: bool
    above_ma50: bool
    at_least_25pct_above_low: bool
    within_25pct_of_high: bool
    rs_at_least_minimum: bool
    technical_pass: bool
    failure_reasons: str


@dataclass
class FundamentalResult:
    earnings_qoq_growth: float | None = None
    prior_earnings_qoq_growth: float | None = None
    earnings_accelerating: bool | None = None
    sales_qoq_growth: float | None = None
    prior_sales_qoq_growth: float | None = None
    sales_accelerating: bool | None = None
    latest_profit_margin: float | None = None
    prior_profit_margin: float | None = None
    margin_expanding: bool | None = None
    latest_eps_surprise_pct: float | None = None
    positive_earnings_surprise: bool | None = None
    eps_estimate_30d_change: float | None = None
    net_upward_revisions_30d: float | None = None
    estimates_rising: bool | None = None
    fundamental_score: int = 0
    fundamental_checks_available: int = 0
    fundamental_pass: bool = False
    fundamental_notes: str = ""


@dataclass
class PatternResult:
    vcp_candidate: bool = False
    vcp_range_1: float | None = None
    vcp_range_2: float | None = None
    vcp_range_3: float | None = None
    vcp_volume_ratio: float | None = None
    three_c_candidate: bool = False
    three_c_tightness: float | None = None
    three_c_volume_ratio: float | None = None
    three_c_base_position: float | None = None
    double_bottom_candidate: bool = False
    double_bottom_low2_vs_low1: float | None = None
    double_bottom_middle_rally: float | None = None
    double_bottom_pivot: float | None = None
    power_play_candidate: bool = False
    power_play_gain: float | None = None
    power_play_flag_correction: float | None = None
    power_play_flag_days: int | None = None
    pattern_score: int = 0
    pattern_candidates: str = ""
    pattern_notes: str = ""


def read_tickers(path: Path) -> list[str]:
    tickers: list[str] = []
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        ticker = raw_line.split("#", 1)[0].strip().upper()
        if ticker:
            tickers.append(ticker)
    return list(dict.fromkeys(tickers))


def _close_frame(downloaded: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    if downloaded.empty:
        return pd.DataFrame()

    if isinstance(downloaded.columns, pd.MultiIndex):
        if "Close" in downloaded.columns.get_level_values(0):
            closes = downloaded["Close"]
        elif "Close" in downloaded.columns.get_level_values(1):
            closes = downloaded.xs("Close", axis=1, level=1)
        else:
            raise ValueError("Yahoo response did not contain Close prices")
    else:
        if "Close" not in downloaded.columns:
            raise ValueError("Yahoo response did not contain Close prices")
        closes = downloaded[["Close"]].rename(columns={"Close": tickers[0]})

    if isinstance(closes, pd.Series):
        closes = closes.to_frame(name=tickers[0])
    closes.columns = [str(column).upper() for column in closes.columns]
    return closes.sort_index().dropna(how="all")


def download_closes(tickers: list[str]) -> pd.DataFrame:
    downloaded = yf.download(
        tickers=tickers,
        period="18mo",
        interval="1d",
        auto_adjust=True,
        actions=False,
        progress=False,
        group_by="column",
        threads=True,
    )
    return _close_frame(downloaded, tickers)


def download_ohlcv(tickers: list[str]) -> pd.DataFrame:
    return yf.download(
        tickers=tickers,
        period="1y",
        interval="1d",
        auto_adjust=True,
        actions=False,
        progress=False,
        group_by="column",
        threads=True,
    )


def _ticker_ohlcv(
    downloaded: pd.DataFrame, ticker: str, ticker_count: int
) -> pd.DataFrame:
    if downloaded.empty:
        return pd.DataFrame()
    if isinstance(downloaded.columns, pd.MultiIndex):
        level_0 = downloaded.columns.get_level_values(0)
        level_1 = downloaded.columns.get_level_values(1)
        if ticker in level_1:
            frame = downloaded.xs(ticker, axis=1, level=1)
        elif ticker in level_0:
            frame = downloaded.xs(ticker, axis=1, level=0)
        else:
            return pd.DataFrame()
    elif ticker_count == 1:
        frame = downloaded.copy()
    else:
        return pd.DataFrame()

    required = ["High", "Low", "Close", "Volume"]
    if any(column not in frame for column in required):
        return pd.DataFrame()
    frame = frame[required].apply(pd.to_numeric, errors="coerce")
    return frame.dropna(subset=required).sort_index()


def _window_range(frame: pd.DataFrame) -> float | None:
    if frame.empty:
        return None
    low = float(frame["Low"].min())
    high = float(frame["High"].max())
    return high / low - 1.0 if low > 0 else None


def _volume_ratio(recent: pd.Series, prior: pd.Series) -> float | None:
    recent_average = _finite(recent.mean())
    prior_average = _finite(prior.mean())
    if recent_average is None or prior_average is None or prior_average <= 0:
        return None
    return recent_average / prior_average


def evaluate_patterns(prices: pd.DataFrame) -> PatternResult:
    result = PatternResult()
    prices = prices.dropna(subset=["High", "Low", "Close", "Volume"])
    if len(prices) < 120:
        result.pattern_notes = "fewer than 120 OHLCV sessions"
        return result

    base = prices.iloc[-120:]
    thirds = (base.iloc[:40], base.iloc[40:80], base.iloc[80:])
    ranges = [_window_range(window) for window in thirds]
    result.vcp_range_1, result.vcp_range_2, result.vcp_range_3 = ranges
    result.vcp_volume_ratio = _volume_ratio(
        base["Volume"].iloc[-20:], base["Volume"].iloc[-70:-20]
    )
    base_low = float(base["Low"].min())
    base_high = float(base["High"].max())
    current = float(base["Close"].iloc[-1])
    base_position = (
        (current - base_low) / (base_high - base_low)
        if base_high > base_low
        else 0.0
    )
    result.vcp_candidate = (
        all(value is not None for value in ranges)
        and ranges[0] > ranges[1] > ranges[2]
        and ranges[2] <= ranges[0] * 0.6
        and result.vcp_volume_ratio is not None
        and result.vcp_volume_ratio <= 0.7
        and base_position >= 0.6
    )

    cup = prices.iloc[-80:]
    cup_low = float(cup["Low"].min())
    cup_high = float(cup["High"].max())
    tight = cup.iloc[-15:]
    result.three_c_tightness = _window_range(tight)
    result.three_c_volume_ratio = _volume_ratio(
        tight["Volume"], cup["Volume"].iloc[-65:-15]
    )
    result.three_c_base_position = (
        (current - cup_low) / (cup_high - cup_low) if cup_high > cup_low else 0.0
    )
    cup_depth = cup_high / cup_low - 1.0 if cup_low > 0 else 0.0
    result.three_c_candidate = (
        cup_depth >= 0.12
        and result.three_c_tightness is not None
        and result.three_c_tightness <= 0.08
        and result.three_c_volume_ratio is not None
        and result.three_c_volume_ratio <= 0.7
        and 0.30 <= result.three_c_base_position <= 0.72
    )

    closes = base["Close"].reset_index(drop=True)
    rolling_low = closes.rolling(11, center=True).min()
    minima = [
        index
        for index in range(5, len(closes) - 5)
        if math.isclose(float(closes.iloc[index]), float(rolling_low.iloc[index]))
    ]
    double_bottom: tuple[int, int] | None = None
    for second in reversed(minima):
        for first in reversed([index for index in minima if 15 <= second - index <= 70]):
            low_1 = float(closes.iloc[first])
            low_2 = float(closes.iloc[second])
            middle = float(closes.iloc[first : second + 1].max())
            if 0.88 <= low_2 / low_1 <= 1.03 and middle / max(low_1, low_2) - 1 >= 0.10:
                double_bottom = (first, second)
                break
        if double_bottom:
            break

    if double_bottom:
        first, second = double_bottom
        low_1 = float(closes.iloc[first])
        low_2 = float(closes.iloc[second])
        middle = float(closes.iloc[first : second + 1].max())
        result.double_bottom_low2_vs_low1 = low_2 / low_1 - 1.0
        result.double_bottom_middle_rally = middle / max(low_1, low_2) - 1.0
        result.double_bottom_pivot = middle
        right_tightness = _window_range(base.iloc[-10:])
        result.double_bottom_candidate = (
            second >= len(closes) - 45
            and low_2 <= low_1 * 1.01
            and current >= middle * 0.95
            and right_tightness is not None
            and right_tightness <= 0.10
        )

    best_power: tuple[float, float, int] | None = None
    for flag_days in range(15, 31):
        if len(prices) < 40 + flag_days:
            continue
        impulse = prices.iloc[-(40 + flag_days) : -flag_days]
        flag = prices.iloc[-flag_days:]
        impulse_low = float(impulse["Low"].min())
        impulse_high = float(impulse["High"].max())
        gain = impulse_high / impulse_low - 1.0 if impulse_low > 0 else 0.0
        correction = 1.0 - float(flag["Low"].min()) / impulse_high
        flag_range = _window_range(flag)
        if gain >= 1.0 and correction <= 0.20 and flag_range is not None and flag_range <= 0.22:
            if best_power is None or gain > best_power[0]:
                best_power = (gain, correction, flag_days)
    if best_power:
        (
            result.power_play_gain,
            result.power_play_flag_correction,
            result.power_play_flag_days,
        ) = best_power
        result.power_play_candidate = True

    candidates = [
        name
        for name, passed in (
            ("VCP", result.vcp_candidate),
            ("3-C", result.three_c_candidate),
            ("Double Bottom", result.double_bottom_candidate),
            ("Power Play", result.power_play_candidate),
        )
        if passed
    ]
    result.pattern_score = len(candidates)
    result.pattern_candidates = "; ".join(candidates)
    if not candidates:
        result.pattern_notes = "no conservative pattern heuristic passed"
    return result


def _safe_growth(current: float, previous: float) -> float | None:
    if not math.isfinite(current) or not math.isfinite(previous) or previous == 0:
        return None
    return current / abs(previous) - 1.0


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def calculate_rs_ranks(closes: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
    returns: dict[str, float] = {}
    for ticker in closes.columns:
        prices = closes[ticker].dropna()
        if len(prices) < TRADING_DAYS_52_WEEKS:
            continue
        start = float(prices.iloc[-TRADING_DAYS_52_WEEKS])
        end = float(prices.iloc[-1])
        if start > 0:
            returns[ticker] = end / start - 1.0

    if not returns:
        return {}, {}

    return_series = pd.Series(returns, dtype=float)
    ranks = (return_series.rank(method="average", pct=True) * 99).round() + 1
    return returns, {ticker: float(rank) for ticker, rank in ranks.items()}


def evaluate_technical(
    ticker: str,
    prices: pd.Series,
    rs_rank: float,
    return_12m: float,
    min_rs: float = 70,
    ma200_lookback: int = 21,
) -> TechnicalResult | None:
    prices = prices.dropna()
    minimum_history = max(TRADING_DAYS_52_WEEKS, 200 + ma200_lookback)
    if len(prices) < minimum_history:
        return None

    ma50_series = prices.rolling(50).mean()
    ma150_series = prices.rolling(150).mean()
    ma200_series = prices.rolling(200).mean()
    price = float(prices.iloc[-1])
    ma50 = float(ma50_series.iloc[-1])
    ma150 = float(ma150_series.iloc[-1])
    ma200 = float(ma200_series.iloc[-1])
    ma200_past = float(ma200_series.iloc[-1 - ma200_lookback])
    window_52w = prices.iloc[-TRADING_DAYS_52_WEEKS:]
    low_52w = float(window_52w.min())
    high_52w = float(window_52w.max())

    checks = {
        "above_ma150_ma200": price > ma150 and price > ma200,
        "ma150_above_ma200": ma150 > ma200,
        "ma200_rising": ma200 > ma200_past,
        "ma50_above_ma150_ma200": ma50 > ma150 and ma50 > ma200,
        "above_ma50": price > ma50,
        "at_least_25pct_above_low": price >= low_52w * 1.25,
        "within_25pct_of_high": price >= high_52w * 0.75,
        "rs_at_least_minimum": rs_rank >= min_rs,
    }
    labels = {
        "above_ma150_ma200": "price is not above both MA150 and MA200",
        "ma150_above_ma200": "MA150 is not above MA200",
        "ma200_rising": f"MA200 is not rising versus {ma200_lookback} sessions ago",
        "ma50_above_ma150_ma200": "MA50 is not above both MA150 and MA200",
        "above_ma50": "price is not above MA50",
        "at_least_25pct_above_low": "price is less than 25% above its 52-week low",
        "within_25pct_of_high": "price is more than 25% below its 52-week high",
        "rs_at_least_minimum": f"RS proxy is below {min_rs:g}",
    }
    failures = [labels[name] for name, passed in checks.items() if not passed]

    return TechnicalResult(
        ticker=ticker,
        price=price,
        ma50=ma50,
        ma150=ma150,
        ma200=ma200,
        ma200_past=ma200_past,
        low_52w=low_52w,
        high_52w=high_52w,
        return_12m=return_12m,
        rs_rank=rs_rank,
        **checks,
        technical_pass=not failures,
        failure_reasons="; ".join(failures),
    )


def screen_technicals(
    closes: pd.DataFrame,
    min_rs: float = 70,
    ma200_lookback: int = 21,
) -> tuple[list[TechnicalResult], dict[str, str]]:
    returns, ranks = calculate_rs_ranks(closes)
    results: list[TechnicalResult] = []
    skipped: dict[str, str] = {}

    for ticker in closes.columns:
        if ticker not in ranks:
            skipped[ticker] = "fewer than 252 valid daily prices"
            continue
        result = evaluate_technical(
            ticker=ticker,
            prices=closes[ticker],
            rs_rank=ranks[ticker],
            return_12m=returns[ticker],
            min_rs=min_rs,
            ma200_lookback=ma200_lookback,
        )
        if result is None:
            skipped[ticker] = (
                f"insufficient history for MA200 trend ({200 + ma200_lookback} needed)"
            )
        else:
            results.append(result)
    return results, skipped


def _statement_values(
    statement: pd.DataFrame, aliases: Iterable[str], count: int = 3
) -> list[float]:
    if statement is None or statement.empty:
        return []
    for alias in aliases:
        if alias in statement.index:
            series = pd.to_numeric(statement.loc[alias], errors="coerce").dropna()
            try:
                series.index = pd.to_datetime(series.index)
                series = series.sort_index(ascending=False)
            except (TypeError, ValueError):
                pass
            return [float(value) for value in series.iloc[:count]]
    return []


def _table_value(table: pd.DataFrame, row: str, column: str) -> float | None:
    if table is None or table.empty or row not in table.index or column not in table.columns:
        return None
    return _finite(table.loc[row, column])


def evaluate_fundamentals(ticker: str) -> FundamentalResult:
    result = FundamentalResult()
    notes: list[str] = []
    stock = yf.Ticker(ticker)

    try:
        income = stock.get_income_stmt(freq="quarterly")
        revenue = _statement_values(
            income,
            ("TotalRevenue", "OperatingRevenue", "Total Revenue", "Operating Revenue"),
            count=3,
        )
        earnings = _statement_values(
            income,
            (
                "NetIncome",
                "NetIncomeCommonStockholders",
                "DilutedNIAvailtoComStockholders",
                "Net Income",
                "Net Income Common Stockholders",
                "Diluted NI Availto Com Stockholders",
            ),
            count=3,
        )

        if len(earnings) >= 3:
            result.earnings_qoq_growth = _safe_growth(earnings[0], earnings[1])
            result.prior_earnings_qoq_growth = _safe_growth(earnings[1], earnings[2])
            if (
                result.earnings_qoq_growth is not None
                and result.prior_earnings_qoq_growth is not None
            ):
                result.earnings_accelerating = (
                    result.earnings_qoq_growth > 0
                    and result.earnings_qoq_growth > result.prior_earnings_qoq_growth
                )

        if len(revenue) >= 3:
            result.sales_qoq_growth = _safe_growth(revenue[0], revenue[1])
            result.prior_sales_qoq_growth = _safe_growth(revenue[1], revenue[2])
            if (
                result.sales_qoq_growth is not None
                and result.prior_sales_qoq_growth is not None
            ):
                result.sales_accelerating = (
                    result.sales_qoq_growth > 0
                    and result.sales_qoq_growth > result.prior_sales_qoq_growth
                )

        if len(revenue) >= 2 and len(earnings) >= 2 and revenue[0] and revenue[1]:
            result.latest_profit_margin = earnings[0] / revenue[0]
            result.prior_profit_margin = earnings[1] / revenue[1]
            result.margin_expanding = (
                result.latest_profit_margin > result.prior_profit_margin
            )
    except Exception as exc:
        notes.append(f"quarterly statements unavailable: {exc}")

    try:
        history = stock.get_earnings_history()
        if history is not None and not history.empty and "surprisePercent" in history:
            surprises = pd.to_numeric(history["surprisePercent"], errors="coerce").dropna()
            if not surprises.empty:
                result.latest_eps_surprise_pct = float(surprises.iloc[-1])
                result.positive_earnings_surprise = result.latest_eps_surprise_pct > 0
    except Exception as exc:
        notes.append(f"earnings surprise unavailable: {exc}")

    try:
        trend = stock.get_eps_trend()
        current = _table_value(trend, "0q", "current")
        ago_30d = _table_value(trend, "0q", "30daysAgo")
        if current is not None and ago_30d is not None:
            result.eps_estimate_30d_change = current - ago_30d
    except Exception as exc:
        notes.append(f"EPS trend unavailable: {exc}")

    try:
        revisions = stock.get_eps_revisions()
        up = _table_value(revisions, "0q", "upLast30days")
        down = _table_value(revisions, "0q", "downLast30days")
        if up is not None and down is not None:
            result.net_upward_revisions_30d = up - down
    except Exception as exc:
        notes.append(f"EPS revisions unavailable: {exc}")

    estimate_signals = [
        value
        for value in (
            result.eps_estimate_30d_change,
            result.net_upward_revisions_30d,
        )
        if value is not None
    ]
    if estimate_signals:
        result.estimates_rising = any(value > 0 for value in estimate_signals)

    checks = (
        result.earnings_accelerating,
        result.sales_accelerating,
        result.margin_expanding,
        result.positive_earnings_surprise,
        result.estimates_rising,
    )
    result.fundamental_checks_available = sum(value is not None for value in checks)
    result.fundamental_score = sum(value is True for value in checks)
    result.fundamental_pass = (
        result.fundamental_checks_available >= 3 and result.fundamental_score >= 3
    )
    if result.fundamental_checks_available < 3:
        notes.append("fewer than 3 fundamental checks had Yahoo data")
    result.fundamental_notes = "; ".join(notes)
    return result


def _round_output(frame: pd.DataFrame) -> pd.DataFrame:
    decimals = {
        "price": 2,
        "ma50": 2,
        "ma150": 2,
        "ma200": 2,
        "ma200_past": 2,
        "low_52w": 2,
        "high_52w": 2,
        "return_12m": 4,
        "rs_rank": 0,
        "earnings_qoq_growth": 4,
        "prior_earnings_qoq_growth": 4,
        "sales_qoq_growth": 4,
        "prior_sales_qoq_growth": 4,
        "latest_profit_margin": 4,
        "prior_profit_margin": 4,
        "latest_eps_surprise_pct": 4,
        "eps_estimate_30d_change": 4,
        "net_upward_revisions_30d": 0,
        "vcp_range_1": 4,
        "vcp_range_2": 4,
        "vcp_range_3": 4,
        "vcp_volume_ratio": 4,
        "three_c_tightness": 4,
        "three_c_volume_ratio": 4,
        "three_c_base_position": 4,
        "double_bottom_low2_vs_low1": 4,
        "double_bottom_middle_rally": 4,
        "double_bottom_pivot": 2,
        "power_play_gain": 4,
        "power_play_flag_correction": 4,
    }
    return frame.round({key: value for key, value in decimals.items() if key in frame})


def load_technical_results(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise ValueError(
            f"Technical results file not found: {path}. "
            "Run with --technical-only first."
        )

    frame = pd.read_csv(path)
    required_columns = {"ticker", "technical_pass"}
    missing = required_columns.difference(frame.columns)
    if missing:
        raise ValueError(
            "Existing results are missing required columns: "
            + ", ".join(sorted(missing))
        )
    if frame.empty:
        raise ValueError("Existing results file contains no stocks.")
    if frame["ticker"].isna().any() or frame["ticker"].duplicated().any():
        raise ValueError("Existing results must contain unique, non-empty tickers.")

    technical_pass = frame["technical_pass"]
    if technical_pass.dtype != bool:
        normalized = technical_pass.astype(str).str.strip().str.lower()
        invalid = ~normalized.isin(("true", "false"))
        if invalid.any():
            raise ValueError("technical_pass contains values other than True or False.")
        technical_pass = normalized.eq("true")
    frame["technical_pass"] = technical_pass.astype(bool)
    return frame


def add_fundamentals_to_results(
    frame: pd.DataFrame, request_delay: float = 0.25
) -> pd.DataFrame:
    frame = frame.copy()
    fundamental_columns = asdict(FundamentalResult()).keys()
    for column in fundamental_columns:
        if column not in frame:
            frame[column] = pd.Series(pd.NA, index=frame.index, dtype="object")
        else:
            frame[column] = frame[column].astype("object")

    pass_indexes = frame.index[frame["technical_pass"]]
    print(f"Using {len(frame)} existing technical results from CSV.")
    print(f"Checking fundamentals for {len(pass_indexes)} technical passers.")

    for index in pass_indexes:
        ticker = str(frame.at[index, "ticker"])
        print(f"Checking fundamentals: {ticker}")
        fundamental = asdict(evaluate_fundamentals(ticker))
        for column, value in fundamental.items():
            frame.at[index, column] = value
        time.sleep(max(request_delay, 0))

    if "fundamental_pass" not in frame:
        frame["fundamental_pass"] = pd.NA
    fundamental_pass = frame["fundamental_pass"].astype("boolean").fillna(False)
    frame["final_pass"] = frame["technical_pass"] & fundamental_pass
    return frame


def _boolean_column(frame: pd.DataFrame, column: str) -> pd.Series:
    values = frame[column]
    if values.dtype == bool:
        return values
    normalized = values.astype(str).str.strip().str.lower()
    invalid = ~normalized.isin(("true", "false"))
    if invalid.any():
        raise ValueError(f"{column} contains values other than True or False.")
    return normalized.eq("true")


def add_patterns_to_results(frame: pd.DataFrame) -> pd.DataFrame:
    selection_column = "final_pass" if "final_pass" in frame else "technical_pass"
    if selection_column not in frame:
        raise ValueError("Results must contain final_pass or technical_pass.")
    frame = frame.copy()
    selected = _boolean_column(frame, selection_column)
    tickers = frame.loc[selected, "ticker"].astype(str).tolist()
    if not tickers:
        raise ValueError(f"No stocks have {selection_column}=True.")

    print(f"Downloading OHLCV for {len(tickers)} Phase 1 passers...")
    downloaded = download_ohlcv(tickers)
    pattern_rows: list[dict[str, Any]] = []
    for ticker in tickers:
        prices = _ticker_ohlcv(downloaded, ticker, len(tickers))
        result = evaluate_patterns(prices)
        row = {"ticker": ticker, **asdict(result)}
        pattern_rows.append(row)

    patterns = pd.DataFrame(pattern_rows)
    phase_one = frame.loc[selected].copy()
    pattern_columns = [column for column in patterns if column != "ticker"]
    phase_one = phase_one.drop(
        columns=[column for column in pattern_columns if column in phase_one],
        errors="ignore",
    )
    return phase_one.merge(patterns, on="ticker", how="left", validate="one_to_one")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Screen Yahoo Finance symbols using a Stage 2 trend template."
    )
    parser.add_argument("--tickers", type=Path, default=Path("tickers.txt"))
    parser.add_argument("--output", type=Path, default=Path("screening_results.csv"))
    parser.add_argument(
        "--pattern-output", type=Path, default=Path("pattern_results.csv")
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".yfinance-cache"),
        help="Writable directory for yfinance's SQLite caches.",
    )
    parser.add_argument("--min-rs", type=float, default=70)
    parser.add_argument(
        "--ma200-lookback",
        type=int,
        default=21,
        help="Trading sessions used to confirm a rising MA200 (21 is about one month).",
    )
    parser.add_argument(
        "--technical-only",
        action="store_true",
        help="Skip Yahoo fundamental calls.",
    )
    parser.add_argument(
        "--fundamentals-only",
        action="store_true",
        help=(
            "Reuse technical results already in --output and fetch fundamentals "
            "only for technical passers; no price history is downloaded."
        ),
    )
    parser.add_argument(
        "--patterns-only",
        action="store_true",
        help=(
            "Read Phase 1 passers from --output, download OHLCV only for them, "
            "and write chart-pattern candidates to --pattern-output."
        ),
    )
    parser.add_argument(
        "--require-fundamentals",
        action="store_true",
        help="Only mark final_pass when at least 3 of 5 fundamental triggers pass.",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.25,
        help="Delay between per-ticker fundamental requests.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    continuation_modes = sum((args.technical_only, args.fundamentals_only, args.patterns_only))
    if continuation_modes > 1:
        print(
            "--technical-only, --fundamentals-only, and --patterns-only "
            "cannot be used together.",
            file=sys.stderr,
        )
        return 2

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    yf.set_tz_cache_location(str(args.cache_dir.resolve()))

    if args.patterns_only:
        try:
            frame = load_technical_results(args.output)
            patterns = add_patterns_to_results(frame)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        patterns = _round_output(patterns)
        patterns = patterns.sort_values(
            ["pattern_score", "rs_rank"],
            ascending=False,
            na_position="last",
        )
        args.pattern_output.parent.mkdir(parents=True, exist_ok=True)
        patterns.to_csv(args.pattern_output, index=False)
        candidates = patterns[patterns["pattern_score"] > 0]
        print(f"Saved {len(patterns)} Phase 2 evaluations to {args.pattern_output}")
        if candidates.empty:
            print("No conservative chart-pattern candidates were detected.")
        else:
            display_columns = [
                column
                for column in (
                    "ticker",
                    "pattern_score",
                    "pattern_candidates",
                    "rs_rank",
                    "fundamental_score",
                )
                if column in candidates
            ]
            print(candidates[display_columns].to_string(index=False))
        return 0

    if args.fundamentals_only:
        try:
            frame = load_technical_results(args.output)
            frame = add_fundamentals_to_results(frame, args.request_delay)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2

        sort_columns = [
            column
            for column in ("final_pass", "fundamental_score", "rs_rank")
            if column in frame
        ]
        frame = frame.sort_values(sort_columns, ascending=False, na_position="last")
        frame = _round_output(frame)
        frame.to_csv(args.output, index=False)
        print(f"Updated {len(frame)} existing results in {args.output}")
        passing = frame[frame["final_pass"]]
        if passing.empty:
            print("No symbols passed both technical and fundamental gates.")
        else:
            display_columns = [
                column
                for column in (
                    "ticker",
                    "price",
                    "rs_rank",
                    "fundamental_score",
                    "fundamental_checks_available",
                )
                if column in passing
            ]
            print(passing[display_columns].to_string(index=False))
        return 0

    if not args.tickers.exists():
        print(f"Ticker file not found: {args.tickers}", file=sys.stderr)
        return 2
    if args.ma200_lookback < 1:
        print("--ma200-lookback must be at least 1", file=sys.stderr)
        return 2

    tickers = read_tickers(args.tickers)
    if not tickers:
        print("Ticker file contains no symbols.", file=sys.stderr)
        return 2

    print(f"Downloading price history for {len(tickers)} symbols...")
    try:
        closes = download_closes(tickers)
    except Exception as exc:
        print(f"Price download failed: {exc}", file=sys.stderr)
        return 1

    technicals, skipped = screen_technicals(
        closes, min_rs=args.min_rs, ma200_lookback=args.ma200_lookback
    )
    rows: list[dict[str, Any]] = []
    technical_passes = [result for result in technicals if result.technical_pass]
    print(
        f"Technical pass: {len(technical_passes)}/{len(technicals)} "
        f"({len(skipped)} skipped for insufficient data)."
    )

    for result in technicals:
        row = asdict(result)
        if not args.technical_only and result.technical_pass:
            print(f"Checking fundamentals: {result.ticker}")
            row.update(asdict(evaluate_fundamentals(result.ticker)))
            time.sleep(max(args.request_delay, 0))
        rows.append(row)

    frame = pd.DataFrame(rows)
    if frame.empty:
        print("No symbols had enough history to evaluate.", file=sys.stderr)
        return 1

    if "fundamental_pass" not in frame:
        frame["fundamental_pass"] = pd.NA
    frame["final_pass"] = frame["technical_pass"]
    if args.require_fundamentals:
        fundamental_pass = frame["fundamental_pass"].astype("boolean").fillna(False)
        frame["final_pass"] = (
            frame["technical_pass"].astype(bool) & fundamental_pass
        )

    sort_columns = [
        column
        for column in ("final_pass", "fundamental_score", "rs_rank")
        if column in frame
    ]
    frame = frame.sort_values(sort_columns, ascending=False, na_position="last")
    frame = _round_output(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)

    print(f"Saved {len(frame)} evaluated symbols to {args.output}")
    passing = frame[frame["final_pass"]]
    if passing.empty:
        print("No symbols passed the selected gates.")
    else:
        display_columns = [
            column
            for column in (
                "ticker",
                "price",
                "rs_rank",
                "fundamental_score",
                "fundamental_checks_available",
            )
            if column in passing
        ]
        print(passing[display_columns].to_string(index=False))

    if skipped:
        print("Skipped: " + ", ".join(f"{key} ({value})" for key, value in skipped.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
