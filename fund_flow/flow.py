"""Core money flow calculation engine.

Method: Money Flow Index (MFI) variant
  - Typical Price = (High + Low + Close) / 3
  - Raw Money Flow = Typical Price x Volume
  - If TP_today > TP_yesterday -> positive (buying pressure)
  - If TP_today < TP_yesterday -> negative (selling pressure)
  - Net Flow = sum(positive) - sum(negative) over rolling window

This is a volume-weighted flow proxy, not institutional order data.
Honest framing matters.
"""

import pandas as pd
import numpy as np


def calc_money_flow(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate raw money flow for a single stock.

    Input df must have columns: high, low, close, volume
    Returns df with added columns:
        typical_price, raw_money_flow, flow_direction, positive_flow, negative_flow
    """
    df = df.copy()

    df["typical_price"] = (df["high"] + df["low"] + df["close"]) / 3
    df["raw_money_flow"] = df["typical_price"] * df["volume"]

    # Direction: compare today's TP to yesterday's
    df["tp_change"] = df["typical_price"].diff()
    df["flow_direction"] = np.where(df["tp_change"] > 0, 1, np.where(df["tp_change"] < 0, -1, 0))

    df["positive_flow"] = np.where(df["flow_direction"] > 0, df["raw_money_flow"], 0)
    df["negative_flow"] = np.where(df["flow_direction"] < 0, df["raw_money_flow"], 0)

    return df


def calc_net_flow(
    df: pd.DataFrame,
    window: int = 20,
) -> pd.DataFrame:
    """
    Calculate rolling net flow = sum(positive) - sum(negative) over window.

    Also computes:
        - net_flow_ratio: positive / (positive + negative) — MFI-like [0, 1]
        - net_flow_pct: net_flow / avg(raw_money_flow) — normalized magnitude
    """
    df = df.copy()

    df["pos_flow_sum"] = df["positive_flow"].rolling(window, min_periods=window).sum()
    df["neg_flow_sum"] = df["negative_flow"].rolling(window, min_periods=window).sum()
    df["net_flow"] = df["pos_flow_sum"] - df["neg_flow_sum"]

    total = df["pos_flow_sum"] + df["neg_flow_sum"]
    df["net_flow_ratio"] = np.where(total > 0, df["pos_flow_sum"] / total, 0.5)

    avg_flow = df["raw_money_flow"].rolling(window, min_periods=window).mean()
    df["net_flow_pct"] = np.where(avg_flow > 0, df["net_flow"] / (avg_flow * window), 0)

    return df


def process_universe(
    ohlcv_data: dict[str, pd.DataFrame],
    window: int = 20,
) -> dict[str, pd.DataFrame]:
    """
    Run flow calculation on every stock in the universe.

    Returns {symbol: DataFrame with flow columns}.
    """
    results = {}

    for symbol, df in ohlcv_data.items():
        required = {"high", "low", "close", "volume"}
        if not required.issubset(df.columns):
            continue

        try:
            flow_df = calc_money_flow(df)
            flow_df = calc_net_flow(flow_df, window=window)
            results[symbol] = flow_df
        except Exception:
            continue

    return results


def latest_flow_summary(flow_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Extract the most recent flow metrics per stock into a summary table.

    Returns DataFrame: symbol, date, net_flow, net_flow_ratio, net_flow_pct,
                       close, volume, typical_price
    """
    rows = []
    for symbol, df in flow_data.items():
        last = df.dropna(subset=["net_flow"]).iloc[-1] if not df.dropna(subset=["net_flow"]).empty else None
        if last is not None:
            rows.append({
                "symbol": symbol,
                "date": last.get("date", None),
                "close": last["close"],
                "volume": last["volume"],
                "net_flow": last["net_flow"],
                "net_flow_ratio": last["net_flow_ratio"],
                "net_flow_pct": last["net_flow_pct"],
            })

    return pd.DataFrame(rows).sort_values("net_flow_pct", ascending=False).reset_index(drop=True)
