"""Anomaly detection via rolling Z-scores on net flow.

Bottom-up mode entry point: instead of asking "how is money flowing into X sector?",
we ask "which stocks have abnormal flow right now?" and then figure out what connects them.
"""

import pandas as pd
import numpy as np


def calc_flow_zscore(
    flow_data: dict[str, pd.DataFrame],
    window: int = 20,
) -> pd.DataFrame:
    """
    For each stock, compute a Z-score on the latest net_flow_ratio
    relative to its own rolling history.

    net_flow_ratio = positive_flow / (positive_flow + negative_flow), bounded [0, 1].
    Centered at 0.5 (neutral). >0.5 = net buying, <0.5 = net selling.

    Returns DataFrame: symbol, net_flow_pct, flow_mean, flow_std, zscore, date
    """
    rows = []

    for symbol, df in flow_data.items():
        series = df["net_flow_ratio"].dropna()
        if len(series) < window:
            continue

        recent = series.iloc[-1]
        history = series.iloc[-(window + 1) : -1]

        if history.std() == 0:
            continue

        z = (recent - history.mean()) / history.std()

        rows.append({
            "symbol": symbol,
            "date": df["date"].iloc[-1] if "date" in df.columns else None,
            "net_flow_pct": recent,
            "flow_mean": history.mean(),
            "flow_std": history.std(),
            "zscore": z,
        })

    return pd.DataFrame(rows).sort_values("zscore", key=abs, ascending=False).reset_index(drop=True)


def flag_anomalies(
    zscore_df: pd.DataFrame,
    threshold: float = 2.0,
) -> pd.DataFrame:
    """
    Flag stocks with |Z-score| > threshold.

    Returns subset of zscore_df with an added 'direction' column:
        'inflow_surge'  if zscore > threshold
        'outflow_surge' if zscore < -threshold
    """
    anomalies = zscore_df[zscore_df["zscore"].abs() > threshold].copy()
    anomalies["direction"] = np.where(
        anomalies["zscore"] > 0, "inflow_surge", "outflow_surge"
    )
    return anomalies.reset_index(drop=True)


def anomaly_summary(
    anomalies: pd.DataFrame,
    profiles: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge anomaly flags with company profiles for context.

    Returns DataFrame with: symbol, name, sector, industry, description,
                            zscore, direction, net_flow_pct
    """
    if anomalies.empty:
        return anomalies

    merged = anomalies.merge(
        profiles[["symbol", "name", "sector", "industry", "description"]],
        on="symbol",
        how="left",
    )

    # Fill missing profiles
    for col in ["name", "sector", "industry"]:
        merged[col] = merged[col].fillna("Unknown")
    merged["description"] = merged["description"].fillna("")

    merged["score"] = merged["net_flow_pct"] * merged["zscore"]
    return merged.sort_values("score", ascending=False).reset_index(drop=True)
