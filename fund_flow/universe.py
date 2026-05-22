"""Dynamic stock universe — fetch top US stocks by market cap via screener."""

import logging
import time
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

CACHE_FILE = "universe_cache.csv"
SECTOR_CACHE_FILE = "sector_cache.csv"

MARKET_CAP_RANGES = [
    (500_000_000_000, None),
    (100_000_000_000, 500_000_000_000),
    (50_000_000_000, 100_000_000_000),
    (20_000_000_000, 50_000_000_000),
    (10_000_000_000, 20_000_000_000),
    (7_000_000_000, 10_000_000_000),
    (5_000_000_000, 7_000_000_000),
    (3_500_000_000, 5_000_000_000),
    (2_000_000_000, 3_500_000_000),
    (1_500_000_000, 2_000_000_000),
    (1_000_000_000, 1_500_000_000),
]

US_EXCHANGES = {"NYQ", "NMS", "NCM", "NGM", "ASE", "PCX", "BTS"}


def fetch_universe(
    top_n: int = 2000,
    cache_dir: Optional[str] = None,
    max_age_hours: int = 24,
) -> pd.DataFrame:
    """
    Fetch top US stocks by market cap using OpenBB screener.

    Returns DataFrame with columns: symbol, name, market_cap, sector
    Caches results to disk to avoid repeated screener calls.
    """
    if cache_dir:
        cache_path = Path(cache_dir) / CACHE_FILE
        if cache_path.exists():
            import os
            age_hours = (time.time() - os.path.getmtime(cache_path)) / 3600
            if age_hours < max_age_hours:
                logger.info(f"Loading cached universe ({age_hours:.1f}h old)")
                df = pd.read_csv(cache_path)
                return df.head(top_n)

    logger.info(f"Fetching top {top_n} US stocks by market cap...")
    df = _screener_fetch()

    if cache_dir:
        cache_path = Path(cache_dir) / CACHE_FILE
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
        logger.info(f"Cached {len(df)} stocks to {cache_path}")

    return df.head(top_n)


def _screener_fetch() -> pd.DataFrame:
    from openbb import obb

    all_dfs = []

    for mn, mx in MARKET_CAP_RANGES:
        kwargs = {"provider": "yfinance", "mktcap_min": mn, "price_min": 2}
        if mx:
            kwargs["mktcap_max"] = mx

        label = f">${mn / 1e9:.0f}B" if not mx else f"${mn / 1e9:.0f}B–${mx / 1e9:.0f}B"

        try:
            resp = obb.equity.screener(**kwargs)
            df = resp.to_dataframe()
            logger.info(f"  {label}: {len(df)} stocks")
            all_dfs.append(df)
        except Exception as e:
            logger.warning(f"  {label}: screener failed — {e}")

        time.sleep(0.3)

    if not all_dfs:
        logger.error("Screener returned no data")
        return pd.DataFrame(columns=["symbol", "name", "market_cap", "sector"])

    combined = pd.concat(all_dfs, ignore_index=True)
    combined = combined.drop_duplicates(subset="symbol")

    if "exchange" in combined.columns:
        combined = combined[combined["exchange"].isin(US_EXCHANGES)]

    combined = combined[combined["market_cap"].notna()]
    combined = combined.sort_values("market_cap", ascending=False).reset_index(drop=True)

    cols = ["symbol", "name", "market_cap"]
    if "sector" in combined.columns:
        cols.append("sector")

    result = combined[cols].copy()

    logger.info(f"Universe: {len(result)} US stocks, "
                f"${result['market_cap'].iloc[0] / 1e9:.0f}B — "
                f"${result['market_cap'].iloc[-1] / 1e9:.1f}B")

    return result


def fetch_sector_map(
    symbols: list[str],
    cache_dir: str | None = None,
    max_age_hours: int = 168,
) -> dict[str, str]:
    """
    Fetch sector for each symbol via yfinance. Caches aggressively (7 days default)
    since sectors don't change often.
    """
    import yfinance as yf

    cached = {}
    cache_path = None
    if cache_dir:
        cache_path = Path(cache_dir) / SECTOR_CACHE_FILE
        if cache_path.exists():
            import os
            age_hours = (time.time() - os.path.getmtime(cache_path)) / 3600
            if age_hours < max_age_hours:
                df = pd.read_csv(cache_path)
                cached = dict(zip(df["symbol"], df["sector"]))

    missing = [s for s in symbols if s not in cached]
    if not missing:
        return {s: cached[s] for s in symbols if s in cached}

    logger.info(f"Fetching sectors for {len(missing)} stocks...")
    for i, sym in enumerate(missing):
        try:
            info = yf.Ticker(sym).info
            cached[sym] = info.get("sector", "Other")
        except Exception:
            cached[sym] = "Other"

        if (i + 1) % 50 == 0:
            logger.info(f"  {i + 1}/{len(missing)} sectors fetched")
            time.sleep(0.5)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([
            {"symbol": s, "sector": sec} for s, sec in cached.items()
        ]).to_csv(cache_path, index=False)
        logger.info(f"Cached {len(cached)} sectors to {cache_path}")

    return {s: cached.get(s, "Other") for s in symbols}


def universe_to_sector_dict(
    df: pd.DataFrame,
    sector_map: dict[str, str] | None = None,
) -> dict[str, list[str]]:
    """Convert universe DataFrame to {sector: [symbols]} dict for the pipeline."""
    if sector_map:
        result: dict[str, list[str]] = {}
        for sym in df["symbol"]:
            sector = sector_map.get(sym, "Other")
            result.setdefault(sector, []).append(sym)
        return result

    if "sector" not in df.columns or df["sector"].isna().all():
        return {"All": df["symbol"].tolist()}

    result = {}
    for sector, group in df.groupby("sector"):
        if pd.isna(sector) or sector == "":
            sector = "Other"
        result[sector] = group["symbol"].tolist()

    return result
