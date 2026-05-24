"""Data fetching layer — OpenBB with fallback handling."""

import logging
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd

from .config import PipelineConfig

logger = logging.getLogger(__name__)

OHLCV_COLUMNS = ["date", "open", "high", "low", "close", "volume"]

COLUMN_ALIASES = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Volume": "volume",
    "Adj Close": "adj_close",
    "adj_close": "adj_close",
    "Date": "date",
}


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names and ensure 'date' is a column, not the index."""
    if df.index.name in ("date", "Date", "datetime", "timestamp"):
        df = df.reset_index()

    df.columns = [COLUMN_ALIASES.get(c, c) for c in df.columns]

    if "date" not in df.columns:
        for candidate in ("datetime", "timestamp", "time"):
            if candidate in df.columns:
                df = df.rename(columns={candidate: "date"})
                break

    return df


def _calc_start_date(lookback_days: int) -> str:
    """Convert trading-day lookback to a calendar start date (rough: x1.5)."""
    calendar_days = int(lookback_days * 1.5) + 10
    return (datetime.now() - timedelta(days=calendar_days)).strftime("%Y-%m-%d")


def fetch_ohlcv(
    symbols: list[str],
    config: PipelineConfig,
) -> dict[str, pd.DataFrame]:
    """
    Fetch OHLCV data for a list of symbols via OpenBB.

    Returns {symbol: DataFrame} where each DF has columns:
        date, open, high, low, close, volume
    """
    from openbb import obb

    start = _calc_start_date(config.lookback_days)
    results: dict[str, pd.DataFrame] = {}
    failed: list[str] = []

    batch_size = 20
    batches = [symbols[i : i + batch_size] for i in range(0, len(symbols), batch_size)]

    for batch_idx, batch in enumerate(batches):
        ticker_str = ",".join(batch)
        logger.info(f"Fetching OHLCV: {ticker_str}")

        for attempt in range(3):
            try:
                resp = obb.equity.price.historical(
                    ticker_str,
                    provider=config.provider,
                    start_date=start,
                )
                df = resp.to_dataframe()

                if df.empty:
                    failed.extend(batch)
                    break

                df = _normalize_df(df)

                if "symbol" in df.columns:
                    for sym, sdf in df.groupby("symbol"):
                        sdf = sdf.sort_values("date").reset_index(drop=True)
                        results[sym] = sdf
                else:
                    sym = batch[0]
                    df = df.sort_values("date").reset_index(drop=True)
                    results[sym] = df

                break

            except Exception as e:
                err_str = str(e).lower()
                if attempt < 2 and ("rate" in err_str or "429" in err_str or "too many" in err_str):
                    wait = 5 * (attempt + 1)
                    logger.warning(f"Rate limited, retrying in {wait}s...")
                    time.sleep(wait)
                    continue
                logger.warning(f"Batch fetch failed for {ticker_str}: {e}")
                failed.extend(batch)
                break

        if batch_idx < len(batches) - 1:
            time.sleep(0.5)

    if failed:
        logger.warning(f"{len(failed)} symbols failed: {failed[:10]}...")

    return results


def _sector_lookup(config: PipelineConfig) -> dict[str, str]:
    """Build symbol -> sector map from the universe config."""
    lookup = {}
    for sector, syms in config.universe.items():
        for s in syms:
            lookup[s] = sector
    return lookup


def fetch_profiles(
    symbols: list[str],
    config: PipelineConfig,
) -> pd.DataFrame:
    """
    Fetch company profiles (sector, industry, description) via OpenBB.

    Returns DataFrame with columns: symbol, sector, industry, description, name
    """
    from openbb import obb

    sector_map = _sector_lookup(config)
    rows = []

    for i, sym in enumerate(symbols):
        try:
            resp = obb.equity.profile(sym, provider=config.provider)
            df = resp.to_dataframe()
            if not df.empty:
                row = df.iloc[0]
                rows.append({
                    "symbol": sym,
                    "name": row.get("name", sym),
                    "sector": row.get("sector", sector_map.get(sym, "Unknown")),
                    "industry": row.get("industry",
                                  row.get("industry_category", "Unknown")),
                    "description": row.get("long_business_summary",
                                  row.get("long_description",
                                  row.get("description", ""))),
                })
            else:
                rows.append(_fallback_profile(sym, sector_map))
        except Exception as e:
            logger.debug(f"Profile fetch failed for {sym}: {e}")
            rows.append(_fallback_profile(sym, sector_map))

        if (i + 1) % 10 == 0 and i + 1 < len(symbols):
            time.sleep(0.5)

    return pd.DataFrame(rows)


def _fallback_profile(sym: str, sector_map: dict[str, str] | None = None) -> dict:
    return {
        "symbol": sym,
        "name": sym,
        "sector": (sector_map or {}).get(sym, "Unknown"),
        "industry": "Unknown",
        "description": "",
    }


def get_all_symbols(config: PipelineConfig) -> list[str]:
    """Flatten universe dict into a deduplicated symbol list."""
    seen = set()
    symbols = []
    for sector_symbols in config.universe.values():
        for s in sector_symbols:
            if s not in seen:
                seen.add(s)
                symbols.append(s)
    return symbols


def cache_path(config: PipelineConfig, name: str) -> Optional[Path]:
    """Return cache file path if caching is enabled."""
    if config.cache_dir:
        p = Path(config.cache_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p / f"{name}.parquet"
    return None
