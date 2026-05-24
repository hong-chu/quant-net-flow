#!/usr/bin/env python3
"""
Fund Flow Skill — Bottom-Up Anomaly Detection + LLM Clustering

Scans a universe of stocks for abnormal fund flow, then uses an LLM
to identify what theme connects the flagged names.

Usage:
    python main.py                              # top 2000 US stocks by market cap
    python main.py --top 500                    # top 500 only (faster)
    python main.py --sp500                      # use hardcoded S&P 500 subset
    python main.py --sectors Technology Energy   # filter to specific sectors
    python main.py --threshold 1.5              # lower z-score threshold
    python main.py --no-llm                     # skip LLM clustering
    python main.py --lookback 30                # 30 trading days of history
    python main.py --cache-dir .cache           # cache data to disk

Environment variables:
    ANTHROPIC_API_KEY   — required for LLM clustering (skip with --no-llm)
    OPENBB_FMP_API_KEY  — required if --provider fmp
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd

from fund_flow.config import PipelineConfig, SP500_SECTORS
from fund_flow.data import fetch_ohlcv, fetch_profiles, get_all_symbols
from fund_flow.flow import process_universe, latest_flow_summary
from fund_flow.anomaly import calc_flow_zscore, flag_anomalies, anomaly_summary
from fund_flow.cluster import cluster_anomalies, themes_to_dataframe
from fund_flow.report import generate_report
from fund_flow.universe import fetch_universe, fetch_sector_map, universe_to_sector_dict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fund Flow Bottom-Up Anomaly Scanner")
    p.add_argument("--top", type=int, default=2000, help="Top N US stocks by market cap (default: 2000)")
    p.add_argument("--sp500", action="store_true", help="Use hardcoded S&P 500 subset instead of screener")
    p.add_argument("--provider", default="yfinance", help="OpenBB data provider")
    p.add_argument("--lookback", type=int, default=30, help="Trading days of history")
    p.add_argument("--flow-window", type=int, default=10, help="Rolling flow window (days)")
    p.add_argument("--zscore-window", type=int, default=14, help="Rolling Z-score window")
    p.add_argument("--threshold", type=float, default=2.0, help="Z-score anomaly threshold")
    p.add_argument("--sectors", nargs="*", default=None, help="Only scan these sectors")
    p.add_argument("--no-llm", action="store_true", help="Skip LLM clustering step")
    p.add_argument("--llm-model", default="claude-haiku-4-5-20251001", help="Anthropic model for clustering")
    p.add_argument("--output", default="fund_flow_report.html", help="Output HTML file path")
    p.add_argument("--cache-dir", default=None, help="Directory to cache fetched data")
    p.add_argument("--holdings", type=str, default=None, help="Comma-separated list of holdings (e.g. AAPL,GOOG,MSFT)")
    p.add_argument("--holdings-file", type=str, default=None, help="CSV file with a 'symbol' column of holdings")
    p.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    return p.parse_args()


def _load_holdings(args) -> set[str]:
    """Load holdings from CLI args and/or CSV file."""
    import pandas as pd
    holdings = set()
    if args.holdings:
        for s in args.holdings.split(","):
            s = s.strip().upper()
            if s:
                holdings.add(s)
    if args.holdings_file:
        path = Path(args.holdings_file)
        if not path.exists():
            logger.error(f"Holdings file not found: {path}")
            sys.exit(1)
        df = pd.read_csv(path)
        # Case-insensitive column lookup
        col = None
        for c in df.columns:
            if c.strip().lower() == "symbol":
                col = c
                break
        if col is None:
            logger.error(f"Holdings CSV must have a 'symbol' column. Found: {list(df.columns)}")
            sys.exit(1)
        for sym in df[col].dropna():
            holdings.add(str(sym).strip().upper())
    return holdings


def main():
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # --- Build universe ---
    if args.sp500:
        universe = SP500_SECTORS
        if args.sectors:
            universe = {k: v for k, v in SP500_SECTORS.items() if k in args.sectors}
            if not universe:
                logger.error(f"No matching sectors. Available: {list(SP500_SECTORS.keys())}")
                sys.exit(1)
    else:
        logger.info(f"Building universe: top {args.top} US stocks by market cap...")
        cache = args.cache_dir or ".cache"
        universe_df = fetch_universe(top_n=args.top, cache_dir=cache)
        sector_map_data = fetch_sector_map(universe_df["symbol"].tolist(), cache_dir=cache)
        universe = universe_to_sector_dict(universe_df, sector_map=sector_map_data)
        if args.sectors:
            universe = {k: v for k, v in universe.items() if k in args.sectors}
            if not universe:
                logger.error(f"No matching sectors. Available: {list(universe.keys())}")
                sys.exit(1)

    # --- Load holdings ---
    holdings = _load_holdings(args)
    if holdings:
        logger.info(f"Portfolio: {len(holdings)} holdings loaded")
        # Inject holdings into universe so they're always scanned
        all_universe_syms = {s for syms in universe.values() for s in syms}
        missing = holdings - all_universe_syms
        if missing:
            universe.setdefault("Portfolio", []).extend(sorted(missing))
            logger.info(f"  Added {len(missing)} holdings not in top {args.top}: {', '.join(sorted(missing))}")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not args.no_llm and not api_key:
        logger.info("No ANTHROPIC_API_KEY — will use claude CLI for clustering.")

    config = PipelineConfig(
        universe=universe,
        holdings=holdings,
        lookback_days=args.lookback,
        provider=args.provider,
        flow_window=args.flow_window,
        zscore_window=args.zscore_window,
        zscore_threshold=args.threshold,
        anthropic_api_key=api_key,
        llm_model=args.llm_model,
        output_dir=".",
        report_filename=args.output,
        cache_dir=args.cache_dir,
    )

    symbols = get_all_symbols(config)
    logger.info(f"Universe: {len(symbols)} stocks across {len(config.universe)} sectors")

    # --- Step 1: Fetch data ---
    logger.info("Step 1/5: Fetching OHLCV data...")
    ohlcv = fetch_ohlcv(symbols, config)
    logger.info(f"  Got data for {len(ohlcv)}/{len(symbols)} stocks")

    if len(ohlcv) < 10:
        logger.error("Too few stocks returned. Check your provider/network.")
        sys.exit(1)

    # --- Step 2: Calculate flow ---
    logger.info("Step 2/5: Calculating money flow...")
    flow_data = process_universe(ohlcv, window=config.flow_window)
    flow_summary = latest_flow_summary(flow_data)
    logger.info(f"  Flow calculated for {len(flow_data)} stocks")

    # --- Step 3: Detect anomalies ---
    logger.info("Step 3/5: Detecting anomalies...")
    zscore_df = calc_flow_zscore(flow_data, window=config.zscore_window)
    anomalies = flag_anomalies(zscore_df, threshold=config.zscore_threshold)
    logger.info(f"  {len(anomalies)} anomalies found (|Z| > {config.zscore_threshold})")

    if not anomalies.empty:
        inflows = anomalies[anomalies["direction"] == "inflow_surge"]
        outflows = anomalies[anomalies["direction"] == "outflow_surge"]
        logger.info(f"    Inflow surges: {len(inflows)}")
        logger.info(f"    Outflow surges: {len(outflows)}")

    # --- Step 4: Fetch profiles + LLM clustering ---
    logger.info("Step 4/5: Fetching company profiles...")
    profile_symbols = list(set(
        anomalies["symbol"].tolist() +
        flow_summary.head(20)["symbol"].tolist() +
        flow_summary.tail(20)["symbol"].tolist() +
        list(config.holdings)
    ))
    profiles = fetch_profiles(profile_symbols, config)

    anomaly_detail = anomaly_summary(anomalies, profiles)

    # Build clustering input: anomalies + non-anomalous holdings
    cluster_input = anomaly_detail
    if config.holdings and not zscore_df.empty:
        existing_syms = set(anomaly_detail["symbol"].tolist()) if not anomaly_detail.empty else set()
        missing_holdings = config.holdings - existing_syms
        if missing_holdings:
            import numpy as np
            holdings_rows = zscore_df[zscore_df["symbol"].isin(missing_holdings)].copy()
            if not holdings_rows.empty:
                holdings_rows["direction"] = np.where(
                    holdings_rows["zscore"] > 0, "inflow_surge", "outflow_surge"
                )
                holdings_rows["score"] = holdings_rows["net_flow_pct"] * holdings_rows["zscore"]
                holdings_detail = anomaly_summary(holdings_rows, profiles)
                cluster_input = pd.concat([anomaly_detail, holdings_detail], ignore_index=True)
                cluster_input = cluster_input.sort_values("score", ascending=False).reset_index(drop=True)
                logger.info(f"  Added {len(holdings_rows)} portfolio stocks to clustering input")

    cluster_result = None
    themes_df = None

    if not args.no_llm and not cluster_input.empty:
        logger.info("Step 5/5: LLM clustering anomalies...")
        cluster_result = cluster_anomalies(
            cluster_input,
            api_key=config.anthropic_api_key,
            model=config.llm_model,
            flow_window=config.flow_window,
            max_clusters=config.max_clusters,
            holdings=config.holdings,
        )
        themes_df = themes_to_dataframe(cluster_result)
        n_themes = len(cluster_result.get("themes", []))
        logger.info(f"  {n_themes} themes identified")
    else:
        logger.info("Step 5/5: Skipping LLM clustering")

    # --- Step 6: Generate report ---
    logger.info("Generating HTML report...")
    config_summary = {
        "provider": config.provider,
        "lookback_days": config.lookback_days,
        "flow_window": config.flow_window,
        "zscore_threshold": config.zscore_threshold,
        "llm_model": config.llm_model if not args.no_llm else "skipped",
        "universe_size": len(symbols),
    }

    # Build sector map from universe config
    sector_map = {}
    for sector, syms in config.universe.items():
        for s in syms:
            sector_map[s] = sector

    report_path = generate_report(
        flow_summary=flow_summary,
        zscore_df=zscore_df,
        anomaly_df=anomaly_detail if not anomaly_detail.empty else anomalies,
        profiles=profiles,
        cluster_result=cluster_result,
        themes_df=themes_df,
        config_summary=config_summary,
        output_path=config.report_filename,
        flow_data=flow_data,
        sector_map=sector_map,
        holdings=config.holdings,
    )

    logger.info(f"Report saved to: {report_path}")
    logger.info("Done.")


if __name__ == "__main__":
    main()
