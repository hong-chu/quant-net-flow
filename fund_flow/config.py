"""Configuration and universe definitions."""

from dataclasses import dataclass, field
from typing import Optional


# --- Default stock universes by sector (S&P 500 representative names) ---
# Kept small for speed; user can override via YAML config.

SP500_SECTORS = {
    "Technology": [
        "AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "AMD", "ADBE", "CSCO", "INTC",
        "QCOM", "TXN", "AMAT", "NOW", "INTU", "MU", "LRCX", "KLAC", "SNPS", "CDNS",
    ],
    "Healthcare": [
        "UNH", "JNJ", "LLY", "ABBV", "MRK", "PFE", "TMO", "ABT", "DHR", "AMGN",
        "BMY", "MDT", "GILD", "ISRG", "VRTX", "SYK", "BSX", "REGN", "ZTS", "ELV",
    ],
    "Financials": [
        "BRK-B", "JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "SPGI", "BLK",
        "AXP", "C", "CB", "SCHW", "PGR", "CME", "ICE", "AON", "USB", "TFC",
    ],
    "Consumer Discretionary": [
        "AMZN", "TSLA", "HD", "MCD", "NKE", "LOW", "SBUX", "TJX", "BKNG", "CMG",
        "ORLY", "MAR", "GM", "F", "ROST", "DHI", "LEN", "YUM", "DKNG", "ABNB",
    ],
    "Communication Services": [
        "META", "GOOGL", "GOOG", "NFLX", "DIS", "CMCSA", "T", "VZ", "TMUS", "CHTR",
        "EA", "TTWO", "WBD", "MTCH", "LYV", "FOXA", "OMC", "RBLX", "SPOT", "RDDT",
    ],
    "Industrials": [
        "GE", "CAT", "RTX", "UNP", "HON", "DE", "BA", "LMT", "UPS", "ADP",
        "ETN", "GD", "NOC", "WM", "ITW", "EMR", "FDX", "CSX", "NSC", "PH",
    ],
    "Consumer Staples": [
        "PG", "KO", "PEP", "COST", "WMT", "PM", "MO", "MDLZ", "CL", "EL",
        "KMB", "GIS", "HSY", "SJM", "ADM", "STZ", "MKC", "CHD", "CLX", "KDP",
    ],
    "Energy": [
        "XOM", "CVX", "COP", "SLB", "EOG", "MPC", "PSX", "VLO", "OXY",
        "WMB", "KMI", "HAL", "DVN", "FANG", "BKR", "TRGP", "OKE", "CTRA",
        "DINO", "TPL",
    ],
    "Utilities": [
        "NEE", "DUK", "SO", "D", "AEP", "SRE", "EXC", "XEL", "ED", "WEC",
        "ES", "AWK", "DTE", "EIX", "PPL", "FE", "ETR", "CMS", "AES", "CEG",
    ],
    "Real Estate": [
        "PLD", "AMT", "EQIX", "CCI", "PSA", "O", "SPG", "WELL", "DLR", "VICI",
        "AVB", "EQR", "WY", "ARE", "MAA", "UDR", "ESS", "VTR", "DOC", "BXP",
    ],
    "Materials": [
        "LIN", "APD", "SHW", "ECL", "FCX", "NEM", "NUE", "DOW", "DD", "VMC",
        "MLM", "PPG", "CTVA", "IFF", "ALB", "CE", "EMN", "CF", "MOS", "FMC",
    ],
}


@dataclass
class PipelineConfig:
    """Configuration for a single pipeline run."""

    # Universe
    universe: dict[str, list[str]] = field(default_factory=lambda: SP500_SECTORS)

    # Data parameters
    lookback_days: int = 60          # trading days of history
    provider: str = "yfinance"       # OpenBB provider
    cache_dir: Optional[str] = None  # cache fetched data to disk

    # Flow calculation
    flow_window: int = 20            # rolling window for net flow aggregation (days)

    # Anomaly detection
    zscore_window: int = 20          # rolling window for Z-score
    zscore_threshold: float = 2.0    # |Z| above this = anomaly

    # LLM clustering
    anthropic_api_key: Optional[str] = None
    llm_model: str = "claude-haiku-4-5-20251001"
    max_clusters: int = 8            # max themes the LLM should identify

    # Portfolio
    holdings: set[str] = field(default_factory=set)

    # Output
    output_dir: str = "."
    report_filename: str = "fund_flow_report.html"
