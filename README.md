# Quant Net Flow

**Bottom-up fund flow anomaly detection + LLM theme clustering.**

Part of the [Investment Insights Toolkit](#roadmap) — a growing collection of quantitative tools for systematic investment research.

---

## What It Does

Quant Net Flow scans a broad universe of US equities for abnormal money flow, then uses an LLM to identify what theme connects the flagged names.

Traditional fund flow analysis is top-down: pick a sector, then look at the stocks. This tool flips it — let the data surface the pattern, then let the LLM name it.

### Pipeline

```
Universe (top N stocks)
  → Fetch OHLCV data
  → Calculate money flow (TP-based direction × volume)
  → Compute rolling Z-scores on net flow ratio
  → Flag anomalies (|Z| > threshold)
  → LLM clusters anomalies into investment themes
  → Generate interactive HTML report
```

### Key Concepts

| Metric | Definition |
|--------|-----------|
| **Typical Price (TP)** | (High + Low + Close) / 3 |
| **Flow Direction** | If TP rises vs. prior bar → volume is "inflow"; otherwise "outflow" |
| **Net Flow Ratio** | positive_flow / (positive + negative), bounded [0, 1], 0.5 = neutral |
| **Z-Score** | (current_ratio − rolling_mean) / rolling_std — measures acceleration |
| **Composite Score** | flow_ratio × zscore — combines level and momentum |

### Four Quadrants

Stocks are classified into four quadrants based on flow direction and momentum:

| Quadrant | Flow | Z-Score | Meaning |
|----------|------|---------|---------|
| **Accumulation** | Net buying (>50%) | Accelerating (+Z) | Strong institutional buying |
| **Selling Dries Up** | Net selling (<50%) | Decelerating (−Z) | Selling pressure fading |
| **Distribution** | Net selling (<50%) | Accelerating (−Z) | Active institutional selling |
| **Profit-Taking** | Net buying (>50%) | Decelerating (+Z) | Buying momentum fading |

---

## Report Preview

The tool generates a self-contained interactive HTML report with:

- **Dashboard header** with key statistics (universe size, anomaly count, inflow/outflow split)
- **Portfolio section** with holdings summary cards and detailed table (when `--holdings` is used)
- **Fund Flow Anomaly Scatter** — all stocks plotted by flow ratio vs. Z-score, colored by quadrant
- **Sector flow bar charts** — net flow by sector
- **LLM-Identified Themes** — interactive sunburst chart showing how anomalous stocks cluster into investment themes
- **Top Movers by Quadrant** — compact two-column layout of the strongest movers in each quadrant
- **Flagged Anomalies Table** — sortable table with LLM-generated keyword descriptions, industry, Z-score, flow ratio, and composite score
- **Theme Detail Cards** — each theme with its catalyst hypothesis and member stocks

> See [`example_report.html`](example_report.html) for a full sample report.

---

## Quick Start

### Prerequisites

```bash
pip install pandas numpy openbb yfinance anthropic
```

### Basic Usage

```bash
# Scan top 2000 US stocks (default)
python main.py

# Faster: top 500 only
python main.py --top 500

# Use hardcoded S&P 500 subset (no screener needed)
python main.py --sp500

# Filter to specific sectors
python main.py --sectors Technology Energy

# With your portfolio holdings highlighted
python main.py --holdings "AAPL,GOOG,NVDA,TSLA,MSFT"

# Holdings from a CSV file (must have a 'symbol' column)
python main.py --holdings-file my_portfolio.csv

# Skip LLM clustering (no API key needed)
python main.py --no-llm

# Full example with portfolio
python main.py --top 1000 --lookback 80 --holdings "GOOG,NVDA,AMZN,MSFT,TSLA"
```

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `ANTHROPIC_API_KEY` | No | For LLM clustering via API. If not set, falls back to `claude` CLI. Use `--no-llm` to skip entirely. |

---

## CLI Options

```
python main.py [OPTIONS]

Universe:
  --top N              Top N US stocks by market cap (default: 2000)
  --sp500              Use hardcoded S&P 500 subset
  --sectors A B ...    Filter to specific sectors

Portfolio:
  --holdings SYM,SYM   Comma-separated list of holdings to highlight
  --holdings-file F    CSV file with a 'symbol' column

Data:
  --provider P         OpenBB data provider (default: yfinance)
  --lookback N         Trading days of history (default: 30)
  --cache-dir DIR      Cache fetched data to disk

Analysis:
  --flow-window N      Rolling flow window in days (default: 10)
  --zscore-window N    Rolling Z-score window (default: 14)
  --threshold F        Z-score anomaly threshold (default: 2.0)

LLM:
  --no-llm             Skip LLM clustering
  --llm-model M        Anthropic model (default: claude-haiku-4-5-20251001)

Output:
  --output FILE        Output HTML path (default: fund_flow_report.html)
  -v, --verbose        Debug logging
```

---

## Project Structure

```
quant-net-flow/
├── main.py                 # CLI entry point & pipeline orchestration
├── fund_flow/
│   ├── config.py           # PipelineConfig dataclass & S&P 500 universe
│   ├── universe.py         # Dynamic universe building via screener
│   ├── data.py             # OHLCV fetching & company profiles
│   ├── flow.py             # Money flow calculation (TP-based)
│   ├── anomaly.py          # Z-score computation & anomaly flagging
│   ├── cluster.py          # LLM theme clustering (API + CLI modes)
│   └── report.py           # Interactive HTML report generation
├── example_report.html     # Sample output for reference
└── README.md
```

---

## How It Works

### 1. Universe Construction
Fetches the top N US stocks by market cap using a screener, then maps each to its sector. If `--holdings` is provided, portfolio stocks are injected into the universe so they're always scanned.

### 2. Money Flow Calculation
For each stock, calculates a rolling net flow ratio based on typical price direction and volume. This gives a [0, 1] measure of buying vs. selling pressure.

### 3. Anomaly Detection
Computes a Z-score on each stock's latest flow ratio against its own rolling history. Stocks with |Z| > threshold are flagged as anomalies — they're experiencing statistically unusual fund flow.

### 4. LLM Theme Clustering
The anomalous stocks (plus portfolio holdings) are sent to Claude with their company descriptions, sectors, and flow data. The LLM identifies connecting themes — not generic labels like "Technology", but specific catalysts like "AI inference chip demand" or "GLP-1 supply chain expansion."

### 5. Report Generation
Everything is rendered into a single self-contained HTML file with interactive Plotly charts, sortable tables, and a clean dashboard layout. No external dependencies — just open the file in a browser.

---

## Portfolio Mode

When you pass `--holdings`, the report adds:

- **Portfolio summary cards** showing how many of your holdings are in each quadrant
- **Star markers** on the scatter chart for your stocks
- **Highlighted rows** in the anomaly table
- **Priority inclusion** in LLM clustering — the LLM is prompted to connect your holdings to the broader flow themes
- **Color-coded names** in the Top Movers panel (green for favorable quadrants, red for unfavorable)

This helps answer: *"How do my holdings relate to the broader market flow patterns?"*

---

## Roadmap

Quant Net Flow is the first tool in a planned **Investment Insights Toolkit** — a suite of quantitative analysis tools that can be used independently or combined:

| Tool | Status | Description |
|------|--------|-------------|
| **Quant Net Flow** | v0.1.0 | Fund flow anomaly detection + LLM theme clustering |
| Earnings Signal | Planned | Post-earnings drift & revision momentum scanner |
| Options Flow | Planned | Unusual options activity detection |
| Macro Regime | Planned | Macro regime classification & sector rotation signals |
| Portfolio Lens | Planned | Multi-tool integration dashboard |

The long-term vision: each tool generates structured output that can feed into a unified dashboard, enabling systematic investment research from multiple angles.

---

## License

MIT
