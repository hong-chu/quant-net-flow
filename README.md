# Quant Net Flow

**Find where the money is moving — before the headlines explain why.**

Part of the [Investment Insights Toolkit](#roadmap) — a growing suite of tools for smarter investment research.

---

## The Idea

Every day, billions of dollars flow in and out of stocks. Most of this movement happens quietly — no news, no headlines. But when many stocks in a related group suddenly see unusual buying or selling at the same time, something is going on.

**Quant Net Flow** detects these patterns automatically. It scans 1,000+ US stocks, flags the ones with abnormal money flow, and then asks an AI: *"What story connects these stocks?"*

Traditional analysis is top-down: start with a thesis, then check the data. This tool flips it — **let the data surface the pattern first**, then figure out why.

### What You Get

A single interactive HTML report that shows you:
- Which stocks have unusual buying or selling pressure right now
- What investment themes the AI thinks are driving the flow
- How your portfolio holdings fit into the bigger picture

---

## Report Walkthrough

### Dashboard Overview

At a glance: how many stocks were scanned, how many have unusual activity, and the split between buying surges vs. selling surges.

![Dashboard header with key statistics](docs/screenshots/header-stats.png)

If you provide your holdings, a portfolio summary shows how your stocks are positioned — how many are in accumulation, distribution, etc.

### Your Portfolio at a Glance

![Portfolio section with holdings table](docs/screenshots/portfolio-section.png)

Each of your holdings is tagged with a **quadrant** — think of it as a quick health check:

| Quadrant | What It Means | Good or Bad? |
|----------|--------------|--------------|
| **Accumulation** | Money is flowing in and accelerating | Bullish signal |
| **Selling Dries Up** | Selling pressure is fading | Potentially turning around |
| **Distribution** | Money is flowing out and accelerating | Bearish signal |
| **Profit-Taking** | Buying is slowing down | Momentum fading |

### The Scatter Chart — Every Stock at Once

This is the big picture. Every dot is a stock. The position tells you two things:
- **Left-right**: Is money flowing in (right) or out (left)?
- **Up-down**: Is the flow accelerating (up) or decelerating (down)?

Your portfolio holdings appear as star markers so you can spot them instantly.

![Fund Flow Anomaly Scatter chart](docs/screenshots/scatter-chart.png)

### Sector Flow Over Time

How has money been moving through each sector over the past weeks? Green bars = net buying days, red bars = net selling days.

![Sector flow bar charts](docs/screenshots/sector-flow.png)

### AI-Identified Themes + Top Movers

This is the novel part. The AI looks at all the flagged stocks and identifies what story connects them — not vague labels like "Technology," but specific catalysts like "Defensive Rotation into Utilities & Power Grid" or "AI Megacap Profit-Taking."

The sunburst chart (left) shows how stocks cluster into themes. The Top Movers panel (right) lists the strongest movers in each quadrant.

![LLM theme map and top movers panel](docs/screenshots/themes-movers.png)

### Flagged Anomalies — The Full List

Every stock with statistically unusual fund flow, sorted by a composite score. Includes AI-generated keyword descriptions so you can quickly scan what each company does.

![Flagged anomalies table with descriptions](docs/screenshots/anomaly-table.png)

### Theme Deep Dives

Each theme gets a card with the AI's one-sentence hypothesis about what's driving the flow, plus the list of stocks involved.

![Theme detail cards](docs/screenshots/theme-cards.png)

> Download [`example_report.html`](example_report.html) and open it in your browser to explore the full interactive report.

---

## Quick Start

### Install

```bash
pip install pandas numpy openbb yfinance anthropic
```

### Run

```bash
# Scan top 2000 US stocks (default)
python main.py

# Faster: top 500 only
python main.py --top 500

# Highlight your portfolio
python main.py --holdings "AAPL,GOOG,NVDA,TSLA,MSFT"

# Holdings from a CSV file (needs a 'symbol' column)
python main.py --holdings-file my_portfolio.csv

# Skip AI clustering (runs without any API key)
python main.py --no-llm

# Full example
python main.py --top 1000 --lookback 80 --holdings "GOOG,NVDA,AMZN,MSFT,TSLA"
```

The report is saved as `fund_flow_report.html` — just open it in your browser.

### AI Clustering

The theme clustering uses Claude (Anthropic's AI). You have two options:
- **Claude CLI** (default): If you have the `claude` CLI installed, it just works — no API key needed.
- **Anthropic API**: Set `ANTHROPIC_API_KEY` environment variable for faster, more reliable clustering.
- **Skip it**: Use `--no-llm` to generate the report without AI themes.

---

## How It Works (The Technical Bits)

<details>
<summary>Click to expand the methodology</summary>

### Money Flow Calculation

For each stock, we compute a **Typical Price** (average of high, low, close). If TP rises from the previous bar, that bar's volume is classified as "inflow" (buying). If TP falls, it's "outflow" (selling).

The **Net Flow Ratio** = inflow / (inflow + outflow), bounded between 0 and 1:
- **0.5** = perfectly balanced (equal buying and selling)
- **> 0.5** = net buying pressure
- **< 0.5** = net selling pressure

### Anomaly Detection via Z-Scores

A Z-score measures how unusual today's flow ratio is compared to the stock's own recent history:

```
Z = (today's flow ratio - average of last 14 days) / standard deviation
```

A Z-score of +2.5 means today's buying pressure is 2.5 standard deviations above this stock's normal level — that's statistically unusual. We flag anything above |2.0| as an anomaly.

### Composite Score

To rank anomalies by significance, we multiply flow ratio by Z-score. This surfaces stocks that have both strong directional flow AND unusual acceleration — the most actionable signals.

### LLM Theme Clustering

Flagged stocks are sent to Claude with their company descriptions, sectors, and flow data. The model is prompted to identify specific market catalysts (not generic sector labels) and runs at temperature=0 for stable, reproducible results.

### Four-Quadrant Classification

| Quadrant | Flow Ratio | Z-Score | Interpretation |
|----------|-----------|---------|----------------|
| Accumulation | > 50% (buying) | Positive (accelerating) | Strong institutional buying |
| Selling Dries Up | < 50% (selling) | Negative (decelerating) | Selling pressure fading |
| Distribution | < 50% (selling) | Positive (accelerating) | Active institutional selling |
| Profit-Taking | > 50% (buying) | Negative (decelerating) | Buying momentum fading |

</details>

---

## CLI Reference

<details>
<summary>All command-line options</summary>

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

</details>

---

## Project Structure

```
quant-net-flow/
├── main.py                 # CLI entry point & pipeline orchestration
├── fund_flow/
│   ├── config.py           # Configuration & default stock universe
│   ├── universe.py         # Dynamic universe building via screener
│   ├── data.py             # Market data fetching & company profiles
│   ├── flow.py             # Money flow calculation
│   ├── anomaly.py          # Z-score anomaly detection
│   ├── cluster.py          # AI theme clustering (API + CLI modes)
│   └── report.py           # Interactive HTML report generation
├── example_report.html     # Sample output report
└── README.md
```

---

## Roadmap

Quant Net Flow is the first tool in a planned **Investment Insights Toolkit** — a suite of analysis tools that work independently or together:

| Tool | Status | What It Does |
|------|--------|-------------|
| **Quant Net Flow** | v0.1.0 | Detect unusual money flow patterns and cluster them into themes |
| Earnings Signal | Planned | Scan for post-earnings price drift and analyst revision momentum |
| Options Flow | Planned | Detect unusual options activity (large bets, skew shifts) |
| Macro Regime | Planned | Classify the macro environment and suggest sector rotations |
| Portfolio Lens | Planned | Unified dashboard combining signals from all tools |

The long-term vision: each tool produces structured output that feeds into a unified dashboard — systematic investment research from multiple angles, all in one place.

---

## License

MIT
