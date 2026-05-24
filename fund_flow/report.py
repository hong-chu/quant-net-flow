"""HTML report generator — interactive tables and charts via Plotly."""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np


def _batch_short_descs(symbols: list[str], descriptions: list[str]) -> dict[str, str]:
    """Use Claude CLI to extract 2-4 keyword descriptions for each company."""
    import subprocess
    import logging

    logger = logging.getLogger(__name__)

    # Build the prompt with all descriptions
    lines = []
    for sym, desc in zip(symbols, descriptions):
        if desc and str(desc) != "nan" and len(str(desc)) > 10:
            lines.append(f"{sym}: {str(desc)[:200]}")

    if not lines:
        return {}

    prompt = (
        "For each company below, output ONLY the ticker followed by a colon and 2-4 keyword "
        "description of what they do. No sentences, just key product/business words. "
        "Example format:\nAAPL: Consumer electronics, iPhone, Mac\nNVDA: AI chips, GPUs, data centers\n\n"
        + "\n".join(lines)
    )

    try:
        result = subprocess.run(
            ["claude", "-p", prompt, "--model", "claude-haiku-4-5-20251001"],
            capture_output=True, text=True, timeout=60,
        )
        output = result.stdout.strip()

        desc_map = {}
        for line in output.split("\n"):
            line = line.strip()
            if ":" in line:
                sym, _, kw = line.partition(":")
                sym = sym.strip().upper()
                kw = kw.strip()
                if sym and kw and len(kw) < 80:
                    desc_map[sym] = kw
        return desc_map
    except Exception as e:
        logger.warning(f"Failed to generate short descriptions: {e}")
        return {}


def _classify_quadrant(flow_ratio: float, zscore: float) -> str:
    """Classify a stock into one of four quadrants."""
    if flow_ratio > 0.5 and zscore > 0:
        return "Accumulation"
    elif flow_ratio <= 0.5 and zscore > 0:
        return "Selling Dries Up"
    elif flow_ratio <= 0.5 and zscore <= 0:
        return "Distribution"
    else:
        return "Profit-Taking"


_QUADRANT_COLORS = {
    "Accumulation": "#34d399",
    "Selling Dries Up": "#a78bfa",
    "Distribution": "#f87171",
    "Profit-Taking": "#fbbf24",
}


def _portfolio_section_html(
    zscore_df: pd.DataFrame,
    anomaly_df: pd.DataFrame,
    profiles: pd.DataFrame,
    holdings: set[str],
) -> str:
    """Generate the My Portfolio summary section."""
    if not holdings:
        return ""

    # Get all holdings data from zscore_df
    h_df = zscore_df[zscore_df["symbol"].isin(holdings)].copy()
    h_df = h_df.merge(
        profiles[["symbol", "name", "sector"]],
        on="symbol",
        how="left",
    )
    h_df["name"] = h_df["name"].fillna(h_df["symbol"])
    h_df["sector"] = h_df["sector"].fillna("Unknown")
    h_df["quadrant"] = h_df.apply(
        lambda r: _classify_quadrant(r["net_flow_pct"], r["zscore"]), axis=1
    )

    # Holdings not found in data
    found = set(h_df["symbol"].tolist())
    missing = holdings - found

    # Anomaly set
    anomaly_syms = set(anomaly_df["symbol"].tolist()) if not anomaly_df.empty else set()
    h_anomalies = found & anomaly_syms

    # Quadrant counts
    q_counts = h_df["quadrant"].value_counts().to_dict()
    n_accum = q_counts.get("Accumulation", 0)
    n_sell_dry = q_counts.get("Selling Dries Up", 0)
    n_distrib = q_counts.get("Distribution", 0)
    n_profit = q_counts.get("Profit-Taking", 0)

    # Build summary cards
    cards_html = f"""
    <div class="stats portfolio-stats">
        <div class="stat-card">
            <div class="value">{len(holdings)}</div>
            <div class="label">Holdings</div>
        </div>
        <div class="stat-card accent">
            <div class="value">{len(h_anomalies)}</div>
            <div class="label">With Anomalies</div>
        </div>
        <div class="stat-card green">
            <div class="value">{n_accum}</div>
            <div class="label">Accumulation</div>
        </div>
        <div class="stat-card" style="--card-accent: #a78bfa;">
            <div class="value" style="color:#a78bfa">{n_sell_dry}</div>
            <div class="label">Selling Dries Up</div>
        </div>
        <div class="stat-card red">
            <div class="value">{n_distrib}</div>
            <div class="label">Distribution</div>
        </div>
    </div>"""

    # Build holdings table — sorted: anomalies first, then by |Z|
    h_df["is_anomaly"] = h_df["symbol"].isin(anomaly_syms)
    h_df = h_df.sort_values(
        ["is_anomaly", "zscore"],
        key=lambda x: x.abs() if x.name == "zscore" else x,
        ascending=[False, False],
    )

    rows_html = ""
    for _, row in h_df.iterrows():
        q = row["quadrant"]
        q_color = _QUADRANT_COLORS.get(q, "#64748b")
        is_anom = row["is_anomaly"]
        anom_badge = '<span class="portfolio-anomaly-badge">ANOMALY</span>' if is_anom else ""
        z_color = "var(--green)" if row["zscore"] > 0 else "var(--red)"
        arrow = "&#x25B2;" if row["zscore"] > 0 else "&#x25BC;"

        rows_html += f"""<tr>
            <td style="font-weight:600;color:var(--text-primary)">{row['symbol']} {anom_badge}</td>
            <td>{row['name']}</td>
            <td>{row['sector']}</td>
            <td class="num" style="color:{z_color}">{arrow} {row['zscore']:.2f}</td>
            <td class="num">{row['net_flow_pct']:.0%}</td>
            <td><span class="quadrant-pill" style="color:{q_color};border-color:{q_color}">{q}</span></td>
        </tr>"""

    # Add missing holdings
    for sym in sorted(missing):
        rows_html += f"""<tr style="opacity:0.5">
            <td style="font-weight:600;color:var(--text-primary)">{sym}</td>
            <td colspan="5" style="color:var(--text-muted)">No data available</td>
        </tr>"""

    table_html = f"""
    <div class="table-wrapper">
        <table class="data-table" id="portfolio-table">
            <thead><tr>
                <th data-col="0">Symbol</th>
                <th data-col="1">Name</th>
                <th data-col="2">Sector</th>
                <th class="num" data-col="3">Z-Score</th>
                <th class="num" data-col="4">Flow Ratio</th>
                <th data-col="5">Quadrant</th>
            </tr></thead>
            <tbody>{rows_html}</tbody>
        </table>
    </div>"""

    return f"""
    <div class="section-title animate-in delay-2">&#x1F4BC; My Portfolio</div>
    {cards_html}
    {table_html}"""


def _plotly_cdn() -> str:
    return '<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>'


def _generate_anomaly_scatter(zscore_df: pd.DataFrame, profiles: pd.DataFrame, holdings: set[str] | None = None) -> str:
    """Z-score scatter plot with 4 quadrants based on flow direction and Z-score."""
    merged = zscore_df.merge(
        profiles[["symbol", "name", "sector"]],
        on="symbol",
        how="left",
    )
    merged["name"] = merged["name"].fillna(merged["symbol"])
    merged["sector"] = merged["sector"].fillna("Unknown")

    quadrants = {
        "Accumulation": {
            "filter": (merged["net_flow_pct"] > 0.5) & (merged["zscore"] > 0),
            "color": "#34d399",
            "desc": "Net buying + rising momentum",
        },
        "Selling Dries Up": {
            "filter": (merged["net_flow_pct"] <= 0.5) & (merged["zscore"] > 0),
            "color": "#a78bfa",
            "desc": "Net selling but pressure easing",
        },
        "Distribution": {
            "filter": (merged["net_flow_pct"] <= 0.5) & (merged["zscore"] <= 0),
            "color": "#f87171",
            "desc": "Net selling + worsening momentum",
        },
        "Profit-Taking": {
            "filter": (merged["net_flow_pct"] > 0.5) & (merged["zscore"] <= 0),
            "color": "#fbbf24",
            "desc": "Net buying but momentum fading",
        },
    }

    traces = []
    for qname, qdef in quadrants.items():
        subset = merged[qdef["filter"]]
        if subset.empty:
            continue
        traces.append({
            "x": subset["net_flow_pct"].round(4).tolist(),
            "y": subset["zscore"].round(2).tolist(),
            "text": [""] * len(subset),
            "customdata": [
                f"{r['symbol']} ({r['name']})<br>Sector: {r['sector']}<br>Flow Ratio: {r['net_flow_pct']:.1%}<br>Z: {r['zscore']:.2f}<br>Quadrant: {qname}"
                for _, r in subset.iterrows()
            ],
            "mode": "markers",
            "marker": {
                "color": qdef["color"],
                "size": 7,
                "opacity": 0.8,
                "line": {"width": 1, "color": "rgba(255,255,255,0.12)"},
            },
            "name": qname,
            "hovertemplate": "%{customdata}<extra></extra>",
        })

    # Portfolio overlay: star markers, always labeled
    if holdings:
        port = merged[merged["symbol"].isin(holdings)]
        if not port.empty:
            port_colors = [
                _QUADRANT_COLORS[_classify_quadrant(r["net_flow_pct"], r["zscore"])]
                for _, r in port.iterrows()
            ]
            traces.append({
                "x": port["net_flow_pct"].round(4).tolist(),
                "y": port["zscore"].round(2).tolist(),
                "text": port["symbol"].tolist(),
                "customdata": [
                    f"★ {r['symbol']} ({r['name']})<br>Sector: {r['sector']}<br>Flow Ratio: {r['net_flow_pct']:.1%}<br>Z: {r['zscore']:.2f}<br>Quadrant: {_classify_quadrant(r['net_flow_pct'], r['zscore'])}"
                    for _, r in port.iterrows()
                ],
                "mode": "markers+text",
                "textposition": "top center",
                "textfont": {"size": 11, "family": "Inter, sans-serif", "color": "#f1f5f9", "weight": 700},
                "marker": {
                    "symbol": "star",
                    "color": port_colors,
                    "size": 14,
                    "opacity": 1.0,
                    "line": {"width": 2, "color": "#818cf8"},
                },
                "name": "My Portfolio",
                "hovertemplate": "%{customdata}<extra></extra>",
            })

    layout = {
        "title": None,
        "xaxis": {
            "title": {"text": "Net Flow Ratio  ← Selling | Buying →", "font": {"size": 12, "family": "Inter, sans-serif", "color": "#94a3b8"}},
            "gridcolor": "rgba(148,163,184,0.06)",
            "tickfont": {"family": "JetBrains Mono, SF Mono, monospace", "size": 10, "color": "#64748b"},
            "tickvals": [0, 0.2, 0.4, 0.6, 0.8, 1.0],
            "ticktext": ["0%", "20%", "40%", "60%", "80%", "100%"],
            "range": [0, 1.06],
        },
        "yaxis": {
            "title": {"text": "Z-Score  ← Decelerating | Accelerating →", "font": {"size": 12, "family": "Inter, sans-serif", "color": "#94a3b8"}},
            "zeroline": True,
            "zerolinecolor": "rgba(148,163,184,0.35)",
            "zerolinewidth": 1.5,
            "gridcolor": "rgba(148,163,184,0.06)",
            "tickfont": {"family": "JetBrains Mono, SF Mono, monospace", "size": 10, "color": "#64748b"},
        },
        "shapes": [
            {"type": "line", "y0": 2, "y1": 2, "x0": 0, "x1": 1,
             "xref": "paper", "line": {"dash": "dash", "color": "rgba(148,163,184,0.25)", "width": 1}},
            {"type": "line", "y0": -2, "y1": -2, "x0": 0, "x1": 1,
             "xref": "paper", "line": {"dash": "dash", "color": "rgba(148,163,184,0.25)", "width": 1}},
            {"type": "line", "x0": 0.5, "x1": 0.5, "y0": 0, "y1": 1,
             "yref": "paper", "line": {"color": "rgba(148,163,184,0.35)", "width": 1.5}},
        ],
        "annotations": [
            {"x": 0.98, "y": 0.98, "xref": "paper", "yref": "paper", "xanchor": "right", "yanchor": "top",
             "text": "ACCUMULATION", "showarrow": False,
             "font": {"size": 13, "family": "Inter, sans-serif", "color": "rgba(52,211,153,0.4)", "weight": 700}},
            {"x": 0.02, "y": 0.98, "xref": "paper", "yref": "paper", "xanchor": "left", "yanchor": "top",
             "text": "SELLING DRIES UP", "showarrow": False,
             "font": {"size": 13, "family": "Inter, sans-serif", "color": "rgba(167,139,250,0.4)", "weight": 700}},
            {"x": 0.02, "y": 0.02, "xref": "paper", "yref": "paper", "xanchor": "left", "yanchor": "bottom",
             "text": "DISTRIBUTION", "showarrow": False,
             "font": {"size": 13, "family": "Inter, sans-serif", "color": "rgba(248,113,113,0.4)", "weight": 700}},
            {"x": 0.98, "y": 0.02, "xref": "paper", "yref": "paper", "xanchor": "right", "yanchor": "bottom",
             "text": "PROFIT-TAKING", "showarrow": False,
             "font": {"size": 13, "family": "Inter, sans-serif", "color": "rgba(251,191,36,0.4)", "weight": 700}},
        ],
        "template": "plotly_dark",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "height": 600,
        "margin": {"t": 48, "b": 56, "l": 64, "r": 24},
        "legend": {
            "font": {"family": "Inter, sans-serif", "size": 12, "color": "#cbd5e1"},
            "bgcolor": "rgba(0,0,0,0)",
            "orientation": "h",
            "x": 0.5, "xanchor": "center", "y": 1.06, "yanchor": "bottom",
        },
        "hoverlabel": {
            "bgcolor": "#1e293b",
            "bordercolor": "#334155",
            "font": {"family": "Inter, sans-serif", "size": 12, "color": "#e2e8f0"},
        },
    }

    return json.dumps({"data": traces, "layout": layout})


def _build_sector_panel(
    sectors: list[str],
    sector_daily: pd.DataFrame,
    palette: list[str],
    palette_offset: int = 0,
    sector_stocks: dict[str, list[str]] | None = None,
) -> str:
    """Build a single stacked-panel Plotly spec for a list of sectors/themes."""
    n = len(sectors)
    if n == 0:
        return "null"

    has_stocks = sector_stocks is not None
    gap = 0.03
    traces = []

    for i, sector in enumerate(sectors):
        sdf = sector_daily[sector_daily["sector"] == sector].copy()
        color = palette[(i + palette_offset) % len(palette)]
        bar_colors = ["#34d399" if v >= 0 else "#f87171" for v in sdf["net_flow"]]

        yaxis = f"y{i + 1}" if i > 0 else "y"
        xaxis = f"x{i + 1}" if i > 0 else "x"

        traces.append({
            "x": sdf["date"].tolist(),
            "y": [round(v, 0) for v in sdf["net_flow"].tolist()],
            "type": "bar",
            "marker": {"color": bar_colors, "line": {"width": 0}},
            "name": sector,
            "xaxis": xaxis,
            "yaxis": yaxis,
            "hovertemplate": f"{sector}<br>%{{x}}: $%{{y:,.0f}}<extra></extra>",
            "showlegend": False,
        })

    row_height = 140 if has_stocks else 90
    total_height = n * row_height + 50
    left_margin = 56 if has_stocks else 180
    label_frac = 0.22 if has_stocks else 0.0

    layout = {
        "title": None,
        "template": "plotly_dark",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "height": total_height,
        "margin": {"t": 8, "b": 36, "l": left_margin, "r": 16},
        "hoverlabel": {
            "bgcolor": "#1e293b",
            "bordercolor": "#334155",
            "font": {"family": "Inter, sans-serif", "size": 12, "color": "#e2e8f0"},
        },
        "bargap": 0.15,
    }

    for i, sector in enumerate(sectors):
        full_bottom = 1.0 - (i + 1) / n + gap / 2
        full_top = 1.0 - i / n - gap / 2
        chart_top = full_top - (full_top - full_bottom) * label_frac
        chart_bottom = full_bottom

        y_key = f"yaxis{i + 1}" if i > 0 else "yaxis"
        x_key = f"xaxis{i + 1}" if i > 0 else "xaxis"
        layout[y_key] = {
            "domain": [max(0, chart_bottom), min(1, chart_top)],
            "showgrid": True,
            "gridcolor": "rgba(148,163,184,0.06)",
            "zeroline": True,
            "zerolinecolor": "rgba(148,163,184,0.15)",
            "zerolinewidth": 1,
            "tickfont": {"family": "JetBrains Mono, SF Mono, monospace", "size": 9, "color": "#475569"},
            "nticks": 3,
            "title": None,
        }

        layout[x_key] = {
            "anchor": y_key.replace("axis", ""),
            "showticklabels": i == n - 1,
            "tickfont": {"family": "JetBrains Mono, SF Mono, monospace", "size": 10, "color": "#64748b"},
            "gridcolor": "rgba(148,163,184,0.04)",
            "matches": "x" if i > 0 else None,
        }

        if has_stocks:
            stocks = sector_stocks.get(sector, [])
            tickers_str = ", ".join(stocks[:8])
            if len(stocks) > 8:
                tickers_str += f" +{len(stocks) - 8}"
            label_y = (full_top + chart_top) / 2
            layout.setdefault("annotations", []).append({
                "x": 0.005,
                "y": label_y,
                "xref": "paper",
                "yref": "paper",
                "xanchor": "left",
                "yanchor": "middle",
                "text": f"<b>{sector}</b>  <span style='color:#64748b;font-size:9px'>{tickers_str}</span>",
                "showarrow": False,
                "font": {"family": "Inter, sans-serif", "size": 11, "color": "#94a3b8"},
            })
        else:
            mid_y = (chart_bottom + chart_top) / 2
            layout.setdefault("annotations", []).append({
                "x": -0.04,
                "y": mid_y,
                "xref": "paper",
                "yref": "paper",
                "xanchor": "right",
                "yanchor": "middle",
                "text": f"<b>{sector}</b>",
                "showarrow": False,
                "font": {"family": "Inter, sans-serif", "size": 11, "color": "#94a3b8"},
            })

    return json.dumps({"data": traces, "layout": layout})


def _generate_sector_timeseries(
    flow_data: dict[str, pd.DataFrame],
    sector_map: dict[str, str],
    tail_days: int = 60,
) -> tuple[str, str]:
    """Two-column stacked panel bar charts, split across left and right."""
    rows = []
    for symbol, df in flow_data.items():
        sector = sector_map.get(symbol, "Other")
        subset = df[["date", "net_flow"]].dropna().tail(tail_days)
        for _, r in subset.iterrows():
            rows.append({"date": str(r["date"])[:10], "sector": sector, "net_flow": r["net_flow"]})

    if not rows:
        return "null", "null"

    all_df = pd.DataFrame(rows)
    sector_daily = all_df.groupby(["date", "sector"])["net_flow"].sum().reset_index()
    sector_daily = sector_daily.sort_values("date")

    sectors_sorted = (
        sector_daily.groupby("sector")["net_flow"]
        .sum()
        .abs()
        .sort_values(ascending=False)
        .index.tolist()
    )

    palette = [
        "#38bdf8", "#34d399", "#a78bfa", "#fbbf24", "#f87171",
        "#fb923c", "#f472b6", "#22d3ee", "#a3e635", "#e879f9",
        "#6ee7b7",
    ]

    mid = (len(sectors_sorted) + 1) // 2
    left_sectors = sectors_sorted[:mid]
    right_sectors = sectors_sorted[mid:]

    sector_stocks = {s: [] for s in sectors_sorted}
    left_spec = _build_sector_panel(left_sectors, sector_daily, palette, palette_offset=0, sector_stocks=sector_stocks)
    right_spec = _build_sector_panel(right_sectors, sector_daily, palette, palette_offset=mid, sector_stocks=sector_stocks)

    return left_spec, right_spec


def _generate_theme_timeseries(
    cluster_result: dict,
    flow_data: dict[str, pd.DataFrame],
    anomaly_df: pd.DataFrame,
    tail_days: int = 60,
) -> tuple[str, str, str]:
    """
    Two-column stacked panel bar charts for each LLM theme, plus an HTML block
    listing key stocks per theme with their z-scores.

    Returns (left_spec_json, right_spec_json, stocks_html).
    """
    themes = cluster_result.get("themes", [])
    if not themes:
        return "null", "null", ""

    # Build daily flow per theme
    rows = []
    for theme in themes:
        theme_name = theme["name"]
        for sym in theme.get("stocks", []):
            if sym not in flow_data:
                continue
            df = flow_data[sym]
            subset = df[["date", "net_flow"]].dropna().tail(tail_days)
            for _, r in subset.iterrows():
                rows.append({"date": str(r["date"])[:10], "theme": theme_name, "net_flow": r["net_flow"]})

    if not rows:
        return "null", "null", ""

    all_df = pd.DataFrame(rows)
    theme_daily = all_df.groupby(["date", "theme"])["net_flow"].sum().reset_index()
    theme_daily = theme_daily.sort_values("date")

    # Sort themes by absolute flow magnitude
    theme_names = (
        theme_daily.groupby("theme")["net_flow"]
        .sum()
        .abs()
        .sort_values(ascending=False)
        .index.tolist()
    )

    # Build anomaly lookup for stock listing
    anomaly_lookup = {}
    if not anomaly_df.empty:
        for _, row in anomaly_df.iterrows():
            anomaly_lookup[row["symbol"]] = row

    # Reuse the same panel builder but with theme names as "sectors"
    theme_daily_renamed = theme_daily.rename(columns={"theme": "sector"})

    palette = [
        "#38bdf8", "#34d399", "#a78bfa", "#fbbf24", "#f87171",
        "#fb923c", "#f472b6", "#22d3ee", "#a3e635", "#e879f9",
        "#6ee7b7",
    ]

    theme_stock_map = {t["name"]: t.get("stocks", []) for t in themes}

    mid = (len(theme_names) + 1) // 2
    left_themes = theme_names[:mid]
    right_themes = theme_names[mid:]

    left_spec = _build_sector_panel(left_themes, theme_daily_renamed, palette, palette_offset=0, sector_stocks=theme_stock_map)
    right_spec = _build_sector_panel(right_themes, theme_daily_renamed, palette, palette_offset=mid, sector_stocks=theme_stock_map)

    # Build stock listing HTML per theme
    stocks_html = ""
    for theme in themes:
        theme_name = theme["name"]
        direction = theme.get("direction", "unknown")
        dir_class = "inflow" if direction == "inflow" else "outflow" if direction == "outflow" else ""
        dir_label = "INFLOW" if direction == "inflow" else "OUTFLOW" if direction == "outflow" else "MIXED"
        dir_color = "var(--green)" if direction == "inflow" else "var(--red)" if direction == "outflow" else "var(--text-muted)"

        stock_rows = ""
        for sym in theme.get("stocks", []):
            anom = anomaly_lookup.get(sym)
            if anom is not None:
                name = anom.get("name", sym)
                sector = anom.get("sector", "")
                z = f"{anom['zscore']:.2f}"
                flow_pct = f"{anom['net_flow_pct']:.4f}"
            else:
                name = sym
                sector = ""
                z = "—"
                flow_pct = "—"

            stock_rows += f"""<tr>
                <td style="font-weight:600;color:var(--text-primary)">{sym}</td>
                <td>{name}</td>
                <td>{sector}</td>
                <td class="num">{z}</td>
                <td class="num">{flow_pct}</td>
            </tr>"""

        stocks_html += f"""
        <div class="theme-stock-block">
            <div class="theme-stock-header">
                <span class="dir-badge {dir_class}">{dir_label}</span>
                <span class="theme-stock-name">{theme_name}</span>
            </div>
            <p class="theme-stock-catalyst">{theme.get('catalyst', '')}</p>
            <table class="data-table mini-table">
                <thead><tr>
                    <th>Symbol</th><th>Name</th><th>Sector</th>
                    <th class="num">Z-Score</th><th class="num">Flow %</th>
                </tr></thead>
                <tbody>{stock_rows}</tbody>
            </table>
        </div>"""

    return left_spec, right_spec, stocks_html


def _generate_theme_sunburst(themes_df: pd.DataFrame, holdings: set[str] | None = None) -> str:
    """Sunburst chart: theme -> stocks (excluding Uncategorized)."""
    if themes_df.empty:
        return "null"

    themes_df = themes_df[themes_df["theme"] != "Uncategorized"]
    if themes_df.empty:
        return "null"

    ids = []
    labels = []
    parents = []
    values = []
    colors = []

    themes = themes_df.groupby("theme")
    for theme_name, group in themes:
        direction = group["direction"].iloc[0]
        color = "#34d399" if direction == "inflow" else "#f87171" if direction == "outflow" else "#475569"
        n_stocks = len(group)

        ids.append(theme_name)
        labels.append(theme_name)
        parents.append("")
        values.append(n_stocks)
        colors.append(color)

        for _, row in group.iterrows():
            sym = row["symbol"]
            is_held = holdings and sym in holdings
            stock_id = f"{theme_name}|{sym}"
            ids.append(stock_id)
            labels.append(f"★ {sym}" if is_held else sym)
            parents.append(theme_name)
            values.append(1)
            colors.append(color)

    traces = [{
        "type": "sunburst",
        "ids": ids,
        "labels": labels,
        "parents": parents,
        "values": values,
        "branchvalues": "total",
        "marker": {"colors": colors},
        "textfont": {"family": "Inter, sans-serif", "size": 12},
        "insidetextorientation": "radial",
    }]

    layout = {
        "title": None,
        "template": "plotly_dark",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "height": 520,
        "margin": {"t": 16, "b": 16, "l": 16, "r": 16},
        "hoverlabel": {
            "bgcolor": "#1e293b",
            "bordercolor": "#334155",
            "font": {"family": "Inter, sans-serif", "size": 12, "color": "#e2e8f0"},
        },
    }

    return json.dumps({"data": traces, "layout": layout})


def _anomaly_table_html(anomaly_df: pd.DataFrame, holdings: set[str] | None = None) -> str:
    """Generate an HTML table for flagged anomalies."""
    if anomaly_df.empty:
        return "<p>No anomalies detected at current threshold.</p>"

    cols = ["symbol", "name", "sector", "industry", "description", "score", "zscore", "direction", "net_flow_pct"]
    display_cols = [c for c in cols if c in anomaly_df.columns]
    df = anomaly_df[display_cols].copy()

    if "description" in df.columns:
        desc_map = _batch_short_descs(
            df["symbol"].tolist(),
            df["description"].tolist(),
        )
        df["description"] = df["symbol"].map(desc_map).fillna("")

    if "zscore" in df.columns:
        df["zscore"] = df["zscore"].round(2)
    if "net_flow_pct" in df.columns:
        df["net_flow_pct"] = df["net_flow_pct"].round(4)

    if "score" in df.columns:
        df["score"] = df["score"].round(2)

    # Determine numeric columns for right-alignment
    numeric_cols = {"score", "zscore", "net_flow_pct"}

    rows_html = ""
    for _, row in df.iterrows():
        direction = row.get("direction", "")
        row_class = "inflow" if "inflow" in str(direction) else "outflow" if "outflow" in str(direction) else ""
        if holdings and row.get("symbol") in holdings:
            row_class += " portfolio-highlight"
        cells = ""
        for c in display_cols:
            val = row.get(c, "")
            if c in numeric_cols:
                cells += f'<td class="num">{val}</td>'
            else:
                cells += f"<td>{val}</td>"
        rows_html += f'<tr class="{row_class}">{cells}</tr>\n'

    header = ""
    for i, c in enumerate(display_cols):
        align_class = ' class="num"' if c in numeric_cols else ""
        header += f"<th{align_class} data-col=\"{i}\">{c}</th>"

    return f"""
    <table class="data-table" id="anomaly-table">
        <thead><tr>{header}</tr></thead>
        <tbody>{rows_html}</tbody>
    </table>"""


def _top_movers_html(
    zscore_df: pd.DataFrame,
    profiles: pd.DataFrame,
    cluster_result: Optional[dict],
    per_quadrant: int = 5,
    holdings: set[str] | None = None,
) -> str:
    """Top stocks per quadrant by absolute Z-score, with theme color dots."""
    if zscore_df.empty:
        return "<p style='color:var(--text-muted);padding:1rem;'>No data.</p>"

    merged = zscore_df.merge(
        profiles[["symbol", "name", "sector"]],
        on="symbol",
        how="left",
    )
    merged["name"] = merged["name"].fillna(merged["symbol"])
    merged["sector"] = merged["sector"].fillna("Unknown")

    theme_map = {}
    theme_colors = {}
    if cluster_result:
        color_cycle = [
            "#38bdf8", "#34d399", "#a78bfa", "#fbbf24", "#f87171",
            "#fb923c", "#f472b6", "#22d3ee", "#a3e635", "#e879f9",
        ]
        for i, theme in enumerate(cluster_result.get("themes", [])):
            c = color_cycle[i % len(color_cycle)]
            theme_colors[theme["name"]] = c
            for sym in theme.get("stocks", []):
                theme_map[sym] = theme["name"]

    quadrants = [
        ("Accumulation", "Buying + accelerating", "#34d399", "bullish",
         (merged["net_flow_pct"] > 0.5) & (merged["zscore"] > 0)),
        ("Selling Dries Up", "Selling + decelerating", "#a78bfa", "bullish",
         (merged["net_flow_pct"] <= 0.5) & (merged["zscore"] > 0)),
        ("Distribution", "Selling + accelerating", "#f87171", "bearish",
         (merged["net_flow_pct"] <= 0.5) & (merged["zscore"] <= 0)),
        ("Profit-Taking", "Buying + decelerating", "#fbbf24", "bearish",
         (merged["net_flow_pct"] > 0.5) & (merged["zscore"] <= 0)),
    ]

    html = ""
    for q_name, q_desc, q_color, q_sentiment, q_filter in quadrants:
        subset = merged[q_filter].copy()
        subset = subset.assign(_abs_z=subset["zscore"].abs()).nlargest(per_quadrant, "_abs_z")

        rows_html = ""
        for _, row in subset.iterrows():
            sym = row["symbol"]
            z = row["zscore"]
            flow = row["net_flow_pct"]
            theme_name = theme_map.get(sym, "")
            dot_color = theme_colors.get(theme_name, "#475569")
            z_color = "var(--green)" if z > 0 else "var(--red)"
            arrow = "&#x25B2;" if z > 0 else "&#x25BC;"

            is_held = holdings and sym in holdings
            sym_style = ""
            if is_held:
                h_color = "var(--green)" if q_sentiment == "bullish" else "var(--red)"
                sym_style = f"color:{h_color}"

            rows_html += f"""
            <div class="mover-row">
                <span class="mover-dot" style="background:{dot_color}"></span>
                <div class="mover-info">
                    <span class="mover-symbol" style="{sym_style}">{sym}</span>
                    <span class="mover-name">{row['name']}</span>
                </div>
                <div class="mover-stats">
                    <span class="mover-z" style="color:{z_color}">{arrow} {z:+.2f}</span>
                    <span class="mover-flow">{flow:.0%}</span>
                </div>
            </div>"""

        html += f"""
        <div class="quadrant-section">
            <div class="quadrant-header">
                <span class="quadrant-dot" style="background:{q_color}"></span>
                <span class="quadrant-name">{q_name}</span>
                <span class="quadrant-desc">{q_desc}</span>
            </div>
            <div class="quadrant-rows">{rows_html}</div>
        </div>"""

    return f"""
    <div class="top-movers-wrap">
        <div class="top-movers-title">Top Movers by Quadrant</div>
        <div class="top-movers-list">{html}</div>
    </div>"""


def _theme_cards_html(cluster_result: dict) -> str:
    """Generate theme cards from LLM clustering output."""
    themes = cluster_result.get("themes", [])
    if not themes:
        return "<p>No themes identified (LLM clustering did not run or returned empty).</p>"

    cards = ""
    for theme in themes:
        direction = theme.get("direction", "unknown")
        dir_class = "inflow" if direction == "inflow" else "outflow" if direction == "outflow" else ""
        dir_icon = "&#x2B06;" if direction == "inflow" else "&#x2B07;" if direction == "outflow" else "&#x2194;"

        stocks = ", ".join(theme.get("stocks", []))
        cards += f"""
        <div class="theme-card {dir_class}">
            <div class="theme-card-header">
                <span class="dir-badge {dir_class}">{dir_icon} {direction.upper() if direction else 'MIXED'}</span>
            </div>
            <h3>{theme['name']}</h3>
            <p class="catalyst">{theme.get('catalyst', '')}</p>
            <div class="stocks-list">{stocks}</div>
        </div>"""

    return cards


def generate_report(
    flow_summary: pd.DataFrame,
    zscore_df: pd.DataFrame,
    anomaly_df: pd.DataFrame,
    profiles: pd.DataFrame,
    cluster_result: Optional[dict],
    themes_df: Optional[pd.DataFrame],
    config_summary: dict,
    output_path: str,
    flow_data: Optional[dict[str, pd.DataFrame]] = None,
    sector_map: Optional[dict[str, str]] = None,
    holdings: set[str] | None = None,
) -> str:
    """
    Generate the full interactive HTML report.

    Returns the output file path.
    """
    # Enrich profiles with sector_map so scatter chart doesn't show "Unknown"
    if sector_map:
        if "sector" in profiles.columns:
            profiles = profiles.copy()
            profiles["sector"] = profiles.apply(
                lambda r: sector_map.get(r["symbol"], r["sector"]) if r["sector"] in ("Unknown", "", None) else r["sector"],
                axis=1,
            )
        # Also enrich flow_summary for any charts that need it
        for sym in zscore_df["symbol"]:
            if sym not in profiles["symbol"].values and sym in sector_map:
                profiles = pd.concat([profiles, pd.DataFrame([{
                    "symbol": sym, "name": sym, "sector": sector_map[sym],
                }])], ignore_index=True)

    scatter_data = _generate_anomaly_scatter(zscore_df, profiles, holdings=holdings)
    portfolio_html = _portfolio_section_html(zscore_df, anomaly_df, profiles, holdings) if holdings else ""
    if flow_data and sector_map:
        sector_left, sector_right = _generate_sector_timeseries(flow_data, sector_map)
    else:
        sector_left, sector_right = "null", "null"
    sunburst_data = _generate_theme_sunburst(themes_df, holdings=holdings) if themes_df is not None else "null"
    top_movers_html = _top_movers_html(zscore_df, profiles, cluster_result, holdings=holdings)

    if cluster_result and flow_data:
        theme_left, theme_right, theme_stocks_html = _generate_theme_timeseries(
            cluster_result, flow_data, anomaly_df,
        )
    else:
        theme_left, theme_right, theme_stocks_html = "null", "null", ""

    anomaly_table = _anomaly_table_html(anomaly_df, holdings=holdings)
    theme_cards = _theme_cards_html(cluster_result) if cluster_result else "<p>LLM clustering was skipped.</p>"

    n_stocks = len(flow_summary)
    n_anomalies = len(anomaly_df) if anomaly_df is not None else 0
    n_inflows = len(anomaly_df[anomaly_df["direction"] == "inflow_surge"]) if not anomaly_df.empty else 0
    n_outflows = n_anomalies - n_inflows
    n_themes = len(cluster_result.get("themes", [])) if cluster_result else 0

    generated_ts = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    lookback = config_summary.get('lookback_days', '?')
    flow_window = config_summary.get('flow_window', '?')
    date_end = datetime.now().strftime('%b %d, %Y')
    from datetime import timedelta
    date_start = (datetime.now() - timedelta(days=int(lookback) * 1.5 + 10)).strftime('%b %d, %Y') if str(lookback).isdigit() else '?'

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Fund Flow Analysis — Bottom-Up Anomaly Report</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
    {_plotly_cdn()}
    <style>
        /* ── Color System ── */
        :root {{
            --bg-base: #0b0f1a;
            --bg-surface: #111827;
            --bg-elevated: #1e293b;
            --bg-hover: #243044;
            --border-subtle: rgba(148,163,184,0.1);
            --border-default: rgba(148,163,184,0.15);
            --border-strong: rgba(148,163,184,0.25);
            --text-primary: #f1f5f9;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --green: #34d399;
            --green-dim: rgba(52,211,153,0.12);
            --green-glow: rgba(52,211,153,0.25);
            --red: #f87171;
            --red-dim: rgba(248,113,113,0.12);
            --red-glow: rgba(248,113,113,0.25);
            --accent: #818cf8;
            --accent-dim: rgba(129,140,248,0.1);
            --accent-glow: rgba(129,140,248,0.3);
            --font-body: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            --font-mono: 'JetBrains Mono', 'SF Mono', 'Fira Code', 'Cascadia Code', monospace;
            --radius-sm: 8px;
            --radius-md: 12px;
            --radius-lg: 16px;
            --shadow-card: 0 1px 3px rgba(0,0,0,0.3), 0 4px 12px rgba(0,0,0,0.2);
            --shadow-elevated: 0 4px 16px rgba(0,0,0,0.4), 0 8px 32px rgba(0,0,0,0.3);
        }}

        /* ── Reset & Base ── */
        *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: var(--font-body);
            background: var(--bg-base);
            color: var(--text-primary);
            line-height: 1.6;
            -webkit-font-smoothing: antialiased;
            -moz-osx-font-smoothing: grayscale;
        }}

        /* ── Layout Shell ── */
        .page-wrapper {{
            max-width: 1400px;
            margin: 0 auto;
            padding: 0 2rem 4rem;
        }}

        /* ── Header ── */
        .header {{
            position: relative;
            padding: 2.5rem 0 2rem;
            margin-bottom: 2rem;
        }}
        .header::after {{
            content: '';
            position: absolute;
            bottom: 0;
            left: 0;
            right: 0;
            height: 2px;
            background: linear-gradient(90deg, var(--accent), var(--green), var(--accent));
            opacity: 0.5;
            border-radius: 2px;
        }}
        .header h1 {{
            font-size: 1.75rem;
            font-weight: 700;
            color: var(--text-primary);
            letter-spacing: -0.025em;
            margin-bottom: 0.35rem;
        }}
        .header .subtitle {{
            color: var(--text-muted);
            font-size: 0.875rem;
            font-weight: 400;
        }}
        .header .subtitle .date {{
            color: var(--text-secondary);
            font-family: var(--font-mono);
            font-size: 0.8rem;
        }}
        .disclaimer {{
            color: var(--text-muted);
            font-size: 0.8rem;
            line-height: 1.7;
            padding: 1rem 1.25rem;
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-left: 3px solid var(--accent);
            border-radius: var(--radius-sm);
            margin-bottom: 2.5rem;
        }}

        /* ── Section Titles ── */
        .section-title {{
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--text-muted);
            margin: 3rem 0 1.25rem;
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }}
        .section-title::after {{
            content: '';
            flex: 1;
            height: 1px;
            background: var(--border-subtle);
        }}

        /* ── Stat Cards ── */
        .stats {{
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 1rem;
            margin-bottom: 1rem;
        }}
        @media (max-width: 900px) {{
            .stats {{ grid-template-columns: repeat(3, 1fr); }}
        }}
        @media (max-width: 550px) {{
            .stats {{ grid-template-columns: repeat(2, 1fr); }}
        }}
        .stat-card {{
            background: linear-gradient(135deg, var(--bg-surface) 0%, var(--bg-elevated) 100%);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-md);
            padding: 1.25rem 1rem;
            text-align: center;
            box-shadow: var(--shadow-card);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
            position: relative;
            overflow: hidden;
        }}
        .stat-card::before {{
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 2px;
            background: var(--border-default);
            border-radius: 2px 2px 0 0;
        }}
        .stat-card:hover {{
            transform: translateY(-2px);
            box-shadow: var(--shadow-elevated);
        }}
        .stat-card .value {{
            font-family: var(--font-mono);
            font-size: 2rem;
            font-weight: 700;
            color: var(--text-primary);
            line-height: 1.2;
        }}
        .stat-card .label {{
            font-size: 0.65rem;
            font-weight: 600;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-top: 0.4rem;
        }}
        .stat-card.green::before {{ background: linear-gradient(90deg, var(--green), transparent); }}
        .stat-card.green .value {{ color: var(--green); }}
        .stat-card.green {{ box-shadow: var(--shadow-card), inset 0 1px 0 var(--green-dim); }}
        .stat-card.red::before {{ background: linear-gradient(90deg, var(--red), transparent); }}
        .stat-card.red .value {{ color: var(--red); }}
        .stat-card.red {{ box-shadow: var(--shadow-card), inset 0 1px 0 var(--red-dim); }}
        .stat-card.accent::before {{ background: linear-gradient(90deg, var(--accent), transparent); }}
        .stat-card.accent .value {{ color: var(--accent); }}

        /* ── Chart Containers ── */
        .chart-container {{
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-md);
            overflow: hidden;
            box-shadow: var(--shadow-card);
            padding: 1rem 0.5rem 0.25rem;
        }}
        .chart-label {{
            font-size: 0.95rem;
            font-weight: 600;
            color: var(--text-primary);
            padding: 0.75rem 1rem 0;
        }}

        /* ── Side-by-side Charts ── */
        .charts-row {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1.25rem;
        }}
        @media (max-width: 900px) {{
            .charts-row {{ grid-template-columns: 1fr; }}
        }}

        /* ── Data Table ── */
        .table-wrapper {{
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: var(--radius-md);
            overflow: hidden;
            box-shadow: var(--shadow-card);
        }}
        .data-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.82rem;
        }}
        .data-table th {{
            background: var(--bg-elevated);
            color: var(--text-secondary);
            padding: 0.75rem 1rem;
            text-align: left;
            font-weight: 600;
            text-transform: uppercase;
            font-size: 0.65rem;
            letter-spacing: 0.08em;
            border-bottom: 1px solid var(--border-default);
            cursor: pointer;
            user-select: none;
            white-space: nowrap;
            transition: color 0.15s ease;
            position: relative;
        }}
        .data-table th:hover {{
            color: var(--accent);
        }}
        .data-table th::after {{
            content: ' \\2195';
            font-size: 0.7rem;
            opacity: 0.3;
        }}
        .data-table th.sort-asc::after {{ content: ' \\2191'; opacity: 0.8; color: var(--accent); }}
        .data-table th.sort-desc::after {{ content: ' \\2193'; opacity: 0.8; color: var(--accent); }}
        .data-table th.num, .data-table td.num {{
            text-align: right;
        }}
        .data-table td {{
            padding: 0.6rem 1rem;
            border-bottom: 1px solid var(--border-subtle);
            color: var(--text-secondary);
            transition: background 0.1s ease;
        }}
        .data-table td.num {{
            font-family: var(--font-mono);
            font-size: 0.8rem;
            color: var(--text-primary);
        }}
        .data-table tbody tr {{
            transition: background 0.1s ease;
        }}
        .data-table tbody tr:hover {{
            background: var(--bg-hover);
        }}
        .data-table tbody tr:last-child td {{
            border-bottom: none;
        }}
        .data-table tr.inflow {{
            background: var(--green-dim);
        }}
        .data-table tr.inflow:hover {{
            background: rgba(52,211,153,0.18);
        }}
        .data-table tr.inflow td:first-child {{
            box-shadow: inset 3px 0 0 var(--green);
        }}
        .data-table tr.outflow {{
            background: var(--red-dim);
        }}
        .data-table tr.outflow:hover {{
            background: rgba(248,113,113,0.18);
        }}
        .data-table tr.outflow td:first-child {{
            box-shadow: inset 3px 0 0 var(--red);
        }}

        /* ── Theme Cards ── */
        .theme-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
            gap: 1.25rem;
        }}
        .theme-card {{
            background: linear-gradient(135deg, var(--bg-surface) 0%, var(--bg-elevated) 100%);
            border: 1px solid var(--border-subtle);
            border-left: 4px solid var(--border-default);
            border-radius: var(--radius-md);
            padding: 1.25rem 1.5rem;
            box-shadow: var(--shadow-card);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }}
        .theme-card:hover {{
            transform: translateY(-2px);
            box-shadow: var(--shadow-elevated);
        }}
        .theme-card.inflow {{
            border-left-color: var(--green);
        }}
        .theme-card.outflow {{
            border-left-color: var(--red);
        }}
        .theme-card-header {{
            margin-bottom: 0.5rem;
        }}
        .dir-badge {{
            display: inline-block;
            font-size: 0.6rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            padding: 0.2rem 0.6rem;
            border-radius: 4px;
            background: var(--bg-hover);
            color: var(--text-muted);
        }}
        .dir-badge.inflow {{
            background: var(--green-dim);
            color: var(--green);
        }}
        .dir-badge.outflow {{
            background: var(--red-dim);
            color: var(--red);
        }}
        .theme-card h3 {{
            font-size: 1rem;
            font-weight: 600;
            color: var(--text-primary);
            margin-bottom: 0.5rem;
            line-height: 1.4;
        }}
        .theme-card .catalyst {{
            font-size: 0.82rem;
            color: var(--text-secondary);
            line-height: 1.6;
            margin-bottom: 0.75rem;
        }}
        .theme-card .stocks-list {{
            font-family: var(--font-mono);
            font-size: 0.75rem;
            color: var(--text-muted);
            padding-top: 0.5rem;
            border-top: 1px solid var(--border-subtle);
            line-height: 1.8;
        }}

        /* ── Config Footer ── */
        .config-bar {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.75rem 2rem;
            font-size: 0.72rem;
            color: var(--text-muted);
            padding: 1rem 0;
            margin-top: 3rem;
            border-top: 1px solid var(--border-subtle);
        }}
        .config-bar .config-item {{
            display: flex;
            align-items: center;
            gap: 0.4rem;
        }}
        .config-bar .config-label {{
            color: var(--text-muted);
            font-weight: 500;
        }}
        .config-bar .config-value {{
            font-family: var(--font-mono);
            color: var(--text-secondary);
        }}

        /* ── Footer ── */
        .footer {{
            text-align: center;
            color: var(--text-muted);
            font-size: 0.7rem;
            padding: 2rem 0 1rem;
            border-top: 1px solid var(--border-subtle);
            margin-top: 1.5rem;
        }}
        .footer .gen-label {{
            color: var(--text-muted);
        }}
        .footer .gen-time {{
            font-family: var(--font-mono);
            color: var(--text-secondary);
        }}

        /* ── Load Animations ── */
        @keyframes fadeInUp {{
            from {{ opacity: 0; transform: translateY(16px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        .animate-in {{
            animation: fadeInUp 0.5s ease-out both;
        }}
        .delay-1 {{ animation-delay: 0.05s; }}
        .delay-2 {{ animation-delay: 0.12s; }}
        .delay-3 {{ animation-delay: 0.2s; }}
        .delay-4 {{ animation-delay: 0.28s; }}
        .delay-5 {{ animation-delay: 0.36s; }}
        .delay-6 {{ animation-delay: 0.44s; }}
        .delay-7 {{ animation-delay: 0.52s; }}

        /* ── Theme Stock Breakdown ── */
        .theme-stocks-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(420px, 1fr));
            gap: 1.2rem;
            margin-top: 1rem;
        }}
        .theme-stock-block {{
            background: var(--card-bg);
            border: 1px solid var(--border-subtle);
            border-radius: 10px;
            padding: 1.2rem 1.4rem;
            transition: border-color 0.2s;
            overflow: hidden;
        }}
        .theme-stock-block:hover {{
            border-color: rgba(148,163,184,0.25);
        }}
        .theme-stock-header {{
            display: flex;
            align-items: center;
            gap: 0.6rem;
            margin-bottom: 0.5rem;
        }}
        .theme-stock-header .dir-badge {{
            font-size: 0.65rem;
            font-weight: 600;
            padding: 0.15rem 0.5rem;
            border-radius: 4px;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .theme-stock-header .dir-badge.inflow {{
            background: rgba(52,211,153,0.15);
            color: #34d399;
        }}
        .theme-stock-header .dir-badge.outflow {{
            background: rgba(248,113,113,0.15);
            color: #f87171;
        }}
        .theme-stock-name {{
            font-weight: 600;
            color: var(--text-primary);
            font-size: 0.95rem;
            word-wrap: break-word;
            overflow-wrap: break-word;
        }}
        .theme-stock-catalyst {{
            color: var(--text-secondary);
            font-size: 0.8rem;
            line-height: 1.45;
            margin: 0.25rem 0 0.8rem;
        }}
        .mini-table {{
            font-size: 0.75rem;
            display: block;
            overflow-x: auto;
        }}
        .mini-table th, .mini-table td {{
            padding: 0.35rem 0.6rem;
        }}

        /* ── Portfolio ── */
        .portfolio-stats {{
            margin-bottom: 1.25rem;
        }}
        .portfolio-anomaly-badge {{
            display: inline-block;
            font-size: 0.55rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            padding: 0.1rem 0.4rem;
            border-radius: 3px;
            background: var(--accent-dim);
            color: var(--accent);
            vertical-align: middle;
            margin-left: 0.3rem;
        }}
        .quadrant-pill {{
            display: inline-block;
            font-size: 0.65rem;
            font-weight: 600;
            padding: 0.15rem 0.5rem;
            border: 1px solid;
            border-radius: 4px;
            white-space: nowrap;
        }}
        .data-table tr.portfolio-highlight {{
            background: var(--accent-dim) !important;
        }}
        .data-table tr.portfolio-highlight td:first-child {{
            box-shadow: inset 3px 0 0 var(--accent) !important;
        }}
        .data-table tr.portfolio-highlight:hover {{
            background: rgba(129,140,248,0.18) !important;
        }}

        /* ── Theme Map Row (sunburst + top movers) ── */
        .theme-map-row {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1.25rem;
            align-items: start;
        }}
        @media (max-width: 900px) {{
            .theme-map-row {{ grid-template-columns: 1fr; }}
        }}

        /* ── Top Movers ── */
        .top-movers-wrap {{
            display: flex;
            flex-direction: column;
            height: 100%;
        }}
        .top-movers-title {{
            font-size: 0.95rem;
            font-weight: 600;
            color: var(--text-primary);
            padding: 0.75rem 1rem 0.5rem;
            flex-shrink: 0;
        }}
        .top-movers-list {{
            padding: 0 0.75rem;
            overflow-y: auto;
            flex: 1;
            min-height: 0;
        }}
        .top-movers-list::-webkit-scrollbar {{
            width: 4px;
        }}
        .top-movers-list::-webkit-scrollbar-track {{
            background: transparent;
        }}
        .top-movers-list::-webkit-scrollbar-thumb {{
            background: var(--border-default);
            border-radius: 2px;
        }}
        .mover-row {{
            display: flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.3rem 0.5rem;
            border-bottom: 1px solid var(--border-subtle);
            transition: background 0.1s ease;
        }}
        .mover-row:last-child {{
            border-bottom: none;
        }}
        .mover-row:hover {{
            background: var(--bg-hover);
            border-radius: var(--radius-sm);
        }}
        .mover-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            flex-shrink: 0;
        }}
        .mover-info {{
            flex: 1;
            min-width: 0;
            display: flex;
            flex-direction: column;
        }}
        .mover-symbol {{
            font-family: var(--font-mono);
            font-weight: 600;
            font-size: 0.82rem;
            color: var(--text-primary);
        }}
        .mover-name {{
            font-size: 0.72rem;
            color: var(--text-muted);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
        .mover-stats {{
            display: flex;
            flex-direction: column;
            align-items: flex-end;
            flex-shrink: 0;
        }}
        .mover-z {{
            font-family: var(--font-mono);
            font-weight: 600;
            font-size: 0.82rem;
        }}
        .mover-flow {{
            font-family: var(--font-mono);
            font-size: 0.7rem;
            color: var(--text-muted);
        }}
        .quadrant-section {{
            margin-bottom: 0.15rem;
        }}
        .quadrant-rows {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0 0.5rem;
        }}
        .quadrant-header {{
            display: flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.4rem 0.5rem 0.15rem;
            border-bottom: 1px solid var(--border-default);
            position: sticky;
            top: 0;
            background: var(--bg-surface);
            z-index: 1;
        }}
        .quadrant-dot {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            flex-shrink: 0;
        }}
        .quadrant-name {{
            font-size: 0.75rem;
            font-weight: 600;
            color: var(--text-primary);
        }}
        .quadrant-desc {{
            font-size: 0.65rem;
            color: var(--text-muted);
        }}
    </style>
</head>
<body>
    <div class="page-wrapper">

        <!-- Header -->
        <div class="header animate-in delay-1">
            <h1>Fund Flow Analysis</h1>
            <p class="subtitle">Bottom-Up Anomaly Detection &mdash; <span class="date">{date_start} &ndash; {date_end}</span> &middot; {lookback}d lookback &middot; {flow_window}d flow window</p>
        </div>

        <p class="disclaimer animate-in delay-1">
            Volume-weighted flow proxy based on Typical Price direction, not institutional order data.
            Z-scores measure deviation from a stock's own recent history.
            LLM themes are hypotheses, not predictions.
        </p>

        <!-- Stats -->
        <div class="stats animate-in delay-2">
            <div class="stat-card">
                <div class="value">{n_stocks:,}</div>
                <div class="label">Stocks Scanned</div>
            </div>
            <div class="stat-card accent">
                <div class="value">{n_anomalies:,}</div>
                <div class="label">Anomalies</div>
            </div>
            <div class="stat-card green">
                <div class="value">{n_inflows:,}</div>
                <div class="label">Inflow Surges</div>
            </div>
            <div class="stat-card red">
                <div class="value">{n_outflows:,}</div>
                <div class="label">Outflow Surges</div>
            </div>
            <div class="stat-card">
                <div class="value">{n_themes:,}</div>
                <div class="label">Themes Found</div>
            </div>
        </div>

        <!-- My Portfolio (if holdings provided) -->
        {portfolio_html}

        <!-- Anomaly Scatter (full width, prominent) -->
        <div class="section-title animate-in delay-3">Anomaly Map</div>
        <div class="chart-container animate-in delay-3">
            <div class="chart-label">Fund Flow Anomaly Scatter</div>
            <div id="scatter-chart"></div>
        </div>

        <!-- Sector Time Series (two columns) -->
        <div class="section-title animate-in delay-4">Sector Flow</div>
        <div class="charts-row animate-in delay-4">
            <div class="chart-container">
                <div id="sector-chart-left"></div>
            </div>
            <div class="chart-container">
                <div id="sector-chart-right"></div>
            </div>
        </div>

        <!-- Theme Map: Sunburst + Top Movers -->
        <div class="section-title animate-in delay-4">Theme Map</div>
        <div class="theme-map-row animate-in delay-4">
            <div class="chart-container" id="sunburst-container">
                <div class="chart-label">LLM-Identified Themes</div>
                <div id="sunburst-chart"></div>
            </div>
            <div class="chart-container" id="movers-container">
                {top_movers_html}
            </div>
        </div>

        <!-- Anomaly Table -->
        <div class="section-title animate-in delay-5">Flagged Anomalies</div>
        <div class="table-wrapper animate-in delay-5">
            {anomaly_table}
        </div>

        <!-- Theme Cards -->
        <div class="section-title animate-in delay-6">LLM-Identified Themes</div>
        <div class="theme-grid animate-in delay-6">
            {theme_cards}
        </div>

        <!-- Theme Flow Time Series -->
        <div class="section-title animate-in delay-7">Theme Flow Over Time</div>
        <div class="charts-row animate-in delay-7">
            <div class="chart-container">
                <div id="theme-chart-left"></div>
            </div>
            <div class="chart-container">
                <div id="theme-chart-right"></div>
            </div>
        </div>

        <!-- Theme Stock Breakdown -->
        <div class="section-title animate-in delay-7">Theme Stock Breakdown</div>
        <div class="theme-stocks-grid animate-in delay-7">
            {theme_stocks_html}
        </div>

        <!-- Config -->
        <div class="config-bar animate-in delay-7">
            <div class="config-item"><span class="config-label">Provider</span><span class="config-value">{config_summary.get('provider', '?')}</span></div>
            <div class="config-item"><span class="config-label">Lookback</span><span class="config-value">{config_summary.get('lookback_days', '?')}d</span></div>
            <div class="config-item"><span class="config-label">Flow Window</span><span class="config-value">{config_summary.get('flow_window', '?')}d</span></div>
            <div class="config-item"><span class="config-label">Z Threshold</span><span class="config-value">{config_summary.get('zscore_threshold', '?')}</span></div>
            <div class="config-item"><span class="config-label">LLM</span><span class="config-value">{config_summary.get('llm_model', 'N/A')}</span></div>
        </div>

        <!-- Footer -->
        <div class="footer animate-in delay-7">
            <span class="gen-label">Generated by</span> <strong>quant-net-flow</strong>
            &nbsp;&middot;&nbsp;
            <span class="gen-time">{generated_ts}</span>
        </div>

    </div>

    <script>
        /* ── Plotly Charts ── */
        var plotlyConfig = {{responsive: true, displayModeBar: false}};

        var scatterSpec = {scatter_data};
        Plotly.newPlot('scatter-chart', scatterSpec.data, scatterSpec.layout, plotlyConfig);

        var sectorLeft = {sector_left};
        if (sectorLeft) {{
            Plotly.newPlot('sector-chart-left', sectorLeft.data, sectorLeft.layout, plotlyConfig);
        }}
        var sectorRight = {sector_right};
        if (sectorRight) {{
            Plotly.newPlot('sector-chart-right', sectorRight.data, sectorRight.layout, plotlyConfig);
        }}

        var themeLeft = {theme_left};
        if (themeLeft) {{
            Plotly.newPlot('theme-chart-left', themeLeft.data, themeLeft.layout, plotlyConfig);
        }}
        var themeRight = {theme_right};
        if (themeRight) {{
            Plotly.newPlot('theme-chart-right', themeRight.data, themeRight.layout, plotlyConfig);
        }}

        var sunburstSpec = {sunburst_data};
        if (sunburstSpec) {{
            Plotly.newPlot('sunburst-chart', sunburstSpec.data, sunburstSpec.layout, plotlyConfig);
        }} else {{
            document.getElementById('sunburst-chart').innerHTML = '<p style="padding:2rem;color:var(--text-muted);font-family:var(--font-body);font-size:0.85rem;">No theme data available.</p>';
        }}

        /* ── Sync Top Movers height to Sunburst ── */
        (function() {{
            var src = document.getElementById('sunburst-container');
            var dst = document.getElementById('movers-container');
            if (src && dst) {{
                var h = src.offsetHeight + 'px';
                dst.style.height = h;
            }}
        }})();

        /* ── Table Sorting ── */
        (function() {{
            var table = document.getElementById('anomaly-table');
            if (!table) return;
            var headers = table.querySelectorAll('th');
            var tbody = table.querySelector('tbody');
            var currentSort = {{ col: -1, asc: true }};

            function parseVal(text) {{
                var num = parseFloat(text.replace(/,/g, ''));
                return isNaN(num) ? text.toLowerCase() : num;
            }}

            headers.forEach(function(th) {{
                th.addEventListener('click', function() {{
                    var col = parseInt(th.getAttribute('data-col'));
                    if (col === currentSort.col) {{
                        currentSort.asc = !currentSort.asc;
                    }} else {{
                        currentSort.col = col;
                        currentSort.asc = true;
                    }}
                    headers.forEach(function(h) {{ h.classList.remove('sort-asc', 'sort-desc'); }});
                    th.classList.add(currentSort.asc ? 'sort-asc' : 'sort-desc');

                    var rows = Array.from(tbody.querySelectorAll('tr'));
                    rows.sort(function(a, b) {{
                        var aVal = parseVal(a.children[col].textContent);
                        var bVal = parseVal(b.children[col].textContent);
                        if (typeof aVal === 'number' && typeof bVal === 'number') {{
                            return currentSort.asc ? aVal - bVal : bVal - aVal;
                        }}
                        if (aVal < bVal) return currentSort.asc ? -1 : 1;
                        if (aVal > bVal) return currentSort.asc ? 1 : -1;
                        return 0;
                    }});
                    rows.forEach(function(row) {{ tbody.appendChild(row); }});
                }});
            }});
        }})();
    </script>
</body>
</html>"""

    output = Path(output_path)
    output.write_text(html, encoding="utf-8")
    return str(output)
