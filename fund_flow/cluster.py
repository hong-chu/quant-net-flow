"""LLM-powered theme clustering — the novel piece.

Given a set of stocks flagged as anomalous, we feed their company descriptions
to an LLM and ask: "What theme connects these stocks?"

This is the bottom-up insight: instead of starting with a thesis,
we let the data surface the pattern and the LLM name it.

Supports two modes:
  1. claude CLI (default) — uses the locally installed claude command, no API key needed
  2. anthropic API — uses ANTHROPIC_API_KEY if --use-api is set
"""

import json
import logging
import subprocess
import tempfile
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

CLUSTER_SYSTEM = """You are a quantitative finance analyst. You will receive a list of stocks
that are experiencing abnormal fund flow (either unusual inflows or outflows).

Your job: identify the common themes or catalysts that explain WHY money is flowing
into or out of these specific stocks at the same time.

Rules:
- Be specific. "Technology" is not a theme. "AI inference chip demand" is.
- Each theme must have at least 2 stocks supporting it.
- A stock can belong to multiple themes.
- If no clear theme connects a stock, put it in "Uncategorized".
- For each theme, write a 1-sentence hypothesis about the catalyst.

Return ONLY valid JSON in this exact format:
{
  "themes": [
    {
      "name": "theme name",
      "catalyst": "one-sentence hypothesis",
      "direction": "inflow" or "outflow",
      "stocks": ["SYM1", "SYM2"]
    }
  ],
  "uncategorized": ["SYM3"]
}"""

CLUSTER_USER = """Here are {count} stocks with abnormal fund flow in the past {window} trading days.

INFLOW SURGES (unusual buying pressure):
{inflow_block}

OUTFLOW SURGES (unusual selling pressure):
{outflow_block}

Identify the themes connecting these stocks. Return JSON only."""


def _format_stock_block(df: pd.DataFrame) -> str:
    if df.empty:
        return "(none)"

    lines = []
    for _, row in df.iterrows():
        desc = row.get("description", "")
        if len(desc) > 300:
            desc = desc[:300] + "..."
        lines.append(
            f"- {row['symbol']} ({row.get('name', row['symbol'])}): "
            f"sector={row.get('sector', '?')}, industry={row.get('industry', '?')}, "
            f"z-score={row['zscore']:.2f}\n  Description: {desc}"
        )
    return "\n".join(lines)


def _build_prompt(anomaly_df: pd.DataFrame, flow_window: int, max_clusters: int) -> str:
    inflows = anomaly_df[anomaly_df["direction"] == "inflow_surge"]
    outflows = anomaly_df[anomaly_df["direction"] == "outflow_surge"]

    user_msg = CLUSTER_USER.format(
        count=len(anomaly_df),
        window=flow_window,
        inflow_block=_format_stock_block(inflows),
        outflow_block=_format_stock_block(outflows),
    )

    return CLUSTER_SYSTEM + f"\nIdentify at most {max_clusters} themes.\n\n" + user_msg


def _parse_llm_response(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1]
        raw = raw.rsplit("```", 1)[0]

    start = raw.find("{")
    end = raw.rfind("}") + 1
    if start >= 0 and end > start:
        raw = raw[start:end]

    return json.loads(raw)


def cluster_anomalies_cli(
    anomaly_df: pd.DataFrame,
    flow_window: int = 10,
    max_clusters: int = 8,
) -> dict:
    """
    Use the locally installed `claude` CLI for theme clustering.
    No API key needed — uses whatever auth the CLI already has.
    """
    if anomaly_df.empty:
        return {"themes": [], "uncategorized": []}

    prompt = _build_prompt(anomaly_df, flow_window, max_clusters)

    logger.info(f"Sending {len(anomaly_df)} stocks to claude CLI for clustering...")

    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write(prompt)
        prompt_file = f.name

    try:
        result = subprocess.run(
            ["claude", "-p", prompt, "--output-format", "text"],
            capture_output=True,
            text=True,
            timeout=120,
        )

        if result.returncode != 0:
            logger.error(f"claude CLI failed: {result.stderr[:500]}")
            return {"themes": [], "uncategorized": anomaly_df["symbol"].tolist()}

        raw = result.stdout
        return _parse_llm_response(raw)

    except FileNotFoundError:
        logger.error("claude CLI not found. Install it or use --use-api with ANTHROPIC_API_KEY.")
        return {"themes": [], "uncategorized": anomaly_df["symbol"].tolist()}
    except subprocess.TimeoutExpired:
        logger.error("claude CLI timed out after 120s")
        return {"themes": [], "uncategorized": anomaly_df["symbol"].tolist()}
    except json.JSONDecodeError as e:
        logger.error(f"LLM returned invalid JSON: {e}\nRaw: {raw[:500]}")
        return {"themes": [], "uncategorized": anomaly_df["symbol"].tolist(), "raw_response": raw}
    finally:
        import os
        os.unlink(prompt_file)


def cluster_anomalies(
    anomaly_df: pd.DataFrame,
    api_key: Optional[str] = None,
    model: str = "claude-haiku-4-5-20251001",
    flow_window: int = 10,
    max_clusters: int = 8,
) -> dict:
    """
    Send anomalous stocks to Claude for theme identification via the Anthropic API.
    Falls back to CLI if no api_key is provided.
    """
    if not api_key:
        return cluster_anomalies_cli(anomaly_df, flow_window, max_clusters)

    import anthropic

    if anomaly_df.empty:
        return {"themes": [], "uncategorized": []}

    inflows = anomaly_df[anomaly_df["direction"] == "inflow_surge"]
    outflows = anomaly_df[anomaly_df["direction"] == "outflow_surge"]

    user_msg = CLUSTER_USER.format(
        count=len(anomaly_df),
        window=flow_window,
        inflow_block=_format_stock_block(inflows),
        outflow_block=_format_stock_block(outflows),
    )

    client = anthropic.Anthropic(api_key=api_key)

    logger.info(f"Sending {len(anomaly_df)} stocks to {model} for clustering...")

    response = client.messages.create(
        model=model,
        max_tokens=2048,
        system=CLUSTER_SYSTEM + f"\nIdentify at most {max_clusters} themes.",
        messages=[{"role": "user", "content": user_msg}],
    )

    raw = response.content[0].text.strip()

    try:
        return _parse_llm_response(raw)
    except json.JSONDecodeError as e:
        logger.error(f"LLM returned invalid JSON: {e}\nRaw: {raw[:500]}")
        return {"themes": [], "uncategorized": anomaly_df["symbol"].tolist(), "raw_response": raw}


def themes_to_dataframe(cluster_result: dict) -> pd.DataFrame:
    rows = []
    for theme in cluster_result.get("themes", []):
        for sym in theme.get("stocks", []):
            rows.append({
                "symbol": sym,
                "theme": theme["name"],
                "catalyst": theme.get("catalyst", ""),
                "direction": theme.get("direction", "unknown"),
            })

    for sym in cluster_result.get("uncategorized", []):
        rows.append({
            "symbol": sym,
            "theme": "Uncategorized",
            "catalyst": "",
            "direction": "unknown",
        })

    return pd.DataFrame(rows)
