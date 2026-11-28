# Biosecurity Infodemiology Pipeline

Prototype pipeline for tracking regional and temporal public reactions to vaccination and infectious disease coverage across Ukrainian Telegram news channels using local LLM framing and emoji-reaction analysis.

## Setup

**Prerequisites:** [uv](https://docs.astral.sh/uv/), Apple Silicon Mac (for `mlx-lm`), and Telegram API credentials from [my.telegram.org](https://my.telegram.org).

1. **Install dependencies from `uv.lock`:**
   ```bash
   uv sync --frozen
   ```

2. **Configure environment variables:**
   Create a `.env` file in the project root:
   ```env
   TG_API_ID=your_api_id
   TG_API_HASH=your_api_hash
   ```

## Pipeline Execution & Outputs

Run the scripts sequentially using `uv run`:

| Step | Command | Purpose | Outputs |
|---|---|---|---|
| **1. Scrape** | `uv run python scrape_posts.py` | Pulls keyword-matched health posts and a 1-in-50 unrelated baseline sample via `Telethon`. *(Prompts for Telegram login on first run.)* | `data/posts_with_baseline.jsonl` |
| **2. Classify** | `uv run python classify_posts.py` | Filters false positives (`irrelevant`) and classifies health posts into `outbreak_mortality`, `vaccine_policy`, or `mixed` locally via `mlx-lm`. | `data/posts_classified.jsonl` |
| **3. Metrics** | `uv run python prepare_metrics.py` | Maps emojis into raw and frame-conditional valence buckets and computes view-normalized engagement rates. | `data/posts_clean.parquet`<br>`outputs/tables/summary_*.csv` |
| **4. Visuals** | `uv run python generate_visuals.py` | Builds Table 1 and exports 300-DPI plots (monthly volume, related vs. baseline, reaction composition by city, and 2024–2026 event shifts). | `outputs/tables/table1_corpus_summary.{csv,md}`<br>`outputs/figures/fig1_*.png` – `fig4_*.png` |
| **5. Stats** | `uv run python run_stats.py` | Runs within-region Mann-Whitney U (with BH-FDR), cross-region and temporal Kruskal-Wallis tests, and exports illustrative posts. | `outputs/tables/stats_*.{csv,md}`<br>`outputs/tables/examples_*.csv` |