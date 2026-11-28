import os
import polars as pl
from scipy.stats import false_discovery_control, kruskal, mannwhitneyu

INPUT_PARQUET = "data/posts_clean.parquet"
TABLE_DIR = "outputs/tables"
os.makedirs(TABLE_DIR, exist_ok=True)

REGIONS = ["lviv", "kyiv", "kharkiv"]
MIN_RX = 5

def save_table(df: pl.DataFrame, name: str) -> None:
    csv_path = os.path.join(TABLE_DIR, f"{name}.csv")
    md_path = os.path.join(TABLE_DIR, f"{name}.md")
    df.write_csv(csv_path)

    cols = df.columns
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for row in df.iter_rows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved {csv_path} and {md_path}")


def run_within_region_mwu(df: pl.DataFrame) -> pl.DataFrame:
    """Test 1: Within-region Mann-Whitney U (Health group vs. Unrelated Baseline)."""
    metrics = [
        ("reactions_per_1k_views", False),
        ("forwards_per_1k_views", False),
        ("raw_mockery_share", True),
        ("raw_anger_neg_share", True),
        ("raw_sad_alarm_share", True),
    ]
    rows = []

    for region in REGIONS:
        reg_df = df.filter(pl.col("region") == region)
        for grp in ["vaccine_mention", "outbreak_mortality"]:
            for metric, needs_min_rx in metrics:
                sub = reg_df.filter(pl.col("total_reactions") >= MIN_RX) if needs_min_rx else reg_df
                a = sub.filter(pl.col("analysis_group") == grp)[metric].drop_nulls().to_list()
                b = sub.filter(pl.col("analysis_group") == "baseline")[metric].drop_nulls().to_list()

                if len(a) < 3 or len(b) < 3:
                    continue

                stat, p_val = mannwhitneyu(a, b, alternative="two-sided")
                med_a = pl.Series(a).median()
                med_b = pl.Series(b).median()

                rows.append({
                    "region": region,
                    "group_vs_baseline": grp,
                    "metric": metric,
                    "n_health": len(a),
                    "n_baseline": len(b),
                    "med_health": round(med_a, 4),
                    "med_baseline": round(med_b, 4),
                    "u_stat": round(stat, 1),
                    "p_value": p_val,
                })

    res = pl.DataFrame(rows)
    if res.height > 0:
        q_vals = false_discovery_control(res["p_value"].to_list(), method="bh")
        res = res.with_columns(
            pl.col("p_value").round(4),
            pl.Series("q_value_fdr", [round(float(q), 4) for q in q_vals]),
            pl.Series("sig_fdr_05", [q < 0.05 for q in q_vals]),
        )
    return res


def run_cross_region_kw(df: pl.DataFrame) -> pl.DataFrame:
    """Test 2: Cross-region Kruskal-Wallis (Lviv vs. Kyiv vs. Kharkiv)."""
    tests = [
        ("vaccine_mention", "reactions_per_1k_views", False),
        ("vaccine_mention", "forwards_per_1k_views", False),
        ("vaccine_mention", "vac_resistance_share", True),
        ("vaccine_mention", "vac_pro_support_share", True),
        ("outbreak_mortality", "reactions_per_1k_views", False),
        ("outbreak_mortality", "forwards_per_1k_views", False),
        ("outbreak_mortality", "outbreak_alarm_share", True),
        ("outbreak_mortality", "outbreak_dismissal_share", True),
    ]
    rows = []

    for grp, metric, needs_min_rx in tests:
        sub = df.filter(pl.col("analysis_group") == grp)
        if needs_min_rx:
            sub = sub.filter(pl.col("total_reactions") >= MIN_RX)

        samples = {}
        for r in REGIONS:
            vals = sub.filter(pl.col("region") == r)[metric].drop_nulls().to_list()
            if len(vals) >= 3:
                samples[r] = vals

        if len(samples) < 2:
            continue

        stat, p_val = kruskal(*samples.values())
        rows.append({
            "analysis_group": grp,
            "metric": metric,
            "regions_tested": ",".join(samples.keys()),
            "n_per_region": ",".join(str(len(v)) for v in samples.values()),
            "h_stat": round(stat, 3),
            "p_value": round(p_val, 4),
            "sig_05": p_val < 0.05,
        })

    return pl.DataFrame(rows)


def run_temporal_shift_kw(df: pl.DataFrame) -> pl.DataFrame:
    """Test 3: Temporal shift across 2024, 2025, and 2026 (Kruskal-Wallis)."""
    tagged = df.filter(pl.col("total_reactions") >= MIN_RX).with_columns(
        period=pl.when(pl.col("date_utc") < "2025-01-01")
        .then(pl.lit("2024"))
        .when(pl.col("date_utc") < "2026-01-01")
        .then(pl.lit("2025"))
        .otherwise(pl.lit("2026"))
    )

    tests = [
        ("vaccine_mention", "vac_resistance_share"),
        ("vaccine_mention", "vac_pro_support_share"),
        ("outbreak_mortality", "outbreak_alarm_share"),
        ("outbreak_mortality", "outbreak_dismissal_share"),
    ]
    rows = []

    for grp, metric in tests:
        sub = tagged.filter(pl.col("analysis_group") == grp)
        samples = {}
        for p in ["2024", "2025", "2026"]:
            vals = sub.filter(pl.col("period") == p)[metric].drop_nulls().to_list()
            if len(vals) >= 3:
                samples[p] = vals

        if len(samples) < 2:
            continue

        stat, p_val = kruskal(*samples.values())
        rows.append({
            "analysis_group": grp,
            "metric": metric,
            "periods_tested": ",".join(samples.keys()),
            "n_per_period": ",".join(str(len(v)) for v in samples.values()),
            "h_stat": round(stat, 3),
            "p_value": round(p_val, 4),
            "sig_05": p_val < 0.05,
        })

    return pl.DataFrame(rows)


def export_top_examples(df: pl.DataFrame) -> None:
    """Export top illustrative health posts for Pages 4-5 qualitative discussion."""
    sub = df.filter(pl.col("total_reactions") >= MIN_RX)

    top_vac = (
        sub.filter(pl.col("analysis_group") == "vaccine_mention")
        .sort("vac_resistance_share", descending=True)
        .head(5)
        .select([
            "region", "date_utc", "frame", "views", "total_reactions",
            "vac_resistance_share", "vac_pro_support_share", "text",
        ])
    )
    top_outbreak = (
        sub.filter(pl.col("analysis_group") == "outbreak_mortality")
        .sort("outbreak_alarm_share", descending=True)
        .head(5)
        .select([
            "region", "date_utc", "frame", "views", "total_reactions",
            "outbreak_alarm_share", "outbreak_dismissal_share", "text",
        ])
    )

    top_vac.write_csv(os.path.join(TABLE_DIR, "examples_top_vaccine_resistance.csv"))
    top_outbreak.write_csv(os.path.join(TABLE_DIR, "examples_top_outbreak_alarm.csv"))
    print("Saved illustrative post examples to outputs/tables/examples_*.csv")


def main():
    df = pl.read_parquet(INPUT_PARQUET)

    with pl.Config(tbl_cols=-1, tbl_rows=40, tbl_width_chars=160):
        print("=== 1. WITHIN-REGION MANN-WHITNEY U (HEALTH vs. BASELINE) ===")
        mwu = run_within_region_mwu(df)
        print(mwu)
        save_table(mwu, "stats_within_region_mwu")

        print("\n=== 2. CROSS-REGION KRUSKAL-WALLIS (LVIV vs. KYIV vs. KHARKIV) ===")
        kw_reg = run_cross_region_kw(df)
        print(kw_reg)
        save_table(kw_reg, "stats_cross_region_kw")

        print("\n=== 3. TEMPORAL SHIFT KRUSKAL-WALLIS (2024 vs. 2025 vs. 2026) ===")
        kw_time = run_temporal_shift_kw(df)
        print(kw_time)
        save_table(kw_time, "stats_temporal_shift_kw")

    export_top_examples(df)


if __name__ == "__main__":
    main()