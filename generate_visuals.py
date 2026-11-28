import os
import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns

INPUT_PARQUET = "data/posts_clean.parquet"
TABLE_DIR = "outputs/tables"
FIG_DIR = "outputs/figures"

os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
REGION_ORDER = ["lviv", "kyiv", "kharkiv"]
REGION_LABELS = {"lviv": "Lviv (West)", "kyiv": "Kyiv (Center)", "kharkiv": "Kharkiv (East)"}
GROUP_ORDER = ["vaccine_mention", "outbreak_mortality", "baseline"]
GROUP_LABELS = {
    "vaccine_mention": "Vaccine Mention",
    "outbreak_mortality": "Outbreak / Mortality",
    "baseline": "Unrelated Baseline",
}


def build_table1(df: pl.DataFrame) -> None:
    """Export Table 1 (Corpus & Frame Summary) dynamically to CSV and Markdown."""
    t1 = (
        df.group_by(["region", "analysis_group"])
        .agg(
            n_posts=pl.len(),
            med_views=pl.col("views").median().round(0).cast(pl.Int64),
            med_rx_per_1k=pl.col("reactions_per_1k_views").median().round(2),
            med_fwd_per_1k=pl.col("forwards_per_1k_views").median().round(2),
            mean_pos_pct=(pl.col("raw_positive_share").mean() * 100).round(1),
            mean_mock_pct=(pl.col("raw_mockery_share").mean() * 100).round(1),
            mean_anger_pct=(pl.col("raw_anger_neg_share").mean() * 100).round(1),
            mean_sad_pct=(pl.col("raw_sad_alarm_share").mean() * 100).round(1),
        )
        .sort(["region", "analysis_group"])
    )

    csv_path = os.path.join(TABLE_DIR, "table1_corpus_summary.csv")
    t1.write_csv(csv_path)
    md_path = os.path.join(TABLE_DIR, "table1_corpus_summary.md")
    cols = t1.columns
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for row in t1.iter_rows():
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Saved Table 1 to {csv_path} and {md_path}")


def plot_fig1_monthly_volume(df: pl.DataFrame) -> None:
    """Figure 1: Monthly health-post volume across regions with epidemiological milestones."""
    health = df.filter(pl.col("analysis_group") != "baseline")
    all_months = sorted(df["year_month"].unique().to_list())

    grid = pl.DataFrame({"region": REGION_ORDER}).join(
        pl.DataFrame({"year_month": all_months}), how="cross"
    )
    monthly = (
        grid.join(
            health.group_by(["region", "year_month"]).agg(posts=pl.len()),
            on=["region", "year_month"],
            how="left",
        )
        .with_columns(pl.col("posts").fill_null(0))
        .sort(["region", "year_month"])
    )

    fig, ax = plt.subplots(figsize=(10, 4.5))
    palette = {"lviv": "#1f77b4", "kyiv": "#2ca02c", "kharkiv": "#d62728"}

    for reg in REGION_ORDER:
        sub = monthly.filter(pl.col("region") == reg)
        ax.plot(
            sub["year_month"].to_list(),
            sub["posts"].to_list(),
            marker="o",
            markersize=4,
            linewidth=2,
            label=REGION_LABELS[reg],
            color=palette[reg],
        )

    milestones = [
        ("2025-03", "Q1 2025 Measles Surge &\nMOH Order No. 396"),
        ("2026-01", "Jan 1, 2026 Updated\nVaccination Calendar"),
    ]
    ymax = monthly["posts"].max() or 1
    for m_date, m_label in milestones:
        if m_date in all_months:
            idx = all_months.index(m_date)
            ax.axvline(idx, color="black", linestyle="--", linewidth=1.1, alpha=0.7)
            ax.text(
                idx + 0.25,
                ymax * 0.92,
                m_label,
                fontsize=8.5,
                va="top",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.85),
            )

    tick_idx = list(range(0, len(all_months), 3))
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([all_months[i] for i in tick_idx], rotation=45, ha="right")
    ax.set_ylabel("Health-Related Posts / Month")
    ax.set_xlabel("Month (UTC)")
    ax.set_title("Monthly Vaccine & Infectious Disease Coverage on Suspilne Telegram Channels")
    ax.legend(title="Region", frameon=True)
    plt.tight_layout()

    out_path = os.path.join(FIG_DIR, "fig1_monthly_volume.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved Figure 1 to {out_path}")


def plot_fig2_related_vs_baseline(df: pl.DataFrame) -> None:
    """Figure 2: Engagement (reactions/1k views) & Raw Mockery Share (Related vs. Baseline)."""
    pdf = df.select([
        "region",
        "analysis_group",
        "reactions_per_1k_views",
        "raw_mockery_share",
        "total_reactions",
    ]).to_pandas()

    pdf["region_label"] = pdf["region"].map(REGION_LABELS)
    pdf["group_label"] = pdf["analysis_group"].map(GROUP_LABELS)
    pdf["raw_mockery_pct"] = pdf["raw_mockery_share"] * 100.0

    region_lbl_order = [REGION_LABELS[r] for r in REGION_ORDER]
    group_lbl_order = [GROUP_LABELS[g] for g in GROUP_ORDER]
    palette = {
        "Vaccine Mention": "#e67e22",
        "Outbreak / Mortality": "#c0392b",
        "Unrelated Baseline": "#7f8c8d",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    sns.boxplot(
        data=pdf,
        x="region_label",
        y="reactions_per_1k_views",
        hue="group_label",
        order=region_lbl_order,
        hue_order=group_lbl_order,
        palette=palette,
        showfliers=False,
        ax=axes[0],
    )
    axes[0].set_title("A. Audience Engagement (Reactions per 1,000 Views)")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Reactions per 1,000 Views (outliers hidden)")
    axes[0].legend(title="Post Category", loc="upper right", fontsize=8.5)

    pdf_rx = pdf[pdf["total_reactions"] >= 5]
    sns.barplot(
        data=pdf_rx,
        x="region_label",
        y="raw_mockery_pct",
        hue="group_label",
        order=region_lbl_order,
        hue_order=group_lbl_order,
        palette=palette,
        errorbar=("ci", 95),
        capsize=0.08,
        ax=axes[1],
    )
    axes[1].set_title("B. Mean Mockery Reaction Share (Posts with ≥ 5 Reactions)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Mockery Share (% of Total Reactions)")
    axes[1].legend(title="Post Category", loc="upper right", fontsize=8.5)

    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "fig2_related_vs_baseline.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved Figure 2 to {out_path}")


def plot_fig3_reaction_composition_by_city(df: pl.DataFrame) -> None:
    """Figure 3: 100% stacked bar chart of reaction composition by city and post category."""
    sub = df.filter(pl.col("total_reactions") >= 5).with_columns(
        raw_other_share=(
            1.0
            - pl.col("raw_positive_share")
            - pl.col("raw_mockery_share")
            - pl.col("raw_anger_neg_share")
            - pl.col("raw_sad_alarm_share")
        ).clip(0.0, 1.0)
    )

    agg = (
        sub.group_by(["analysis_group", "region"])
        .agg(
            Positive=(pl.col("raw_positive_share").mean() * 100),
            Mockery=(pl.col("raw_mockery_share").mean() * 100),
            Anger_Neg=(pl.col("raw_anger_neg_share").mean() * 100),
            Sad_Alarm=(pl.col("raw_sad_alarm_share").mean() * 100),
            Other=(pl.col("raw_other_share").mean() * 100),
            n=pl.len(),
        )
        .to_pandas()
    )

    categories = ["Positive", "Mockery", "Anger_Neg", "Sad_Alarm", "Other"]
    cat_labels = ["Positive", "Mockery", "Anger / Neg", "Sad / Alarm", "Other"]
    colors = ["#2ecc71", "#e67e22", "#e74c3c", "#3498db", "#bdc3c7"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)

    for ax, grp in zip(axes, GROUP_ORDER):
        g_df = agg[agg["analysis_group"] == grp].set_index("region").reindex(REGION_ORDER).fillna(0)
        x_labels = [f"{REGION_LABELS[r]}\n(n={int(g_df.loc[r, 'n'])})" for r in REGION_ORDER]
        bottom = [0.0] * len(REGION_ORDER)

        for col, lbl, color in zip(categories, cat_labels, colors):
            vals = g_df[col].tolist()
            ax.bar(x_labels, vals, bottom=bottom, label=lbl, color=color, width=0.58)
            bottom = [b + v for b, v in zip(bottom, vals)]

        ax.set_title(GROUP_LABELS[grp])
        ax.set_ylim(0, 105)
        ax.tick_params(axis="x", labelsize=9)

    axes[0].set_ylabel("Mean Share of Total Reactions (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02), frameon=True)
    fig.suptitle("Reaction Composition Across Cities by Post Category (Posts with ≥ 5 Reactions)", y=1.08)
    plt.tight_layout()

    out_path = os.path.join(FIG_DIR, "fig3_reaction_composition_by_city.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 3 to {out_path}")


def plot_fig4_event_shift(df: pl.DataFrame) -> None:
    """Figure 4: Reaction distribution shift across biosecurity periods (2024 vs 2025 vs 2026)."""
    health = (
        df.filter((pl.col("analysis_group") != "baseline") & (pl.col("total_reactions") >= 5))
        .with_columns(
            period=pl.when(pl.col("date_utc") < "2025-01-01")
            .then(pl.lit("2024\n(Pre-Surge)"))
            .when(pl.col("date_utc") < "2026-01-01")
            .then(pl.lit("2025\n(Measles Surge)"))
            .otherwise(pl.lit("2026\n(New Calendar)")),
            raw_other_share=(
                1.0
                - pl.col("raw_positive_share")
                - pl.col("raw_mockery_share")
                - pl.col("raw_anger_neg_share")
                - pl.col("raw_sad_alarm_share")
            ).clip(0.0, 1.0),
        )
    )

    period_order = ["2024\n(Pre-Surge)", "2025\n(Measles Surge)", "2026\n(New Calendar)"]
    agg = (
        health.group_by(["analysis_group", "period"])
        .agg(
            Positive=(pl.col("raw_positive_share").mean() * 100),
            Mockery=(pl.col("raw_mockery_share").mean() * 100),
            Anger_Neg=(pl.col("raw_anger_neg_share").mean() * 100),
            Sad_Alarm=(pl.col("raw_sad_alarm_share").mean() * 100),
            Other=(pl.col("raw_other_share").mean() * 100),
            n=pl.len(),
        )
        .to_pandas()
    )

    categories = ["Positive", "Mockery", "Anger_Neg", "Sad_Alarm", "Other"]
    cat_labels = ["Positive", "Mockery", "Anger / Neg", "Sad / Alarm", "Other"]
    colors = ["#2ecc71", "#e67e22", "#e74c3c", "#3498db", "#bdc3c7"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    health_groups = ["vaccine_mention", "outbreak_mortality"]

    for ax, grp in zip(axes, health_groups):
        g_df = agg[agg["analysis_group"] == grp].set_index("period").reindex(period_order).fillna(0)
        x_labels = [f"{p}\n(n={int(g_df.loc[p, 'n'])})" for p in period_order]
        bottom = [0.0] * len(period_order)

        for col, lbl, color in zip(categories, cat_labels, colors):
            vals = g_df[col].tolist()
            ax.bar(x_labels, vals, bottom=bottom, label=lbl, color=color, width=0.55)
            bottom = [b + v for b, v in zip(bottom, vals)]

        ax.set_title(GROUP_LABELS[grp])
        ax.set_ylim(0, 105)
        ax.tick_params(axis="x", labelsize=9.5)

    axes[0].set_ylabel("Mean Share of Total Reactions (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02), frameon=True)
    fig.suptitle("Shift in Reaction Composition Across Biosecurity Milestones (All Regions Combined)", y=1.08)
    plt.tight_layout()

    out_path = os.path.join(FIG_DIR, "fig4_event_shift.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 4 to {out_path}")


def main():
    df = pl.read_parquet(INPUT_PARQUET)
    build_table1(df)
    plot_fig1_monthly_volume(df)
    plot_fig2_related_vs_baseline(df)
    plot_fig3_reaction_composition_by_city(df)
    plot_fig4_event_shift(df)


if __name__ == "__main__":
    main()