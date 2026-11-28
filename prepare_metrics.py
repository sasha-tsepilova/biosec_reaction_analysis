import json
import polars as pl
import os

INPUT_PATH = "data/posts_classified.jsonl"
OUTPUT_PARQUET = "data/posts_clean.parquet"

# raw maps identical across all posts for fair baseline comparison
RAW_EMOJI_MAP = {
    "raw_positive": {
        "👍", "❤", "❤️", "🔥", "❤️‍🔥", "❤\u200d🔥", "👏", "🥰", "😍",
        "🤗", "🤝", "🙏", "👌", "🎉", "🏆", "🫡", "🕊", "💋", "😁",
    },
    "raw_mockery": {
        "🤡", "🤣", "🤮", "💩", "🖕", "🤪", "🥱", "🥴",
    },
    "raw_anger_neg": {
        "👎", "🤬", "😡", "🤨",
    },
    "raw_sad_alarm": {
        "😢", "😭", "😱", "😨", "🤯", "💔",
    },
}
RAW_TO_GROUP = {e: grp for grp, emojis in RAW_EMOJI_MAP.items() for e in emojis}

# conditional maps applied only to health posts, as emojis caan mean different depending on post context
FRAME_EMOJI_MAPS = {
    "vaccine_mention": {
        "pro_support": {
            "👍", "❤", "❤️", "🔥", "❤️‍🔥", "❤\u200d🔥", "👏", "🥰", "😍",
            "🤗", "🤝", "🙏", "👌", "🎉", "🏆", "🫡", "🕊", "💋", 
        },
        "resistance_skepticism": {
            "🤡", "👎", "🤬", "😡", "🤮", "💩", "🖕", "🤣", "🤨", "🤪", "🥱", "🥴", "😁"
        },
        "concern_anxiety": {
            "😢", "😭", "😱", "😨", "🤯", "💔",
        },
    },
    "outbreak_mortality": {
        "alarm_empathy": {
            "😢", "😭", "😱", "😨", "🤯", "💔", "👎", "🤬", "😡", "🙏",
        },
        "threat_dismissal": {
            "🤡", "🤣", "🤮", "💩", "🖕", "🤪", "🥱", "🥴", "😁",  "🤨", "🔥", "❤️‍🔥", "❤\u200d🔥",
        },
        "awareness_ack": {
            "👍", "❤", "❤️", "👏", "🤝", "👌", "🫡",
        },
    },
}


FRAME_TO_GROUP = {
    frame: {e: cat for cat, emojis in mapping.items() for e in emojis}
    for frame, mapping in FRAME_EMOJI_MAPS.items()
}


def main():
    rows = []

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["frame"] in {"irrelevant", "parse_error"}:
                continue

            if r["frame"] in {"vaccine_policy", "mixed"}:
                analysis_group = "vaccine_mention"
            elif r["frame"] == "outbreak_mortality":
                analysis_group = "outbreak_mortality"
            else:
                analysis_group = "baseline"

            raw_counts = {
                "raw_positive": 0,
                "raw_mockery": 0,
                "raw_anger_neg": 0,
                "raw_sad_alarm": 0,
                "raw_other": 0,
            }
            cond_counts = {
                "pro_support": 0,
                "resistance_skepticism": 0,
                "concern_anxiety": 0,
                "alarm_empathy": 0,
                "threat_dismissal": 0,
                "awareness_ack": 0,
            }
            cond_lookup = FRAME_TO_GROUP.get(analysis_group)

            for emoji, cnt in r.get("reactions", {}).items():
                raw_grp = RAW_TO_GROUP.get(emoji, "raw_other")
                raw_counts[raw_grp] += cnt

                if cond_lookup is not None:
                    cond_grp = cond_lookup.get(emoji)
                    if cond_grp is not None:
                        cond_counts[cond_grp] += cnt

            total_rx = sum(raw_counts.values())
            raw_views = r.get("views") or 0
            views_safe = max(raw_views, 1)
            forwards = r.get("forwards") or 0

            def share(val: int) -> float | None:
                return (val / total_rx) if total_rx > 0 else None

            def cond_share(val: int, target_group: str) -> float | None:
                if analysis_group != target_group or total_rx == 0:
                    return None
                return val / total_rx

            rows.append({
                "region": r["region"],
                "post_id": r["post_id"],
                "date_utc": r["date_utc"],
                "year_month": r["date_utc"][:7],
                "year_quarter": f"{r['date_utc'][:4]}-Q{(int(r['date_utc'][5:7]) - 1) // 3 + 1}",
                "frame": r["frame"],
                "analysis_group": analysis_group,
                "views": raw_views,
                "forwards": forwards,
                "total_reactions": total_rx,
                "reactions_per_1k_views": (total_rx / views_safe) * 1000.0,
                "forwards_per_1k_views": (forwards / views_safe) * 1000.0,
                "raw_positive_share": share(raw_counts["raw_positive"]),
                "raw_mockery_share": share(raw_counts["raw_mockery"]),
                "raw_anger_neg_share": share(raw_counts["raw_anger_neg"]),
                "raw_sad_alarm_share": share(raw_counts["raw_sad_alarm"]),
                "vac_pro_support_share": cond_share(cond_counts["pro_support"], "vaccine_mention"),
                "vac_resistance_share": cond_share(cond_counts["resistance_skepticism"], "vaccine_mention"),
                "vac_concern_share": cond_share(cond_counts["concern_anxiety"], "vaccine_mention"),
                "outbreak_alarm_share": cond_share(cond_counts["alarm_empathy"], "outbreak_mortality"),
                "outbreak_dismissal_share": cond_share(cond_counts["threat_dismissal"], "outbreak_mortality"),
                "outbreak_ack_share": cond_share(cond_counts["awareness_ack"], "outbreak_mortality"),
                "text": r["text"],
            })

    df = pl.DataFrame(rows).unique(subset=["region", "post_id"])
    df.write_parquet(OUTPUT_PARQUET)
    print(f"Saved {df.height} clean posts to {OUTPUT_PARQUET}\n")

    with pl.Config(tbl_cols=-1, tbl_rows=30, tbl_width_chars=150):
        print("=== 1. APPLES-TO-APPLES RAW COMPARISON (HEALTH vs BASELINE) ===")
        raw_summary = (
            df.group_by(["region", "analysis_group"])
            .agg(
                n_posts=pl.len(),
                med_views=pl.col("views").median().round(0),
                med_rx_1k=pl.col("reactions_per_1k_views").median().round(2),
                mean_pos_pct=(pl.col("raw_positive_share").mean() * 100).round(1),
                mean_mock_pct=(pl.col("raw_mockery_share").mean() * 100).round(1),
                mean_anger_pct=(pl.col("raw_anger_neg_share").mean() * 100).round(1),
                mean_sad_pct=(pl.col("raw_sad_alarm_share").mean() * 100).round(1),
            )
            .sort(["region", "analysis_group"])
        )
        print(raw_summary)

        print("\n=== 2. FRAME-CONDITIONAL INTERPRETATION (HEALTH POSTS ONLY) ===")
        vac_summary = (
            df.filter(pl.col("analysis_group") == "vaccine_mention")
            .group_by("region")
            .agg(
                n=pl.len(),
                pro_support_pct=(pl.col("vac_pro_support_share").mean() * 100).round(1),
                resistance_pct=(pl.col("vac_resistance_share").mean() * 100).round(1),
                concern_pct=(pl.col("vac_concern_share").mean() * 100).round(1),
            )
            .sort("region")
        )
        print("-- Vaccine Mention Posts --")
        print(vac_summary)

        outbreak_summary = (
            df.filter(pl.col("analysis_group") == "outbreak_mortality")
            .group_by("region")
            .agg(
                n=pl.len(),
                alarm_empathy_pct=(pl.col("outbreak_alarm_share").mean() * 100).round(1),
                threat_dismissal_pct=(pl.col("outbreak_dismissal_share").mean() * 100).round(1),
                awareness_ack_pct=(pl.col("outbreak_ack_share").mean() * 100).round(1),
            )
            .sort("region")
        )
        print("\n-- Outbreak / Mortality Posts --")
        print(outbreak_summary)

    os.makedirs("outputs/tables", exist_ok=True)
    raw_summary.write_csv("outputs/tables/summary_raw_by_region.csv")
    vac_summary.write_csv("outputs/tables/summary_vaccine_conditional.csv")
    outbreak_summary.write_csv("outputs/tables/summary_outbreak_conditional.csv")
    print("\nSaved summary CSVs to outputs/tables/")


if __name__ == "__main__":
    main()
    