import asyncio
import json
import os
import re
from datetime import datetime, timezone
from dotenv import load_dotenv
from telethon import TelegramClient
from telethon.tl.types import ReactionEmoji

load_dotenv()

API_ID = int(os.environ["TG_API_ID"])
API_HASH = os.environ["TG_API_HASH"]

CHANNELS = {
    "lviv": "suspilnelviv",
    "kyiv": "suspilne_kyiv",
    "kharkiv": "suspilne_kharkiv",
}

START_DATE = datetime(2024, 1, 1, tzinfo=timezone.utc)
BASELINE_STRIDE = 50  # 1 out of every 50 unrelated posts as a control sample

KEYWORD_PATTERNS = [
    r"\bвакцин", r"\bщеплен", r"\bімунізац", r"\bантивакс", r"\bревакцин",
    r"календар.{0,20}щеплен",
    r"\bкір\b", r"\bкору\b", r"\bкором\b", r"\bкпк\b", r"\bкраснух", r"\bпаротит",
    r"\bвпл\b", r"\bпапілом", r"\bполіомієліт", r"\bіпв\b", r"\bбцж\b", r"\bакдп\b",
    r"\bгрип", r"\bковід", r"\bcovid", r"\bкашлюк", r"\bдифтері",
]
COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in KEYWORD_PATTERNS]


def extract_reactions(msg) -> dict[str, int]:
    reactions = {}
    if msg.reactions and msg.reactions.results:
        for r in msg.reactions.results:
            if isinstance(r.reaction, ReactionEmoji):
                key = r.reaction.emoticon
            else:
                key = "custom_or_paid"
            reactions[key] = reactions.get(key, 0) + r.count
    return reactions


def match_keywords(text: str) -> list[str]:
    return [p.pattern for p in COMPILED_PATTERNS if p.search(text)]


async def main():
    os.makedirs("data", exist_ok=True)
    out_path = "data/posts_with_baseline.jsonl"

    async with TelegramClient("biosec_session", API_ID, API_HASH) as client:
        with open(out_path, "w", encoding="utf-8") as f:
            for region, username in CHANNELS.items():
                print(f"\n--- Scraping {region} (@{username}) ---")
                scanned = 0
                matched_count = 0
                baseline_count = 0

                async for msg in client.iter_messages(username):
                    if msg.date < START_DATE:
                        break
                    if not msg.text:
                        continue

                    scanned += 1
                    hits = match_keywords(msg.text)
                    is_related = len(hits) > 0

                    # keep all related posts + every Nth unrelated post
                    if not is_related and (scanned % BASELINE_STRIDE != 0):
                        continue

                    record = {
                        "region": region,
                        "channel": username,
                        "post_id": msg.id,
                        "date_utc": msg.date.isoformat(),
                        "is_related": is_related,
                        "matched_keywords": hits,
                        "views": msg.views or 0,
                        "forwards": msg.forwards or 0,
                        "reactions": extract_reactions(msg),
                        "text": msg.text,
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

                    if is_related:
                        matched_count += 1
                    else:
                        baseline_count += 1

                    if scanned % 2000 == 0:
                        print(
                            f"  [{region}] scanned={scanned} | "
                            f"related={matched_count} | baseline={baseline_count}"
                        )

                print(
                    f"Done {region}: scanned={scanned}, "
                    f"related={matched_count}, baseline={baseline_count}"
                )


if __name__ == "__main__":
    asyncio.run(main())