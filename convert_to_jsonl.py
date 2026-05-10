#!/usr/bin/env python3
"""
Convert business book MD files to JSONL format for LLM fine-tuning (e.g., Qwen).

Structure of each JSONL entry (ChatML / instruction-following format):
{
  "messages": [
    {"role": "system",    "content": "You are an expert startup and business advisor..."},
    {"role": "user",      "content": "I'm at the **{stage}** stage...\nGive me advice on **{topic}**..."},
    {"role": "assistant", "content": "<direct advice>\n\n**Why this matters:** ...\n\n**Real-world example (2025):** ...\n\n**Avoid:** ..."}
  ],
  "_meta": {
    "advice_id": "advice_scaling_001",
    "source_file": "Blitzscaling.md",
    "category": "Scaling",
    "stage": "Scaling",
    "topic": "blitzscaling_speed",
    "complexity": "advanced",
    "tags": ["speed", "growth", "market_capture"]
  }
}
"""

import json
import re
import sys
from pathlib import Path

# ── CONFIG ──────────────────────────────────────────────────────────────────
DATA_DIR    = Path("data")          # folder containing category subfolders
OUTPUT_FILE = Path("dataset.jsonl")
STATS_FILE  = Path("dataset_stats.json")

SYSTEM_PROMPT = (
    "You are an expert startup and business advisor. "
    "Provide concise, actionable advice grounded in proven frameworks "
    "and real-world examples from leading companies."
)

# ── HELPERS ─────────────────────────────────────────────────────────────────

def clean_md(text: str) -> str:
    """Strip common Markdown syntax and unescape escaped characters."""
    # unescape \# \* \_ \[ \] \- etc.
    text = re.sub(r'\\([#*_\[\]`>\\|\\-])', r'\1', text)
    # remove heading markers
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
    # remove bold/italic markers
    text = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', text)
    text = re.sub(r'_{1,3}([^_]+)_{1,3}', r'\1', text)
    # remove inline code backticks but keep content
    # (we want to keep backtick-wrapped avoid tags as-is)
    # collapse multiple blank lines to one
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def parse_entry(block: str, source_file: str, category: str, counter: int) -> dict | None:
    """
    Parse one advice block (between --- separators) into a JSONL record.
    Expected keys in the block: stage, topic, complexity, tags, plus free-text body.
    """
    # ── extract metadata lines ───────────────────────────────────────────
    meta = {}
    for key in ("stage", "topic", "complexity", "tags"):
        m = re.search(rf'^{key}:\s*(.+)$', block, re.MULTILINE | re.IGNORECASE)
        if m:
            meta[key] = m.group(1).strip()

    if not meta.get("stage") or not meta.get("topic"):
        return None   # skip malformed blocks

    # ── extract body (everything after the metadata lines) ───────────────
    # Remove metadata lines from block
    body = block
    for key in ("stage", "topic", "complexity", "tags"):
        body = re.sub(rf'^{key}:.*\n?', '', body, flags=re.MULTILINE | re.IGNORECASE)

    # Remove separator lines (handles both --- and \--- variants)
    body = re.sub(r'^\\?-{3,}$', '', body, flags=re.MULTILINE)
    body = body.strip()

    if len(body) < 30:
        return None   # too short to be useful

    # ── parse tags ───────────────────────────────────────────────────────
    raw_tags = meta.get("tags", "")
    tags = [t.strip().strip('"\'') for t in re.split(r'[,;]', raw_tags) if t.strip()]

    # ── build user prompt ────────────────────────────────────────────────
    topic_display = meta["topic"].replace("_", " ")
    tags_line = ", ".join(tags) if tags else ""
    complexity = meta.get("complexity", "intermediate")

    user_content = (
        f"I'm at the **{meta['stage']}** stage of building my startup.\n"
        f"Give me actionable advice on **{topic_display}**."
    )
    if tags_line:
        user_content += f"\nRelevant themes: {tags_line}."
    user_content += f"\nComplexity level: {complexity}."

    # ── build assistant response ─────────────────────────────────────────
    assistant_content = body   # already cleaned by caller

    # ── assemble record ──────────────────────────────────────────────────
    advice_id = f"advice_{category.lower().replace(' ', '_').replace('&', 'and')}_{counter:03d}"

    record = {
        "messages": [
            {"role": "system",    "content": SYSTEM_PROMPT},
            {"role": "user",      "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        "_meta": {
            "advice_id":   advice_id,
            "source_file": source_file,
            "category":    category,
            "stage":       meta["stage"],
            "topic":       meta["topic"],
            "complexity":  complexity,
            "tags":        tags,
        },
    }
    return record


def process_md_file(md_path: Path, category: str, counter_start: int) -> list[dict]:
    """Read one MD file and return a list of parsed JSONL records."""
    text = md_path.read_text(encoding="utf-8", errors="replace")

    # Split on separator lines (--- with optional backslash prefix)
    blocks = re.split(r'\n\\?-{3,}\n', text)

    records = []
    local_counter = counter_start
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        cleaned = clean_md(block)
        record = parse_entry(cleaned, md_path.name, category, local_counter)
        if record:
            records.append(record)
            local_counter += 1

    return records


# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    if not DATA_DIR.exists():
        print(f"ERROR: data directory '{DATA_DIR}' not found.")
        sys.exit(1)

    all_records = []
    stats = {}

    # Iterate over each category subfolder
    for category_dir in sorted(DATA_DIR.iterdir()):
        if not category_dir.is_dir():
            continue

        category = category_dir.name
        category_records = []

        for md_file in sorted(category_dir.glob("*.md")):
            counter_start = len(all_records) + len(category_records) + 1
            records = process_md_file(md_file, category, counter_start)
            category_records.extend(records)
            print(f"  [OK] {category}/{md_file.name:40s} -> {len(records):3d} entries")

        all_records.extend(category_records)
        stats[category] = len(category_records)
        print(f"  Subtotal [{category}]: {len(category_records)} entries\n")

    # ── write JSONL ───────────────────────────────────────────────────────
    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for record in all_records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ── write stats ───────────────────────────────────────────────────────
    stats["_total"] = len(all_records)
    with STATS_FILE.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("=" * 60)
    print(f"[DONE] Total entries written : {len(all_records)}")
    print(f"       Output file           : {OUTPUT_FILE}")
    print(f"       Stats file            : {STATS_FILE}")
    print("=" * 60)


if __name__ == "__main__":
    main()
