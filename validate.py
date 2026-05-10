"""
validate.py — Validate the generated dataset.jsonl for correctness.
"""
import json
from pathlib import Path

JSONL_FILE = Path("dataset.jsonl")

with open(JSONL_FILE, encoding="utf-8") as f:
    lines = f.readlines()

print(f"Total lines: {len(lines)}")

errors = 0
for i, line in enumerate(lines, 1):
    try:
        obj = json.loads(line)

        # Check required keys
        assert "messages" in obj, "Missing 'messages' key"
        assert "_meta" in obj, "Missing '_meta' key"

        msgs = obj["messages"]
        assert len(msgs) == 3, f"Expected 3 messages, got {len(msgs)}"
        assert msgs[0]["role"] == "system",    "First message must be 'system'"
        assert msgs[1]["role"] == "user",      "Second message must be 'user'"
        assert msgs[2]["role"] == "assistant", "Third message must be 'assistant'"

        # Check content is non-empty
        for m in msgs:
            assert m["content"].strip(), f"Empty content in role '{m['role']}'"

    except Exception as e:
        print(f"  [ERROR] Line {i}: {e}")
        errors += 1

if errors == 0:
    print(f"[PASS] All {len(lines)} entries are valid!")
else:
    print(f"[FAIL] {errors} errors found out of {len(lines)} entries.")

# ── Sample preview ────────────────────────────────────────────────────────
print("\n--- Sample Entry (Line 1) ---")
sample = json.loads(lines[0])
for msg in sample["messages"]:
    print(f"\n[{msg['role'].upper()}]\n{msg['content'][:300]}{'...' if len(msg['content']) > 300 else ''}")
print(f"\n[META] {json.dumps(sample['_meta'], indent=2)}")
