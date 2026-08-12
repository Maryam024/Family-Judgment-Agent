import json
import os

CHUNKS_PATH = os.path.join("data", "processed", "chunks.json")

if not os.path.exists(CHUNKS_PATH):
    print(f"Not found: {CHUNKS_PATH}. Run python ingest.py first.")
    raise SystemExit(1)

with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)

patched = 0
for c in chunks:
    if "source_type" not in c:
        c["source_type"] = "judgment"
        patched += 1

with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
    json.dump(chunks, f, ensure_ascii=False, indent=2)

print(f"Patched {patched} chunk(s). Total chunks: {len(chunks)}.")
print("All existing chunks now have source_type='judgment'.")
print("Re-run python ingest.py whenever you add new statute or guideline PDFs.")