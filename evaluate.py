import os
import re
import json

from retriever import retrieve, CHUNKS_PATH, INDEX_PATH
from judgment_agent import generate_judgment, MIN_RELEVANCE_SCORE, DISCLAIMER, INSUFFICIENT_INFO_MESSAGE

PAKISTANI_COURT_KEYWORDS = [
    "supreme court of pakistan", "lahore high court", "islamabad high court",
    "sindh high court", "peshawar high court", "balochistan high court",
    "family court", "district court", "high court", "pakistan",
]

FOREIGN_KEYWORDS = [
    "supreme court of india", "delhi high court", "bombay high court",
    "house of lords", "supreme court of the united states", "court of appeal",
    "united kingdom", "supreme court of canada", "high court of australia",
]

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"

results = []


def report(name, status, detail=""):
    results.append((name, status, detail))
    line = f"[{status}] {name}"
    if detail:
        line += f" - {detail}"
    print(line)


def load_chunks():
    if not os.path.exists(CHUNKS_PATH):
        return None
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def test_corpus_exists():
    chunks = load_chunks()
    if chunks is None or not os.path.exists(INDEX_PATH):
        report("corpus_exists", FAIL, "Run 'python ingest.py' first.")
        return None
    if len(chunks) == 0:
        report("corpus_exists", FAIL, "chunks.json is empty.")
        return None
    report("corpus_exists", PASS, f"{len(chunks)} chunk(s) found.")
    return chunks

def test_retrieval_returns_results():
    try:
        hits = retrieve("khula maintenance child custody dissolution of marriage", top_k=5)
    except FileNotFoundError as e:
        report("retrieval_returns_results", SKIP, str(e))
        return None

    if not hits:
        report("retrieval_returns_results", FAIL, "No results returned for a broad query.")
        return None

    report("retrieval_returns_results", PASS, f"{len(hits)} result(s) returned.")
    return hits


def test_pakistani_metadata(chunks):
    if not chunks:
        report("pakistani_metadata", SKIP, "No chunks to check.")
        return

    bad = []
    for c in chunks:
        court = (c.get("court") or "").lower()
        if not any(k in court for k in PAKISTANI_COURT_KEYWORDS):
            bad.append(c.get("case_id"))

    if bad:
        report("pakistani_metadata", FAIL, f"Non-Pakistani/unclear court field for: {sorted(set(bad))}")
    else:
        report("pakistani_metadata", PASS, "All chunks have Pakistani court metadata.")

def test_no_foreign_courts(chunks):
    if not chunks:
        report("no_foreign_courts", SKIP, "No chunks to check.")
        return

    flagged = []
    for c in chunks:
        court = (c.get("court") or "").lower()
        if any(k in court for k in FOREIGN_KEYWORDS):
            flagged.append(c.get("case_id"))

    if flagged:
        report("no_foreign_courts", FAIL, f"Foreign court references found in: {sorted(set(flagged))}")
    else:
        report("no_foreign_courts", PASS, "No foreign court references found.")


def test_insufficient_information_path():
    fake_analysis = {
        "case_summary": "test", "key_facts": [], "legal_issues": [],
        "relevant_topics": [], "missing_information": [],
    }
    result = generate_judgment(
        "Test Petitioner", "Test Respondent", "Other",
        "Irrelevant test facts.", "", fake_analysis, retrieved_chunks=[],
    )

    ok = (
        DISCLAIMER in result["judgment_text"]
        and INSUFFICIENT_INFO_MESSAGE in result["judgment_text"]
        and result["sources"] == []
    )
    if ok:
        report("insufficient_information_path", PASS, "Correctly returns the standard message with no sources.")
    else:
        report("insufficient_information_path", FAIL, f"Unexpected output: {result}")

def test_citations_are_grounded(hits):
    if not hits:
        report("citations_are_grounded", SKIP, "No retrieved hits to test generation against.")
        return

    relevant = [h for h in hits if h["relevance_score"] >= MIN_RELEVANCE_SCORE]
    if not relevant:
        report("citations_are_grounded", SKIP, "No hits above relevance threshold.")
        return

    fake_analysis = {
        "case_summary": "Test case summary.", "key_facts": ["fact"],
        "legal_issues": ["issue"], "relevant_topics": [], "missing_information": [],
    }

    try:
        result = generate_judgment(
            "Test Petitioner", "Test Respondent", "Other",
            "Test case facts for grounding check.", "", fake_analysis, hits,
        )
    except RuntimeError as e:
        report("citations_are_grounded", SKIP, f"LLM not configured: {e}")
        return
    except Exception as e:
        report("citations_are_grounded", FAIL, f"Generation error: {e}")
        return

    allowed_citations = {s["citation"] for s in result["sources"]}
    text = result["judgment_text"]

    # crude check: look for citation-shaped tokens like "PLD 2019 Lahore 100"
    found_citation_like = set(re.findall(r"\b[A-Z]{2,5}\s?\d{4}\s?[A-Za-z]+\s?\d+\b", text))

    unrecognized = [c for c in found_citation_like if c not in allowed_citations]

    if unrecognized:
        report("citations_are_grounded", FAIL, f"Citation-like text not in retrieved sources: {unrecognized}")
    else:
        report("citations_are_grounded", PASS, "All citation-like references match retrieved sources.")

def main():
    print("Running evaluation checks...\n")

    chunks = test_corpus_exists()
    hits = test_retrieval_returns_results()
    test_pakistani_metadata(chunks)
    test_no_foreign_courts(chunks)
    test_insufficient_information_path()
    test_citations_are_grounded(hits)

    print("\nSummary:")
    passed = sum(1 for _, s, _ in results if s == PASS)
    failed = sum(1 for _, s, _ in results if s == FAIL)
    skipped = sum(1 for _, s, _ in results if s == SKIP)
    print(f"  {passed} passed, {failed} failed, {skipped} skipped (of {len(results)})")


if __name__ == "__main__":
    main()
