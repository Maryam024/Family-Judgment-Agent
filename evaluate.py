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

JUDGMENTS_DIR = "data/judgments"
UNSEEN_DIR = "data/unseen_test_case"
UNSEEN_PDF_NAME = "TEST-UNSEEN-01.pdf"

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


# ---------------------------------------------------------------------
# Test 1b: corpus has exactly the 10 training/reference judgments
# ---------------------------------------------------------------------

def test_corpus_size():
    if not os.path.isdir(JUDGMENTS_DIR):
        report("corpus_size", FAIL, f"'{JUDGMENTS_DIR}' does not exist.")
        return

    pdfs = sorted(f for f in os.listdir(JUDGMENTS_DIR) if f.lower().endswith(".pdf"))
    if len(pdfs) == 10:
        report("corpus_size", PASS, f"10 training/reference PDFs found: {pdfs}")
    else:
        report("corpus_size", FAIL, f"Expected 10 training/reference PDFs, found {len(pdfs)}: {pdfs}")


# ---------------------------------------------------------------------
# Test 1c: the unseen 11th case is present but excluded from the corpus
# ---------------------------------------------------------------------

def test_unseen_case_isolated():
    unseen_pdf_path = os.path.join(UNSEEN_DIR, UNSEEN_PDF_NAME)
    if not os.path.exists(unseen_pdf_path):
        report("unseen_case_isolated", FAIL, f"Unseen test PDF not found at '{unseen_pdf_path}'.")
        return

    if os.path.isdir(JUDGMENTS_DIR) and UNSEEN_PDF_NAME in os.listdir(JUDGMENTS_DIR):
        report("unseen_case_isolated", FAIL,
               f"'{UNSEEN_PDF_NAME}' must NOT be present in '{JUDGMENTS_DIR}'.")
        return

    chunks = load_chunks()
    if chunks:
        indexed_ids = {c.get("case_id") for c in chunks}
        if "TEST-UNSEEN-01" in indexed_ids:
            report("unseen_case_isolated", FAIL, "Unseen case was found in the indexed chunks.")
            return

    report("unseen_case_isolated", PASS,
           "Unseen 11th case exists on disk but is absent from data/judgments/ and chunks.json.")


# ---------------------------------------------------------------------
# Test 2: retrieval returns results
# ---------------------------------------------------------------------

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


# ---------------------------------------------------------------------
# Test 3: retrieved / indexed cases carry Pakistani metadata
# ---------------------------------------------------------------------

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


# ---------------------------------------------------------------------
# Test 4: no foreign jurisdictions present in the corpus
# ---------------------------------------------------------------------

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


# ---------------------------------------------------------------------
# Test 5: insufficient-information path is safe (no invented content)
# ---------------------------------------------------------------------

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


# ---------------------------------------------------------------------
# Test 6: citations in a generated draft only come from retrieved sources
# ---------------------------------------------------------------------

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


# ---------------------------------------------------------------------
# Run all
# ---------------------------------------------------------------------

def main():
    print("Running evaluation checks...\n")

    chunks = test_corpus_exists()
    test_corpus_size()
    test_unseen_case_isolated()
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
