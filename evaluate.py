import os
import re
import json

from retriever import retrieve, get_corpus_breakdown, CHUNKS_PATH, INDEX_PATH
from judgment_agent import (
    generate_judgment,
    retrieve_relevant_statutes,
    retrieve_writing_guidance,
    MIN_RELEVANCE_SCORE,
    DISCLAIMER,
    INSUFFICIENT_INFO_MESSAGE,
)

PAKISTANI_COURT_KEYWORDS = [
    "supreme court of pakistan", "lahore high court", "islamabad high court",
    "sindh high court", "peshawar high court", "balochistan high court",
    "family court", "district court", "high court", "pakistan", "legislature of pakistan",
]

FOREIGN_KEYWORDS = [
    "supreme court of india", "delhi high court", "bombay high court",
    "house of lords", "supreme court of the united states", "court of appeal",
    "united kingdom", "supreme court of canada", "high court of australia",
]

MARKDOWN_HEADING_PATTERN = re.compile(r"^#{1,4}\s+\d*\.?\s*(introduction|facts|issues|conclusion|findings|discussion|analysis|applicable|precedents|parties)", re.IGNORECASE | re.MULTILINE)

JUDGMENTS_DIR = "data/judgments"
LEGAL_SOURCES_DIR = "data/legal_sources"
GUIDELINES_DIR = "data/writing_guidelines"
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


def test_corpus_size():
    if not os.path.isdir(JUDGMENTS_DIR):
        report("corpus_size", FAIL, f"'{JUDGMENTS_DIR}' does not exist.")
        return
    pdfs = sorted(f for f in os.listdir(JUDGMENTS_DIR) if f.lower().endswith(".pdf"))
    if len(pdfs) == 10:
        report("corpus_size", PASS, f"10 reference judgment PDFs found: {pdfs}")
    else:
        report("corpus_size", FAIL, f"Expected 10 reference judgment PDFs, found {len(pdfs)}: {pdfs}")


def test_source_type_classification(chunks):
    if not chunks:
        report("source_type_classification", SKIP, "No chunks to check.")
        return
    breakdown = get_corpus_breakdown()
    parts = []
    for t, info in breakdown.items():
        parts.append(f"{t}: {info['cases']} source(s), {info['chunks']} chunk(s)")
    missing_type = [c for c in chunks if "source_type" not in c]
    if missing_type:
        report("source_type_classification", FAIL,
               f"{len(missing_type)} chunk(s) missing source_type field.")
    else:
        report("source_type_classification", PASS,
               "All chunks have source_type. Breakdown: " + " | ".join(parts))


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


def test_judgment_retrieval_filtered(chunks):
    if not chunks:
        report("judgment_retrieval_filtered", SKIP, "No chunks available.")
        return
    has_judgments = any(c.get("source_type") == "judgment" for c in chunks)
    if not has_judgments:
        report("judgment_retrieval_filtered", SKIP, "No judgment chunks indexed.")
        return
    try:
        hits = retrieve("khula dissolution of marriage", top_k=5, source_type="judgment")
    except FileNotFoundError as e:
        report("judgment_retrieval_filtered", SKIP, str(e))
        return
    wrong_type = [h for h in hits if h.get("source_type") != "judgment"]
    if wrong_type:
        report("judgment_retrieval_filtered", FAIL,
               f"Non-judgment chunks returned when filtering for judgments: {[h['case_id'] for h in wrong_type]}")
    else:
        report("judgment_retrieval_filtered", PASS,
               f"Filtered retrieval returned only judgment chunks ({len(hits)} result(s)).")


def test_statute_retrieval_filtered(chunks):
    if not chunks:
        report("statute_retrieval_filtered", SKIP, "No chunks available.")
        return
    has_statutes = any(c.get("source_type") == "statute" for c in chunks)
    if not has_statutes:
        report("statute_retrieval_filtered", SKIP,
               "No statute chunks indexed. Add Pakistani legislation PDFs to data/legal_sources/ and re-run ingest.py.")
        return
    try:
        hits = retrieve("dissolution marriage maintenance", top_k=3, source_type="statute")
    except FileNotFoundError as e:
        report("statute_retrieval_filtered", SKIP, str(e))
        return
    wrong_type = [h for h in hits if h.get("source_type") != "statute"]
    if wrong_type:
        report("statute_retrieval_filtered", FAIL,
               f"Non-statute chunks returned when filtering for statutes: {[h['case_id'] for h in wrong_type]}")
    else:
        report("statute_retrieval_filtered", PASS,
               f"Filtered retrieval returned only statute chunks ({len(hits)} result(s)).")


def test_guideline_retrieval_filtered(chunks):
    if not chunks:
        report("guideline_retrieval_filtered", SKIP, "No chunks available.")
        return
    has_guidelines = any(c.get("source_type") == "guideline" for c in chunks)
    if not has_guidelines:
        report("guideline_retrieval_filtered", SKIP,
               "No guideline chunks indexed. Add a writing guideline PDF to data/writing_guidelines/ and re-run ingest.py.")
        return
    try:
        hits = retrieve("Pakistani court judgment writing style", top_k=3, source_type="guideline")
    except FileNotFoundError as e:
        report("guideline_retrieval_filtered", SKIP, str(e))
        return
    wrong_type = [h for h in hits if h.get("source_type") != "guideline"]
    if wrong_type:
        report("guideline_retrieval_filtered", FAIL,
               f"Non-guideline chunks returned when filtering: {[h['case_id'] for h in wrong_type]}")
    else:
        report("guideline_retrieval_filtered", PASS,
               f"Filtered retrieval returned only guideline chunks ({len(hits)} result(s)).")


def test_pakistani_metadata(chunks):
    if not chunks:
        report("pakistani_metadata", SKIP, "No chunks to check.")
        return
    bad = []
    for c in chunks:
        if c.get("source_type") in ("statute", "guideline"):
            continue
        court = (c.get("court") or "").lower()
        if not any(k in court for k in PAKISTANI_COURT_KEYWORDS):
            bad.append(c.get("case_id"))
    if bad:
        report("pakistani_metadata", FAIL,
               f"Non-Pakistani/unclear court field for: {sorted(set(bad))}")
    else:
        report("pakistani_metadata", PASS, "All judgment chunks have Pakistani court metadata.")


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
        report("no_foreign_courts", FAIL,
               f"Foreign court references found in: {sorted(set(flagged))}")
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
        report("insufficient_information_path", PASS,
               "Correctly returns the standard message with no sources.")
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
    found_citation_like = set(re.findall(r"\b[A-Z]{2,5}\s?\d{4}\s?[A-Za-z]+\s?\d+\b", text))
    unrecognized = [c for c in found_citation_like if c not in allowed_citations]

    if unrecognized:
        report("citations_are_grounded", FAIL,
               f"Citation-like text not in retrieved sources: {unrecognized}")
    else:
        report("citations_are_grounded", PASS,
               "All citation-like references match retrieved sources.")


def test_judgment_style(hits):
    if not hits:
        report("judgment_style", SKIP, "No retrieved hits — cannot generate a draft to check style.")
        return

    relevant = [h for h in hits if h["relevance_score"] >= MIN_RELEVANCE_SCORE]
    if not relevant:
        report("judgment_style", SKIP, "No hits above relevance threshold.")
        return

    fake_analysis = {
        "case_summary": "Wife seeks khula on grounds of incompatibility.",
        "key_facts": ["Parties married 2020", "Living separately since 2022"],
        "legal_issues": ["Whether khula should be granted"],
        "relevant_topics": ["Khula"],
        "missing_information": [],
    }

    try:
        result = generate_judgment(
            "Mst. Test Bibi", "Test Husband", "Khula",
            "The petitioner seeks dissolution of marriage on the ground of khula.",
            "Petitioner's statement.", fake_analysis, hits,
        )
    except RuntimeError as e:
        report("judgment_style", SKIP, f"LLM not configured: {e}")
        return
    except Exception as e:
        report("judgment_style", FAIL, f"Generation error: {e}")
        return

    text = result["judgment_text"]
    issues = []

    markdown_headings = MARKDOWN_HEADING_PATTERN.findall(text)
    if markdown_headings:
        issues.append(f"Markdown-style section headings found: {markdown_headings[:3]}")

    numbered_para = re.search(r"^\s*\d+\.", text, re.MULTILINE)
    if not numbered_para:
        issues.append("No numbered paragraphs found (expected Pakistani court style).")

    if issues:
        report("judgment_style", FAIL, "; ".join(issues))
    else:
        report("judgment_style", PASS,
               "Draft uses numbered paragraphs and no markdown headings.")


def test_unseen_case_not_in_retrieval():
    try:
        hits = retrieve("khula dower nikahnama dissolution marriage", top_k=10)
    except FileNotFoundError as e:
        report("unseen_case_not_in_retrieval", SKIP, str(e))
        return
    unseen_ids = {h["case_id"] for h in hits if h["case_id"] == "TEST-UNSEEN-01"}
    if unseen_ids:
        report("unseen_case_not_in_retrieval", FAIL,
               "TEST-UNSEEN-01 appeared in retrieval results.")
    else:
        report("unseen_case_not_in_retrieval", PASS,
               "TEST-UNSEEN-01 is absent from retrieval results.")


def main():
    print("Running evaluation checks...\n")

    chunks = test_corpus_exists()
    test_corpus_size()
    test_source_type_classification(chunks)
    test_unseen_case_isolated()
    test_unseen_case_not_in_retrieval()
    hits = test_retrieval_returns_results()
    test_judgment_retrieval_filtered(chunks)
    test_statute_retrieval_filtered(chunks)
    test_guideline_retrieval_filtered(chunks)
    test_pakistani_metadata(chunks)
    test_no_foreign_courts(chunks)
    test_insufficient_information_path()
    test_citations_are_grounded(hits)
    test_judgment_style(hits)

    print("\nSummary:")
    passed = sum(1 for _, s, _ in results if s == PASS)
    failed = sum(1 for _, s, _ in results if s == FAIL)
    skipped = sum(1 for _, s, _ in results if s == SKIP)
    print(f"  {passed} passed, {failed} failed, {skipped} skipped (of {len(results)})")
    if failed:
        print("\nFailed checks:")
        for name, status, detail in results:
            if status == FAIL:
                print(f"  [FAIL] {name} - {detail}")


if __name__ == "__main__":
    main()