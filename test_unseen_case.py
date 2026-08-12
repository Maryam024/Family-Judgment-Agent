import os
import json

from judgment_agent import (
    analyze_case,
    retrieve_relevant_cases,
    retrieve_relevant_statutes,
    retrieve_writing_guidance,
    generate_judgment,
)

UNSEEN_DIR = "data/unseen_test_case"
UNSEEN_PDF = os.path.join(UNSEEN_DIR, "TEST-UNSEEN-01.pdf")
UNSEEN_META = os.path.join(UNSEEN_DIR, "test_case.json")
JUDGMENTS_DIR = "data/judgments"

CASE_INPUTS = {
    "petitioner": "Amna Jatoi",
    "respondent": "Jahanzeb",
    "case_type": "Khula",
    "case_facts": (
        "The petitioner (wife) sought dissolution of her marriage on the ground of "
        "Khula. The Family Court decreed dissolution of marriage on the ground of "
        "Khula, but made the decree subject to the petitioner paying back a dower "
        "amount of 30 tolas of gold that was recorded in the Nikahnama as having "
        "already been received by her at the time of marriage. On appeal, the "
        "Additional District Judge maintained the Family Court's judgment and "
        "decree in full. The petitioner (wife) has now challenged both concurrent "
        "findings, arguing that it was wrongly held that she must return the dower "
        "amount when there is no independent proof that the respondent ever "
        "actually paid it. The respondent (husband) maintains that the Nikahnama "
        "was signed by the petitioner and records the dower as already paid, and "
        "that a witness to the Nikah supported this entry, while the petitioner "
        "never claimed at trial that the Nikahnama entries were incorrect or that "
        "she had signed blank pages."
    ),
    "evidence": (
        "Nikahnama recording dower of 30 tolas of gold and a marginal entry that "
        "it was received; testimony of a witness to the Nikah supporting the "
        "Nikahnama entry; no evidence led by the petitioner disputing the accuracy "
        "of the Nikahnama."
    ),
}


def check_unseen_case_is_isolated():
    print("STEP 0: Verifying the unseen case is isolated from the training corpus\n")

    assert os.path.exists(UNSEEN_PDF), f"Missing unseen test PDF at {UNSEEN_PDF}"
    assert os.path.exists(UNSEEN_META), f"Missing unseen test metadata at {UNSEEN_META}"

    judgments_files = set(os.listdir(JUDGMENTS_DIR)) if os.path.isdir(JUDGMENTS_DIR) else set()
    assert "TEST-UNSEEN-01.pdf" not in judgments_files, (
        "The unseen test PDF must NOT be present in data/judgments/."
    )

    chunks_path = os.path.join("data", "processed", "chunks.json")
    if os.path.exists(chunks_path):
        with open(chunks_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        indexed_ids = {c.get("case_id") for c in chunks}
        assert "TEST-UNSEEN-01" not in indexed_ids, (
            "The unseen test case must never appear in the indexed chunks."
        )
        judgment_ids = {c.get("case_id") for c in chunks if c.get("source_type") == "judgment"}
        statute_ids = {c.get("case_id") for c in chunks if c.get("source_type") == "statute"}
        guideline_ids = {c.get("case_id") for c in chunks if c.get("source_type") == "guideline"}
        print(f"  Indexed judgment case IDs: {sorted(judgment_ids)}")
        print(f"  Indexed statute IDs: {sorted(statute_ids)}")
        print(f"  Indexed guideline IDs: {sorted(guideline_ids)}")
        print(f"  'TEST-UNSEEN-01' is NOT among them.")
    else:
        print("  Note: data/processed/chunks.json not found yet. Run 'python ingest.py' first.")

    with open(UNSEEN_META, "r", encoding="utf-8") as f:
        meta = json.load(f)["TEST-UNSEEN-01"]
    print(f"  Unseen case: {meta['title']} ({meta['citation']})")
    print(f"  Source: {meta['source_url']}")
    print("  PASS: unseen case is present on disk but excluded from the corpus.\n")


def main():
    check_unseen_case_is_isolated()

    print("STEP 1: Analyzing the unseen case\n")
    try:
        analysis = analyze_case(
            CASE_INPUTS["petitioner"], CASE_INPUTS["respondent"], CASE_INPUTS["case_type"],
            CASE_INPUTS["case_facts"], CASE_INPUTS["evidence"],
        )
        print(json.dumps(analysis, indent=2))
    except RuntimeError as e:
        print(f"  LLM not configured ({e}); using case facts directly as the retrieval query.")
        analysis = {
            "case_summary": "", "key_facts": [],
            "legal_issues": [], "relevant_topics": [CASE_INPUTS["case_type"]],
            "missing_information": [],
        }

    print("\nSTEP 2: Retrieving relevant Pakistani precedents from the 10-judgment corpus\n")
    hits = retrieve_relevant_cases(analysis, CASE_INPUTS["case_facts"])
    if not hits:
        print("  No hits retrieved. Has 'python ingest.py' been run with the 10 corpus PDFs?")
        return

    for h in hits:
        print(f"  [{h['relevance_score']}] [{h['source_type']}] {h['case_id']} - {h['title']} ({h['citation']})")

    retrieved_case_ids = {h["case_id"] for h in hits}
    assert "TEST-UNSEEN-01" not in retrieved_case_ids, (
        "The unseen test case must never be retrievable as a precedent."
    )
    corpus_case_ids = {f"FAM-{i:03d}" for i in range(1, 11)}
    unexpected = retrieved_case_ids - corpus_case_ids
    if unexpected:
        print(f"\n  WARNING: retrieved case_id(s) outside the expected FAM-001..FAM-010 corpus: {unexpected}")
    else:
        print("\n  PASS: all retrieved precedents come from the FAM-001..FAM-010 corpus.")

    print("\nSTEP 2b: Retrieving relevant statutes\n")
    statute_chunks = retrieve_relevant_statutes(analysis, CASE_INPUTS["case_facts"])
    if statute_chunks:
        for h in statute_chunks:
            print(f"  [{h['relevance_score']}] [STATUTE] {h['case_id']} - {h['title']}")
    else:
        print("  No statute chunks indexed (add PDFs to data/legal_sources/ and re-run ingest.py).")

    print("\nSTEP 2c: Retrieving writing style guidance\n")
    guideline_chunks = retrieve_writing_guidance(CASE_INPUTS["case_type"])
    if guideline_chunks:
        for h in guideline_chunks:
            print(f"  [{h['relevance_score']}] [GUIDELINE] {h['case_id']} - {h['title']}")
    else:
        print("  No guideline chunks indexed (agent will use built-in Pakistani court style rules).")

    print("\nSTEP 3: Generating a draft judgment for the unseen case\n")
    try:
        result = generate_judgment(
            CASE_INPUTS["petitioner"], CASE_INPUTS["respondent"], CASE_INPUTS["case_type"],
            CASE_INPUTS["case_facts"], CASE_INPUTS["evidence"], analysis, hits,
            statute_chunks=statute_chunks,
            guideline_chunks=guideline_chunks,
        )
    except RuntimeError as e:
        print(f"  LLM not configured, skipping generation step: {e}")
        return

    print(result["judgment_text"])

    print("\nPRECEDENTS CITED IN THE DRAFT:")
    source_ids = set()
    for s in result["sources"]:
        source_ids.add(s["case_id"])
        print(f"  - {s['case_id']}: {s['title']} ({s['citation']}) - {s['court']}, {s['year']}")

    if result.get("statute_sources"):
        print("\nSTATUTES REFERENCED:")
        for s in result["statute_sources"]:
            print(f"  - {s['case_id']}: {s['title']} ({s['citation']})")

    if result.get("warnings"):
        print("\nWARNINGS:")
        for w in result["warnings"]:
            print(f"  ! {w}")

    assert "TEST-UNSEEN-01" not in source_ids, (
        "The unseen test case must never appear as a cited source."
    )
    print("\nPASS: the draft judgment for the unseen case cites only corpus precedents, "
          "never the unseen case itself.")


if __name__ == "__main__":
    main()