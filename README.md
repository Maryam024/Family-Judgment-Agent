# Pakistani Family Judgment Writing Agent

An AI-assisted **draft judgment writing tool** for Pakistani family law
(khula, dissolution, maintenance, child custody, guardianship, dower,
dowry, restitution of conjugal rights, etc.), built as an internship
prototype using Retrieval-Augmented Generation (RAG).

> **This tool produces AI-generated DRAFTS for research and internship
> use only. It does NOT produce real, legally binding court judgments,
> and it is not a substitute for a judge or lawyer.**

---

## 1. Project Purpose

Given the facts of a new family-law case, the system:

1. Analyzes the case and identifies the legal issues.
2. Retrieves the most relevant judgments from a local corpus of real
   Pakistani family-law judgments.
3. Passes only those retrieved judgments to an LLM.
4. Generates a structured DRAFT judgment, citing only the retrieved
   Pakistani cases.
5. Shows exactly which cases/sources were used.
6. Lets the user download the draft as a DOCX file.

If the local corpus does not contain enough relevant material, the
system says so explicitly instead of inventing an answer:

> "Insufficient information was found in the available Pakistani
> family-law corpus."

---

## 2. Tech Stack

- Python
- Streamlit (UI)
- PyMuPDF (PDF text extraction)
- sentence-transformers (`BAAI/bge-small-en-v1.5` embeddings)
- FAISS (vector search)
- OpenAI API or Gemini API (configurable)
- python-dotenv
- JSON / local files (no database)
- python-docx (DOCX export)

No Docker, no Postgres, no Qdrant, no multi-agent frameworks, no
authentication system — kept intentionally simple.

---

## 3. Folder Structure

```
family-judgment-agent/
├── app.py               # Streamlit UI
├── ingest.py             # PDF -> text -> chunks -> embeddings -> FAISS
├── retriever.py          # retrieve(query, top_k) over the FAISS index
├── judgment_agent.py      # Stage A: case analysis, Stage B: judgment drafting
├── evaluate.py            # verification tests (corpus, retrieval, grounding)
├── test_unseen_case.py    # end-to-end test: unseen 11th case vs. the 10-case corpus
├── cases.json             # metadata for each corpus judgment PDF
├── requirements.txt
├── .env.example
├── .gitignore
└── data/
    ├── judgments/            # the 10 TRAINING/REFERENCE judgment PDFs (FAM-001..FAM-010)
    ├── unseen_test_case/      # the 11th, UNSEEN judgment (never ingested/indexed)
    │   ├── TEST-UNSEEN-01.pdf
    │   └── test_case.json     # its metadata + source URL
    ├── processed/             # ingest.py writes chunks.json here
    └── index/                  # ingest.py writes faiss.index here
```

---

## 4. The Judgment Corpus (10 training cases + 1 unseen test case)

`data/judgments/` contains 10 real, publicly available Pakistani
family-law judgments (Supreme Court of Pakistan and Sindh High Court),
spanning Khula, Dissolution, Maintenance, Child Maintenance, Dower,
Dowry, and Child Custody / Guardianship. Every entry in `cases.json`
records the official case/petition number and, for FAM-006 to
FAM-010, the exact `source_url` the judgment was fetched from
(caselaw.shc.gov.pk). These 10 PDFs are what `ingest.py` embeds and
indexes, and what the app can cite as precedent.

`data/unseen_test_case/` holds an 11th real Pakistani judgment
(`TEST-UNSEEN-01.pdf`, Amna Jatoi vs Jahanzeb, C.P. No. S-923 of 2025,
Sindh High Court Karachi — source URL recorded in
`data/unseen_test_case/test_case.json`). It is kept in a separate
folder specifically so `ingest.py` never sees it, it is never
embedded, and it can never be retrieved as a precedent. It exists
purely so `test_unseen_case.py` can check whether the 10-judgment
corpus is enough to retrieve relevant precedents and support a draft
judgment for a case the system has never seen. See Section 10.

To grow the corpus further, add more real PDFs to `data/judgments/`
named `FAM-011.pdf`, `FAM-012.pdf`, etc., with a matching entry in
`cases.json`, including a `source_url`.

**Do not fabricate judgments, citations, or metadata.** Only use real
judgments you are legitimately allowed to use, and always record where
each one came from.

---

## 5. Adding Metadata (`cases.json`)

Every PDF needs a matching entry in `cases.json`, keyed by the
filename without `.pdf`:

```json
{
  "FAM-001": {
    "title": "Mst. X vs Y",
    "citation": "PLD 2019 Lahore 100",
    "court": "Lahore High Court",
    "year": 2019,
    "category": "Khula"
  }
}
```

If a PDF has no matching entry, `ingest.py` will still process it but
will use placeholder metadata and print a warning — fill these in with
verified, real information before relying on the output.

---

## 6. Installation

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

---

## 7. Environment Variables

Copy `.env.example` to `.env` and fill in your key:

```bash
cp .env.example .env
```

```env
LLM_PROVIDER=openai            # or "gemini"

OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini

GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-1.5-flash
```

Only the key for your chosen `LLM_PROVIDER` is required.

---

## 8. Running Ingestion

After adding PDFs to `data/judgments/` and filling in `cases.json`:

```bash
python ingest.py
```

This extracts text from each PDF, cleans it, splits it into
overlapping chunks, embeds the chunks with `BAAI/bge-small-en-v1.5`,
and builds a FAISS index. Output goes to:

- `data/processed/chunks.json`
- `data/index/faiss.index`

The script prints how many PDFs were found, how many chunks were
created, and confirms indexing status.

---

## 9. Running the App

```bash
streamlit run app.py
```

Then in the browser:

1. Fill in **Case Information** and click **Analyze Case**.
2. Review the **Case Analysis** and click **Find Relevant Cases**.
3. Review the retrieved Pakistani judgments and click
   **Generate Draft Judgment**.
4. Read the draft, check **Sources Used**, and optionally
   **Download Judgment (DOCX)**.

You can also run each stage from the terminal for debugging:

```bash
python retriever.py        # test retrieval only
python judgment_agent.py   # run the full analyze -> retrieve -> draft demo
python evaluate.py         # run verification checks (corpus, retrieval, grounding)
python test_unseen_case.py # test the unseen 11th case against the 10-case corpus
```

---

## 10. How the RAG Pipeline Works

```
PDF judgments
   -> ingest.py: extract text (PyMuPDF) -> clean -> chunk -> embed -> FAISS index
   -> user enters a new case in the Streamlit app
   -> Stage A (judgment_agent.analyze_case): LLM summarizes facts and
      identifies legal issues (no case law cited yet)
   -> retriever.retrieve(): embeds a query built from the issues/facts,
      searches FAISS, returns top-k Pakistani judgment chunks + metadata
   -> Stage B (judgment_agent.generate_judgment): if enough relevant
      material was retrieved, the LLM drafts a structured judgment
      using ONLY the retrieved Pakistani precedents; otherwise the
      system returns the "insufficient information" message
   -> Streamlit displays the draft, its sources, and offers a DOCX download
```

The LLM is explicitly instructed, at every stage, not to invent case
names, citations, facts, or legal provisions, and to rely only on the
Pakistani material actually retrieved from the local corpus.

---

## 10. Testing on an Unseen 11th Case

`test_unseen_case.py` is the evaluation asked for by the "retrieval
generalizes to a new case" requirement. It:

1. Confirms `TEST-UNSEEN-01.pdf` is present on disk under
   `data/unseen_test_case/` but is absent from `data/judgments/` and
   from `data/processed/chunks.json` (i.e. it was never indexed).
2. Feeds the unseen case's petition-stage facts (not the court's own
   reasoning or outcome) through the normal `analyze_case ->
   retrieve_relevant_cases -> generate_judgment` pipeline.
3. Asserts that every retrieved / cited precedent has a `case_id` in
   `FAM-001`..`FAM-010` and that `TEST-UNSEEN-01` never appears as a
   retrieved or cited source.
4. Prints the retrieved precedents and, if an LLM key is configured,
   the generated draft judgment for manual review.

Run it after `python ingest.py`:

```bash
python test_unseen_case.py
```

If no LLM key is configured, the script still runs the retrieval
checks (Steps 0-2) using local embeddings only, and reports that it is
skipping the LLM-based drafting step (Step 3) rather than failing.

---

## 11. Example Input

```
Petitioner: Mst. Ayesha Bibi
Respondent: Muhammad Farooq
Case Type: Khula

Case Facts:
The petitioner seeks dissolution of marriage on the ground of khula,
stating that she cannot live within the limits prescribed by Allah
with the respondent due to extreme incompatibility. Parties have
been living separately for two years.

Evidence / Additional Information:
Statements of petitioner recorded before the family court.
```

---

## 12. Legal Disclaimer

**AI-GENERATED DRAFT JUDGMENT — FOR RESEARCH AND REVIEW ONLY. THIS
OUTPUT IS NOT A LEGALLY BINDING COURT JUDGMENT.**

This tool is an internship/research prototype. It must not be used as
a substitute for legal advice, a licensed lawyer, or an actual court
judgment. All outputs must be reviewed by a qualified legal
professional before any real-world use.

---

## 13. Limitations

- Quality depends entirely on the quality and coverage of the 50-case
  corpus — a small or narrow corpus will often trigger the
  "insufficient information" fallback.
- Retrieval is based on semantic similarity, not legal reasoning; it
  can occasionally surface less relevant precedents alongside good ones.
- The system does not verify citation accuracy beyond checking that a
  citation was actually retrieved — the retrieved PDFs themselves must
  be accurate and legitimately sourced.
- Character-based chunking is simple by design and does not understand
  legal document structure (headings, paragraph numbers, etc.).
- Not connected to any live legal database — it only knows what is in
  `data/judgments/`.
- No authentication, multi-user support, or production-grade
  infrastructure — this is a prototype, not a deployable legal product.
