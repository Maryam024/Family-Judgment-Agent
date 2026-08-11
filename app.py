"""
Streamlit UI for the Pakistani Family Judgment Writing Agent.

Run:
    streamlit run app.py
"""

import os
import json
from io import BytesIO

import streamlit as st
from docx import Document

from judgment_agent import (
    analyze_case,
    retrieve_relevant_cases,
    generate_judgment,
    LLM_PROVIDER,
    DISCLAIMER,
)

CASE_TYPES = [
    "Khula", "Dissolution", "Maintenance", "Child Maintenance",
    "Child Custody", "Guardianship", "Dower", "Dowry", "Other",
]

CHUNKS_PATH = "data/processed/chunks.json"
JUDGMENTS_DIR = "data/judgments"

st.set_page_config(page_title="Pakistani Family Judgment Writing Agent", layout="wide")


# ---------------------------------------------------------------------
# Corpus stats + docx helper
# ---------------------------------------------------------------------

def get_corpus_stats():
    pdf_count = 0
    if os.path.isdir(JUDGMENTS_DIR):
        pdf_count = len([f for f in os.listdir(JUDGMENTS_DIR) if f.lower().endswith(".pdf")])

    chunk_count = 0
    if os.path.exists(CHUNKS_PATH):
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            chunk_count = len(json.load(f))

    return pdf_count, chunk_count


def build_docx(judgment_text, sources):
    doc = Document()
    doc.add_heading("Draft Judgment (AI-Generated)", level=1)

    for line in judgment_text.split("\n"):
        doc.add_paragraph(line)

    doc.add_heading("Sources Used", level=2)
    if not sources:
        doc.add_paragraph("No sources were used.")
    for s in sources:
        doc.add_paragraph(f"{s['title']} ({s['citation']}) - {s['court']}, {s['year']}")

    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer


# ---------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------

for key in ("analysis", "retrieved", "judgment_result", "case_inputs"):
    if key not in st.session_state:
        st.session_state[key] = None


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------

pdf_count, chunk_count = get_corpus_stats()

st.sidebar.header("Corpus Status")
st.sidebar.metric("Judgments in corpus", pdf_count)
st.sidebar.metric("Indexed chunks", chunk_count)
st.sidebar.write(f"**LLM provider:** {LLM_PROVIDER}")

if pdf_count == 0:
    st.sidebar.warning(f"No PDFs found in '{JUDGMENTS_DIR}/'. Add judgment PDFs there.")
if chunk_count == 0:
    st.sidebar.warning("No indexed chunks found. Run 'python ingest.py' first.")


# ---------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------

st.title("Pakistani Family Judgment Writing Agent")
st.info(DISCLAIMER)

st.header("1. Case Information")

col1, col2 = st.columns(2)
with col1:
    petitioner = st.text_input("Petitioner")
with col2:
    respondent = st.text_input("Respondent")

case_type = st.selectbox("Case Type", CASE_TYPES)
case_facts = st.text_area("Case Facts", height=180)
evidence = st.text_area("Evidence / Additional Information", height=120)

analyze_clicked = st.button("Analyze Case", type="primary")

if analyze_clicked:
    if not petitioner or not respondent or not case_facts.strip():
        st.error("Please fill in Petitioner, Respondent, and Case Facts before analyzing.")
    else:
        try:
            with st.spinner("Analyzing case..."):
                analysis = analyze_case(petitioner, respondent, case_type, case_facts, evidence)
            st.session_state.analysis = analysis
            st.session_state.case_inputs = {
                "petitioner": petitioner, "respondent": respondent,
                "case_type": case_type, "case_facts": case_facts, "evidence": evidence,
            }
            st.session_state.retrieved = None
            st.session_state.judgment_result = None
        except RuntimeError as e:
            st.error(f"LLM configuration error: {e}")
        except Exception as e:
            st.error(f"Case analysis failed: {e}")


# ---------------------------------------------------------------------
# Analysis results + retrieval
# ---------------------------------------------------------------------

if st.session_state.analysis:
    analysis = st.session_state.analysis

    st.header("2. Case Analysis")
    st.subheader("Case Summary")
    st.write(analysis.get("case_summary", ""))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Key Facts")
        for item in analysis.get("key_facts", []):
            st.markdown(f"- {item}")
    with col2:
        st.subheader("Legal Issues")
        for item in analysis.get("legal_issues", []):
            st.markdown(f"- {item}")

    missing = analysis.get("missing_information", [])
    if missing:
        st.subheader("Missing Information")
        for item in missing:
            st.markdown(f"- {item}")

    find_clicked = st.button("Find Relevant Cases", type="primary")

    if find_clicked:
        try:
            with st.spinner("Searching Pakistani family-law corpus..."):
                retrieved = retrieve_relevant_cases(
                    analysis, st.session_state.case_inputs["case_facts"]
                )
            st.session_state.retrieved = retrieved
            st.session_state.judgment_result = None
            if not retrieved:
                st.warning("No relevant cases were found in the corpus for this query.")
        except FileNotFoundError as e:
            st.error(f"Corpus not ready: {e}")
        except Exception as e:
            st.error(f"Retrieval failed: {e}")


# ---------------------------------------------------------------------
# Retrieved cases + judgment generation
# ---------------------------------------------------------------------

if st.session_state.retrieved:
    st.header("3. Relevant Pakistani Judgments")

    for hit in st.session_state.retrieved:
        with st.expander(f"{hit['title']}  ·  score {hit['relevance_score']}"):
            st.write(f"**Citation:** {hit['citation']}")
            st.write(f"**Court:** {hit['court']}")
            st.write(f"**Year:** {hit['year']}")
            st.write(f"**Category:** {hit['category']}")
            st.write(f"**Relevance Score:** {hit['relevance_score']}")
            st.write(f"**Excerpt:** {hit['excerpt']}")

    generate_clicked = st.button("Generate Draft Judgment", type="primary")

    if generate_clicked:
        try:
            inputs = st.session_state.case_inputs
            with st.spinner("Drafting judgment..."):
                result = generate_judgment(
                    inputs["petitioner"], inputs["respondent"], inputs["case_type"],
                    inputs["case_facts"], inputs["evidence"],
                    st.session_state.analysis, st.session_state.retrieved,
                )
            st.session_state.judgment_result = result
        except RuntimeError as e:
            st.error(f"LLM configuration error: {e}")
        except Exception as e:
            st.error(f"Judgment generation failed: {e}")


# ---------------------------------------------------------------------
# Draft judgment + sources + download
# ---------------------------------------------------------------------

if st.session_state.judgment_result:
    result = st.session_state.judgment_result

    st.header("4. Draft Judgment")
    st.text_area("Generated Draft", value=result["judgment_text"], height=500, disabled=True)

    st.subheader("Sources Used")
    if not result["sources"]:
        st.write("No sources were used (insufficient information in the corpus).")
    else:
        for s in result["sources"]:
            st.markdown(f"- **{s['title']}** ({s['citation']}) — {s['court']}, {s['year']}")

    docx_buffer = build_docx(result["judgment_text"], result["sources"])
    st.download_button(
        "Download Judgment (DOCX)",
        data=docx_buffer,
        file_name="draft_judgment.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )
