import os
import json
from io import BytesIO

import streamlit as st
from docx import Document

from judgment_agent import (
    analyze_case,
    retrieve_relevant_cases,
    retrieve_relevant_statutes,
    retrieve_writing_guidance,
    generate_judgment,
    LLM_PROVIDER,
    DISCLAIMER,
)
from retriever import get_corpus_breakdown

CASE_TYPES = [
    "Khula", "Dissolution", "Maintenance", "Child Maintenance",
    "Child Custody", "Guardianship", "Dower", "Dowry", "Other",
]

CHUNKS_PATH = "data/processed/chunks.json"
JUDGMENTS_DIR = "data/judgments"
LEGAL_SOURCES_DIR = "data/legal_sources"
GUIDELINES_DIR = "data/writing_guidelines"

st.set_page_config(page_title="Pakistani Family Judgment Writing Agent", layout="wide")


def get_dir_pdf_count(directory):
    if not os.path.isdir(directory):
        return 0
    return len([f for f in os.listdir(directory) if f.lower().endswith(".pdf")])


def build_docx(judgment_text, sources, statute_sources, warnings):
    doc = Document()
    doc.add_heading("Draft Judgment (AI-Generated)", level=1)
    for line in judgment_text.split("\n"):
        doc.add_paragraph(line)
    doc.add_heading("Precedents Used", level=2)
    if not sources:
        doc.add_paragraph("No precedents were used.")
    for s in sources:
        doc.add_paragraph(f"{s['title']} ({s['citation']}) - {s['court']}, {s['year']}")
    if statute_sources:
        doc.add_heading("Statutes Referenced", level=2)
        for s in statute_sources:
            doc.add_paragraph(f"{s['title']} ({s['citation']})")
    if warnings:
        doc.add_heading("Warnings / Limitations", level=2)
        for w in warnings:
            doc.add_paragraph(w)
    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer


for key in ("analysis", "retrieved", "statute_chunks", "guideline_chunks", "judgment_result", "case_inputs"):
    if key not in st.session_state:
        st.session_state[key] = None


breakdown = get_corpus_breakdown()
judgment_pdfs = get_dir_pdf_count(JUDGMENTS_DIR)
statute_pdfs = get_dir_pdf_count(LEGAL_SOURCES_DIR)
guideline_pdfs = get_dir_pdf_count(GUIDELINES_DIR)

st.sidebar.header("Corpus & Reference Status")

st.sidebar.subheader("Judgments (Precedents)")
st.sidebar.metric("PDFs in data/judgments/", judgment_pdfs)
j_info = breakdown.get("judgment", {})
st.sidebar.metric("Indexed judgment chunks", j_info.get("chunks", 0))
st.sidebar.metric("Distinct cases indexed", j_info.get("cases", 0))

st.sidebar.subheader("Statutes")
st.sidebar.metric("PDFs in data/legal_sources/", statute_pdfs)
s_info = breakdown.get("statute", {})
st.sidebar.metric("Indexed statute chunks", s_info.get("chunks", 0))
if statute_pdfs == 0:
    st.sidebar.info("No statute PDFs found. Add Pakistani legislation PDFs to data/legal_sources/ and re-run ingest.py.")

st.sidebar.subheader("Writing Guidelines")
st.sidebar.metric("PDFs in data/writing_guidelines/", guideline_pdfs)
g_info = breakdown.get("guideline", {})
st.sidebar.metric("Indexed guideline chunks", g_info.get("chunks", 0))
if guideline_pdfs == 0:
    st.sidebar.info("No writing guideline PDFs found. Add a Pakistani judicial writing reference PDF to data/writing_guidelines/ and re-run ingest.py.")

st.sidebar.write(f"**LLM provider:** {LLM_PROVIDER}")

if judgment_pdfs == 0:
    st.sidebar.warning(f"No judgment PDFs found in '{JUDGMENTS_DIR}/'. Add corpus PDFs there.")
if j_info.get("chunks", 0) == 0:
    st.sidebar.warning("No indexed chunks found. Run 'python ingest.py' first.")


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
            st.session_state.statute_chunks = None
            st.session_state.guideline_chunks = None
            st.session_state.judgment_result = None
        except RuntimeError as e:
            st.error(f"LLM configuration error: {e}")
        except Exception as e:
            st.error(f"Case analysis failed: {e}")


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

    find_clicked = st.button("Find Relevant Sources", type="primary")

    if find_clicked:
        try:
            inputs = st.session_state.case_inputs
            with st.spinner("Searching Pakistani family-law corpus..."):
                retrieved = retrieve_relevant_cases(analysis, inputs["case_facts"])
                statute_chunks = retrieve_relevant_statutes(analysis, inputs["case_facts"])
                guideline_chunks = retrieve_writing_guidance(inputs["case_type"])
            st.session_state.retrieved = retrieved
            st.session_state.statute_chunks = statute_chunks
            st.session_state.guideline_chunks = guideline_chunks
            st.session_state.judgment_result = None
            if not retrieved:
                st.warning("No relevant precedents were found in the judgment corpus for this query.")
        except FileNotFoundError as e:
            st.error(f"Corpus not ready: {e}")
        except Exception as e:
            st.error(f"Retrieval failed: {e}")


if st.session_state.retrieved is not None:
    st.header("3. Retrieved Sources")

    retrieved = st.session_state.retrieved
    statute_chunks = st.session_state.statute_chunks or []
    guideline_chunks = st.session_state.guideline_chunks or []

    if retrieved:
        st.subheader("Pakistani Precedents (Judgments)")
        for hit in retrieved:
            label = f"{hit['title']}  ·  score {hit['relevance_score']}"
            with st.expander(label):
                st.write(f"**Case ID:** {hit['case_id']}")
                st.write(f"**Citation:** {hit['citation']}")
                st.write(f"**Court:** {hit['court']}")
                st.write(f"**Year:** {hit['year']}")
                st.write(f"**Category:** {hit['category']}")
                st.write(f"**Source Type:** {hit.get('source_type', 'judgment')}")
                st.write(f"**Relevance Score:** {hit['relevance_score']}")
                st.write(f"**Excerpt:** {hit['excerpt']}")
    else:
        st.warning("No precedents retrieved.")

    if statute_chunks:
        st.subheader("Relevant Statutory Material")
        for hit in statute_chunks:
            with st.expander(f"{hit['title']}  ·  score {hit['relevance_score']}"):
                st.write(f"**Citation:** {hit['citation']}")
                st.write(f"**Source Type:** statute")
                st.write(f"**Excerpt:** {hit['excerpt']}")
    else:
        st.info("No statutory texts indexed. The agent will rely on statute references within retrieved judgments.")

    if guideline_chunks:
        st.subheader("Writing Style Guidance")
        for hit in guideline_chunks:
            with st.expander(f"{hit['title']}  ·  score {hit['relevance_score']}"):
                st.write(f"**Source Type:** guideline")
                st.write(f"**Excerpt:** {hit['excerpt']}")
    else:
        st.info("No writing guideline PDFs indexed. The agent will apply built-in Pakistani court style rules.")

    generate_clicked = st.button("Generate Draft Judgment", type="primary")

    if generate_clicked:
        try:
            inputs = st.session_state.case_inputs
            with st.spinner("Drafting judgment in Pakistani court style..."):
                result = generate_judgment(
                    inputs["petitioner"], inputs["respondent"], inputs["case_type"],
                    inputs["case_facts"], inputs["evidence"],
                    st.session_state.analysis,
                    retrieved,
                    statute_chunks=statute_chunks,
                    guideline_chunks=guideline_chunks,
                )
            st.session_state.judgment_result = result
        except RuntimeError as e:
            st.error(f"LLM configuration error: {e}")
        except Exception as e:
            st.error(f"Judgment generation failed: {e}")


if st.session_state.judgment_result:
    result = st.session_state.judgment_result

    st.header("4. Draft Judgment")

    if result.get("warnings"):
        for w in result["warnings"]:
            st.warning(w)

    st.text_area("Generated Draft", value=result["judgment_text"], height=600, disabled=True)

    st.subheader("Precedents Used")
    if not result["sources"]:
        st.write("No precedents were used (insufficient information in the corpus).")
    else:
        for s in result["sources"]:
            badge = f"`{s.get('source_type','judgment').upper()}`"
            st.markdown(f"- {badge} **{s['title']}** ({s['citation']}) — {s['court']}, {s['year']}")

    if result.get("statute_sources"):
        st.subheader("Statutes Referenced")
        for s in result["statute_sources"]:
            st.markdown(f"- `STATUTE` **{s['title']}** ({s['citation']})")

    docx_buffer = build_docx(
        result["judgment_text"],
        result["sources"],
        result.get("statute_sources", []),
        result.get("warnings", []),
    )
    st.download_button(
        "Download Judgment (DOCX)",
        data=docx_buffer,
        file_name="draft_judgment.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )