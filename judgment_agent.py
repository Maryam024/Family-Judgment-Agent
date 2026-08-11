"""
Judgment-writing agent for Pakistani family law.

Stage A - analyze_case():   turns raw case facts into a structured
                             summary and legal issues.
Stage B - generate_judgment(): drafts a structured judgment using ONLY
                             Pakistani precedents retrieved from the
                             local corpus. Never invents case names,
                             citations, facts, or legal provisions.
"""

import os
import re
import json

from dotenv import load_dotenv

from retriever import retrieve

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()

# Minimum cosine similarity for a retrieved chunk to be considered
# relevant enough to cite. Below this, we treat the corpus as
# not having enough information rather than guessing.
MIN_RELEVANCE_SCORE = 0.35

INSUFFICIENT_INFO_MESSAGE = (
    "Insufficient information was found in the available Pakistani family-law corpus."
)

DISCLAIMER = (
    "AI-GENERATED DRAFT JUDGMENT — FOR RESEARCH AND REVIEW ONLY. "
    "THIS OUTPUT IS NOT A LEGALLY BINDING COURT JUDGMENT."
)


# ---------------------------------------------------------------------
# LLM call (provider-agnostic)
# ---------------------------------------------------------------------

def call_llm(system_prompt, user_prompt):
    """Call the configured LLM provider (openai or gemini) and return text."""
    if LLM_PROVIDER == "openai":
        return _call_openai(system_prompt, user_prompt)
    elif LLM_PROVIDER == "gemini":
        return _call_gemini(system_prompt, user_prompt)
    else:
        raise RuntimeError(
            f"Unknown LLM_PROVIDER '{LLM_PROVIDER}' in .env. Use 'openai' or 'gemini'."
        )


def _call_openai(system_prompt, user_prompt):
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or "your_openai_api_key" in api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Set it in your .env file.")

    client = OpenAI(api_key=api_key)
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    response = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content


def _call_gemini(system_prompt, user_prompt):
    import google.generativeai as genai

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or "your_gemini_api_key" in api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Set it in your .env file.")

    genai.configure(api_key=api_key)
    model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    model = genai.GenerativeModel(model_name, system_instruction=system_prompt)

    response = model.generate_content(user_prompt)
    return response.text


def _parse_json_response(raw_text):
    """Strip markdown code fences if present, then parse JSON."""
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    return json.loads(cleaned)


# ---------------------------------------------------------------------
# STAGE A - Case Analysis
# ---------------------------------------------------------------------

def analyze_case(petitioner, respondent, case_type, case_facts, evidence):
    """Summarize the case and identify legal issues, grounded only in given facts."""
    system_prompt = (
        "You are a case-analysis assistant for a Pakistani family law "
        "judgment-drafting tool. You only summarize and classify the facts "
        "given to you. You do not invent facts, and you do not cite case "
        "law at this stage. You respond with valid JSON only, no markdown."
    )

    user_prompt = f"""
Petitioner: {petitioner}
Respondent: {respondent}
Case Type: {case_type}

Case Facts:
{case_facts}

Evidence / Additional Information:
{evidence if evidence else "(none provided)"}

Respond with ONLY a JSON object (no markdown fences, no extra text) with
exactly these keys:

"case_summary": a short (2-4 sentence) neutral summary of the case,
"key_facts": a list of short bullet strings capturing the key facts,
"legal_issues": a list of short bullet strings naming the legal issues
    under Pakistani family law raised by these facts,
"relevant_topics": a list of short topic tags (e.g. "Khula", "Maintenance",
    "Child Custody", "Dower"),
"missing_information": a list of important details that are missing and
    would normally be needed to decide the case fairly (empty list if none).

Only use the facts provided above. Do not invent details.
""".strip()

    raw = call_llm(system_prompt, user_prompt)
    try:
        return _parse_json_response(raw)
    except json.JSONDecodeError:
        # Fallback so the app doesn't crash if the model adds stray text
        return {
            "case_summary": raw.strip(),
            "key_facts": [],
            "legal_issues": [],
            "relevant_topics": [],
            "missing_information": ["Could not parse structured analysis from the model."],
        }


# ---------------------------------------------------------------------
# Retrieval + source formatting helper
# ---------------------------------------------------------------------

def retrieve_relevant_cases(analysis, case_facts, top_k=5):
    """Build a search query from the analysis and case facts, then retrieve."""
    topics = " ".join(analysis.get("relevant_topics", []))
    issues = " ".join(analysis.get("legal_issues", []))
    query = f"{topics} {issues} {case_facts}".strip()
    if not query:
        query = case_facts

    return retrieve(query, top_k=top_k)


def _dedupe_sources(chunks):
    """Collapse multiple chunks from the same case into one source entry."""
    sources_by_case = {}
    for chunk in chunks:
        case_id = chunk["case_id"]
        if case_id not in sources_by_case:
            sources_by_case[case_id] = {
                "case_id": case_id,
                "title": chunk["title"],
                "citation": chunk["citation"],
                "court": chunk["court"],
                "year": chunk["year"],
                "category": chunk["category"],
                "relevance_score": chunk["relevance_score"],
                "excerpts": [chunk["excerpt"]],
            }
        else:
            sources_by_case[case_id]["excerpts"].append(chunk["excerpt"])
            sources_by_case[case_id]["relevance_score"] = max(
                sources_by_case[case_id]["relevance_score"], chunk["relevance_score"]
            )
    return list(sources_by_case.values())


def _format_sources_block(sources):
    lines = []
    for s in sources:
        lines.append(
            f"- Case ID: {s['case_id']} | Title: {s['title']} | "
            f"Citation: {s['citation']} | Court: {s['court']} | Year: {s['year']}"
        )
        for excerpt in s["excerpts"]:
            lines.append(f"    Excerpt: {excerpt}")
    return "\n".join(lines)


# ---------------------------------------------------------------------
# STAGE B - Judgment Generation
# ---------------------------------------------------------------------

def generate_judgment(petitioner, respondent, case_type, case_facts, evidence,
                       analysis, retrieved_chunks):
    """Draft a structured judgment using only retrieved Pakistani precedents."""
    relevant_chunks = [
        c for c in retrieved_chunks if c["relevance_score"] >= MIN_RELEVANCE_SCORE
    ]

    if not relevant_chunks:
        return {
            "judgment_text": f"{DISCLAIMER}\n\n{INSUFFICIENT_INFO_MESSAGE}",
            "sources": [],
        }

    sources = _dedupe_sources(relevant_chunks)
    sources_block = _format_sources_block(sources)

    system_prompt = (
        "You are drafting a DRAFT judgment for a Pakistani family law research "
        "tool. You must use ONLY the Pakistani precedents, excerpts, and facts "
        "given to you below. Never invent case names, citations, courts, years, "
        "facts, evidence, or legal provisions. Never rely on non-Pakistani law. "
        "If the given precedents do not fully cover an issue, say so plainly "
        "instead of making something up."
    )

    user_prompt = f"""
CASE INFORMATION
Petitioner: {petitioner}
Respondent: {respondent}
Case Type: {case_type}

Case Facts:
{case_facts}

Evidence / Additional Information:
{evidence if evidence else "(none provided)"}

CASE ANALYSIS
Summary: {analysis.get("case_summary", "")}
Key Facts: {"; ".join(analysis.get("key_facts", []))}
Legal Issues: {"; ".join(analysis.get("legal_issues", []))}

RETRIEVED PAKISTANI PRECEDENTS (the ONLY cases you may cite)
{sources_block}

Draft a structured DRAFT judgment using exactly these numbered sections:
1. Introduction
2. Facts of the Case
3. Parties' Positions
4. Issues for Determination
5. Applicable Legal Principles
6. Relevant Pakistani Precedents
7. Discussion and Analysis
8. Findings
9. Conclusion
10. Proposed Order / Relief

Only cite the cases listed above under "RETRIEVED PAKISTANI PRECEDENTS", using
their case ID and citation exactly as given. Do not cite any other case. Do not
invent statutory provisions not implied by the given material. Keep the tone
formal and neutral.
""".strip()

    draft = call_llm(system_prompt, user_prompt)
    judgment_text = f"{DISCLAIMER}\n\n{draft}"

    # Sources returned to the caller without the raw excerpts (UI-friendly)
    clean_sources = [
        {k: v for k, v in s.items() if k != "excerpts"} for s in sources
    ]

    return {"judgment_text": judgment_text, "sources": clean_sources}


# ---------------------------------------------------------------------
# Terminal demo: python judgment_agent.py
# ---------------------------------------------------------------------

if __name__ == "__main__":
    sample = {
        "petitioner": "Mst. Ayesha Bibi",
        "respondent": "Muhammad Farooq",
        "case_type": "Khula",
        "case_facts": (
            "The petitioner seeks dissolution of marriage on the ground of "
            "khula, stating that she cannot live within the limits prescribed "
            "by Allah with the respondent due to extreme incompatibility and "
            "loss of affection. Parties have been living separately for two years."
        ),
        "evidence": "Statements of petitioner recorded before the family court.",
    }

    try:
        print("STAGE A: Analyzing case...\n")
        analysis = analyze_case(
            sample["petitioner"], sample["respondent"], sample["case_type"],
            sample["case_facts"], sample["evidence"],
        )
        print(json.dumps(analysis, indent=2))

        print("\nRetrieving relevant Pakistani judgments...\n")
        chunks = retrieve_relevant_cases(analysis, sample["case_facts"])
        for c in chunks:
            print(f"  [{c['relevance_score']}] {c['title']} ({c['citation']})")

        print("\nSTAGE B: Generating draft judgment...\n")
        result = generate_judgment(
            sample["petitioner"], sample["respondent"], sample["case_type"],
            sample["case_facts"], sample["evidence"], analysis, chunks,
        )
        print(result["judgment_text"])
        print("\nSOURCES USED:")
        for s in result["sources"]:
            print(f"  - {s['title']} ({s['citation']}) - {s['court']}, {s['year']}")

    except FileNotFoundError as e:
        print(f"Error: {e}")
    except RuntimeError as e:
        print(f"Error: {e}")
