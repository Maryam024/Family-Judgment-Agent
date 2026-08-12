import os
import re
import json

from dotenv import load_dotenv

from retriever import retrieve

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()

MIN_RELEVANCE_SCORE = 0.35

INSUFFICIENT_INFO_MESSAGE = (
    "Insufficient information was found in the available Pakistani family-law corpus."
)

DISCLAIMER = (
    "AI-GENERATED DRAFT JUDGMENT — FOR RESEARCH AND REVIEW ONLY. "
    "THIS OUTPUT IS NOT A LEGALLY BINDING COURT JUDGMENT."
)


def call_llm(system_prompt, user_prompt):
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
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    return json.loads(cleaned)


def analyze_case(petitioner, respondent, case_type, case_facts, evidence):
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
        return {
            "case_summary": raw.strip(),
            "key_facts": [],
            "legal_issues": [],
            "relevant_topics": [],
            "missing_information": ["Could not parse structured analysis from the model."],
        }


def retrieve_relevant_cases(analysis, case_facts, top_k=5):
    topics = " ".join(analysis.get("relevant_topics", []))
    issues = " ".join(analysis.get("legal_issues", []))
    query = f"{topics} {issues} {case_facts}".strip()
    if not query:
        query = case_facts
    return retrieve(query, top_k=top_k, source_type="judgment")


def retrieve_relevant_statutes(analysis, case_facts, top_k=3):
    topics = " ".join(analysis.get("relevant_topics", []))
    issues = " ".join(analysis.get("legal_issues", []))
    query = f"{topics} {issues} {case_facts}".strip()
    if not query:
        query = case_facts
    return retrieve(query, top_k=top_k, source_type="statute")


def retrieve_writing_guidance(case_type, top_k=3):
    query = f"Pakistani court judgment writing style {case_type} family law"
    return retrieve(query, top_k=top_k, source_type="guideline")


def _dedupe_sources(chunks):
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
                "source_type": chunk.get("source_type", "judgment"),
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
            f"- [{s.get('source_type','judgment').upper()}] Case ID: {s['case_id']} | "
            f"Title: {s['title']} | Citation: {s['citation']} | "
            f"Court: {s['court']} | Year: {s['year']}"
        )
        for excerpt in s["excerpts"]:
            lines.append(f"    Excerpt: {excerpt}")
    return "\n".join(lines)


def _build_style_instruction(guideline_chunks):
    if not guideline_chunks:
        return (
            "Write the judgment in the style of Pakistani superior court judgments: "
            "use numbered paragraphs (1., 2., 3. ...) for the body; begin with court and "
            "case header information; follow with a formal judicial opening identifying "
            "the parties and the nature of the petition; then narrate procedural history "
            "and facts in continuous numbered paragraphs; address legal submissions and "
            "issues; discuss applicable law and precedents with proper citation; apply "
            "the law to the facts; state findings and a formal final order. "
            "Do NOT use Markdown headings like '### Introduction' or '## Facts'. "
            "Do NOT use bullet points in the judgment text. "
            "Write as a Pakistani High Court or Supreme Court judge would write."
        )

    excerpts = " | ".join(c["excerpt"] for c in guideline_chunks[:3])
    return (
        "The following excerpts are from a Pakistani judicial writing guideline. "
        "Use them to guide the structure and style of the judgment:\n"
        f"{excerpts}\n\n"
        "Additionally: use numbered paragraphs throughout; begin with court/case header; "
        "write formal judicial prose without Markdown headings or bullet points; "
        "follow the structure and language conventions visible in the retrieved "
        "Pakistani judgments."
    )


def generate_judgment(petitioner, respondent, case_type, case_facts, evidence,
                      analysis, retrieved_chunks, statute_chunks=None, guideline_chunks=None):
    statute_chunks = statute_chunks or []
    guideline_chunks = guideline_chunks or []

    relevant_judgment_chunks = [
        c for c in retrieved_chunks if c["relevance_score"] >= MIN_RELEVANCE_SCORE
    ]

    if not relevant_judgment_chunks:
        return {
            "judgment_text": f"{DISCLAIMER}\n\n{INSUFFICIENT_INFO_MESSAGE}",
            "sources": [],
            "statute_sources": [],
            "warnings": ["No Pakistani precedents above the relevance threshold were found."],
        }

    relevant_statute_chunks = [
        c for c in statute_chunks if c["relevance_score"] >= MIN_RELEVANCE_SCORE
    ]

    judgment_sources = _dedupe_sources(relevant_judgment_chunks)
    statute_sources = _dedupe_sources(relevant_statute_chunks) if relevant_statute_chunks else []
    guideline_sources = _dedupe_sources(guideline_chunks) if guideline_chunks else []

    judgment_block = _format_sources_block(judgment_sources)
    statute_block = _format_sources_block(statute_sources) if statute_sources else "(No statutory texts indexed — rely on law cited in the retrieved judgments.)"
    style_instruction = _build_style_instruction(guideline_chunks)

    system_prompt = (
        "You are drafting a DRAFT judgment for a Pakistani family law research tool. "
        "STRICT RULES — violating any of these will make the output unusable:\n"
        "1. Cite ONLY the Pakistani precedents listed under RETRIEVED PRECEDENTS. "
        "Never invent case names, citations, courts, years, or PLD/SCMR numbers.\n"
        "2. Cite ONLY the statutory provisions listed under RETRIEVED STATUTES or "
        "those already cited in the retrieved judgments. Do not invent section numbers.\n"
        "3. If the retrieved material does not establish a legal proposition, say "
        "so explicitly (e.g., 'No direct authority was found in the available corpus for...').\n"
        "4. Never rely on non-Pakistani law.\n"
        "5. Write in authentic Pakistani superior-court judicial style as described "
        "in the WRITING STYLE INSTRUCTION below. Do not produce an academic report.\n"
        "6. The unseen case before you is NOT a precedent and must NEVER be cited "
        "as authority."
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

WRITING STYLE INSTRUCTION
{style_instruction}

RETRIEVED PRECEDENTS (the ONLY Pakistani judgments you may cite)
{judgment_block}

RETRIEVED STATUTES (the ONLY statutory provisions you may cite)
{statute_block}

Draft a judgment for this case now. Follow the Pakistani court style described above.
Use numbered paragraphs. Do not use Markdown headings. Begin with court and case
information, then write the judgment in continuous formal judicial prose with
numbered paragraphs. End with a formal order.

If retrieved precedents do not fully address an issue, acknowledge the limitation
explicitly in the judgment text rather than inventing authority.
""".strip()

    draft = call_llm(system_prompt, user_prompt)

    warnings = _check_draft_warnings(draft, judgment_sources, statute_sources)

    judgment_text = f"{DISCLAIMER}\n\n{draft}"

    clean_judgment_sources = [
        {k: v for k, v in s.items() if k != "excerpts"} for s in judgment_sources
    ]
    clean_statute_sources = [
        {k: v for k, v in s.items() if k != "excerpts"} for s in statute_sources
    ]

    return {
        "judgment_text": judgment_text,
        "sources": clean_judgment_sources,
        "statute_sources": clean_statute_sources,
        "warnings": warnings,
    }


def _check_draft_warnings(draft_text, judgment_sources, statute_sources):
    warnings = []
    allowed_citations = {s["citation"] for s in judgment_sources}
    allowed_case_ids = {s["case_id"] for s in judgment_sources}

    citation_pattern = re.findall(r"\b[A-Z]{2,5}\s?\d{4}\s?[A-Za-z]+\s?\d+\b", draft_text)
    unrecognized = [c for c in citation_pattern if c not in allowed_citations]
    if unrecognized:
        warnings.append(
            f"Possible ungrounded citation(s) detected in draft: {unrecognized}. "
            "Verify these match retrieved sources before use."
        )

    if not statute_sources:
        warnings.append(
            "No statutory texts are indexed. The agent relied on statute references "
            "found within the retrieved judgments only."
        )

    return warnings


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
            print(f"  [{c['relevance_score']}] [{c['source_type']}] {c['title']} ({c['citation']})")

        print("\nRetrieving relevant statutes...\n")
        statute_chunks = retrieve_relevant_statutes(analysis, sample["case_facts"])
        for c in statute_chunks:
            print(f"  [{c['relevance_score']}] [{c['source_type']}] {c['title']}")

        print("\nRetrieving writing guidance...\n")
        guideline_chunks = retrieve_writing_guidance(sample["case_type"])
        for c in guideline_chunks:
            print(f"  [{c['relevance_score']}] [{c['source_type']}] {c['title']}")

        print("\nSTAGE B: Generating draft judgment...\n")
        result = generate_judgment(
            sample["petitioner"], sample["respondent"], sample["case_type"],
            sample["case_facts"], sample["evidence"], analysis, chunks,
            statute_chunks=statute_chunks, guideline_chunks=guideline_chunks,
        )
        print(result["judgment_text"])
        print("\nPRECEDENTS USED:")
        for s in result["sources"]:
            print(f"  - {s['title']} ({s['citation']}) - {s['court']}, {s['year']}")
        if result["statute_sources"]:
            print("\nSTATUTES USED:")
            for s in result["statute_sources"]:
                print(f"  - {s['title']} ({s['citation']})")
        if result["warnings"]:
            print("\nWARNINGS:")
            for w in result["warnings"]:
                print(f"  ! {w}")

    except FileNotFoundError as e:
        print(f"Error: {e}")
    except RuntimeError as e:
        print(f"Error: {e}")