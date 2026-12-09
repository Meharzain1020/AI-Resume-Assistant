import json
import os
import re
from io import BytesIO

import streamlit as st
from groq import Groq
from pypdf import PdfReader
from docx import Document


st.set_page_config(
    page_title="AI Resume Assistant",
    page_icon="📄",
    layout="wide",
)

st.title("📄 AI Resume Assistant")
st.write(
    "Upload your resume and paste a job description to get an estimated ATS "
    "match score, improvement suggestions, and relevant keywords."
)
st.caption(
    "Note: The ATS score is an AI-generated estimate, not a score from a real "
    "Applicant Tracking System. Different employers use different systems."
)


def extract_resume_text(uploaded_file) -> str:
    """Extract text from PDF, DOCX, or TXT files."""
    file_name = uploaded_file.name.lower()
    file_bytes = uploaded_file.getvalue()

    if file_name.endswith(".pdf"):
        reader = PdfReader(BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if file_name.endswith(".docx"):
        document = Document(BytesIO(file_bytes))
        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                paragraphs.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(paragraphs)

    if file_name.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="replace")

    raise ValueError("Unsupported file type. Please upload a PDF, DOCX, or TXT file.")


def get_json_from_response(response_text: str) -> dict:
    """Parse JSON, including when the model wraps it in Markdown fences."""
    cleaned = response_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise ValueError("The AI returned an unexpected response. Please try again.")


def analyze_resume(resume_text: str, job_description: str, api_key: str) -> dict:
    client = Groq(api_key=api_key)

    system_prompt = """
You are an experienced resume reviewer and ATS optimization assistant.
Compare the candidate's resume with the supplied job description.
Be accurate, practical, and honest. Never invent experience, qualifications,
certifications, tools, metrics, or achievements for the candidate.
The ATS score is an approximate compatibility estimate from 0 to 100,
not a prediction of hiring success or a score from a real ATS.

Return ONLY valid JSON with this exact structure:
{
  "ats_score": 0,
  "score_explanation": "Short explanation of the estimated score.",
  "summary": "A concise overall assessment.",
  "strengths": ["..."],
  "missing_keywords": [
    {"keyword": "...", "importance": "High|Medium|Low", "reason": "..."}
  ],
  "improvements": [
    {"area": "...", "issue": "...", "suggestion": "..."}
  ],
  "experience_bullet_rewrites": [
    {"current_or_issue": "...", "suggested_version": "..."}
  ],
  "skills_to_highlight": ["..."],
  "formatting_checks": ["..."],
  "final_checklist": ["..."]
}

Scoring guidance:
- Assess role-relevant skills and keywords, relevant experience, education/
  certifications where applicable, evidence of impact, and clarity.
- Do not penalize a candidate for a requirement that is not reasonably
  expected at their career level.
- Missing keywords must be genuinely relevant to the job description.
- Suggestions must be truthful. If a keyword is absent, tell the user to add
  it only if they genuinely have that skill or experience.
- Do not claim to verify visual layout from extracted text. Mention when
  formatting cannot be assessed from the extracted text.
- Keep the output specific to the supplied resume and job description.
"""

    user_prompt = f"""
RESUME TEXT:
{resume_text[:24000]}

JOB DESCRIPTION:
{job_description[:14000]}

Analyze the resume against this job description. Return only the requested JSON.
"""

    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=3500,
        response_format={"type": "json_object"},
    )
    return get_json_from_response(completion.choices[0].message.content)


def show_list(title: str, items):
    st.subheader(title)
    if not items:
        st.write("No specific items identified.")
        return
    for item in items:
        if isinstance(item, dict):
            st.markdown("**" + str(item.get("keyword", item.get("area", "Item"))) + "**")
            for key, value in item.items():
                if key not in ("keyword", "area") and value:
                    st.write(f"- **{key.replace('_', ' ').title()}:** {value}")
        else:
            st.markdown(f"- {item}")


with st.sidebar:
    st.header("Settings")
    api_key_input = st.text_input(
        "Groq API key",
        type="password",
        help="For deployment, save this as GROQ_API_KEY in Streamlit Secrets.",
    )
    st.caption("Get an API key from the Groq Console.")

api_key = api_key_input or os.getenv("GROQ_API_KEY")

left, right = st.columns(2)
with left:
    uploaded_resume = st.file_uploader(
        "Upload your resume",
        type=["pdf", "docx", "txt"],
        help="PDF, DOCX, and TXT files are supported.",
    )
with right:
    job_description = st.text_area(
        "Paste the job description",
        height=220,
        placeholder="Paste the complete job description here...",
    )

analyze_clicked = st.button("🔍 Analyze my resume", type="primary", use_container_width=True)

if analyze_clicked:
    if not uploaded_resume:
        st.error("Please upload your resume first.")
    elif not job_description.strip():
        st.error("Please paste the job description.")
    elif not api_key:
        st.error("Enter your Groq API key in the sidebar, or configure GROQ_API_KEY in Streamlit Secrets.")
    else:
        try:
            with st.spinner("Reading your resume and analyzing the job match..."):
                resume_text = extract_resume_text(uploaded_resume)
                if len(resume_text.strip()) < 80:
                    st.error(
                        "Very little text could be extracted. If this is a scanned "
                        "PDF, run OCR on it or upload a text-based PDF/DOCX."
                    )
                    st.stop()

                result = analyze_resume(resume_text, job_description, api_key)

            score = max(0, min(100, int(result.get("ats_score", 0))))
            st.divider()
            st.header("Your resume analysis")

            score_col, explanation_col = st.columns([1, 3])
            with score_col:
                st.metric("Estimated ATS match", f"{score}/100")
                st.progress(score / 100)
            with explanation_col:
                st.subheader("What this score means")
                st.write(result.get("score_explanation", ""))
                st.write(result.get("summary", ""))

            show_list("✅ Your strengths", result.get("strengths", []))
            st.divider()
            show_list("🔑 Keywords to consider adding", result.get("missing_keywords", []))
            st.info(
                "Only add a suggested keyword if you genuinely have that skill, "
                "knowledge, or experience. Do not add keywords just to manipulate ATS."
            )
            st.divider()
            show_list("🛠️ Improvements to make", result.get("improvements", []))
            st.divider()
            show_list("✍️ Suggested experience bullet improvements", result.get("experience_bullet_rewrites", []))
            st.divider()
            show_list("⭐ Skills to highlight", result.get("skills_to_highlight", []))
            show_list("📐 Formatting checks", result.get("formatting_checks", []))
            show_list("📋 Final checklist", result.get("final_checklist", []))

            report_json = json.dumps(result, indent=2, ensure_ascii=False)
            st.download_button(
                "⬇️ Download analysis (JSON)",
                data=report_json,
                file_name="resume_analysis.json",
                mime="application/json",
            )

        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            st.caption(
                "Check that your Groq API key is valid, your internet connection "
                "is working, and the uploaded file contains selectable text."
            )

st.divider()
st.caption("Privacy tip: Avoid uploading resumes containing information you do not want to share with an AI service.")
