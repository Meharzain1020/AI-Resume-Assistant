
import os
import io
import json
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from docx import Document

# Page configuration
st.set_page_config(
    page_title="AI Resume Assistant",
    page_icon="📄",
    layout="wide"
)

st.title("📄 AI-Powered Resume Assistant")
st.write("Analyze your resume, improve ATS readiness, and find job-specific keywords.")

# API Key
try:
    API_KEY = st.secrets["GROQ_API_KEY"]
except Exception:
    API_KEY = os.getenv("GROQ_API_KEY", "")

# Resume text extraction
def extract_resume(file):
    file_bytes = file.getvalue()

    if file.name.lower().endswith(".pdf"):
        pdf = PdfReader(io.BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in pdf.pages)

    elif file.name.lower().endswith(".docx"):
        doc = Document(io.BytesIO(file_bytes))
        return "\n".join(p.text for p in doc.paragraphs)

    elif file.name.lower().endswith(".txt"):
        return file_bytes.decode("utf-8", errors="ignore")

    return ""

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    model = st.selectbox(
        "Select AI Model",
        ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
    )

    st.info("Powered by Groq API")

# Main interface
col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Upload Resume")
    resume_file = st.file_uploader(
        "Upload PDF, DOCX or TXT",
        type=["pdf", "docx", "txt"]
    )

with col2:
    st.subheader("💼 Job Description")
    job_description = st.text_area(
        "Paste the job description here",
        height=220,
        placeholder="Paste the complete job description..."
    )

# Analysis button
if st.button("🚀 Analyze Resume", type="primary", use_container_width=True):

    if resume_file is None:
        st.error("Please upload your resume.")
        st.stop()

    if not job_description.strip():
        st.error("Please enter the job description.")
        st.stop()

    if not API_KEY:
        st.error("Groq API key is missing. Add GROQ_API_KEY to Streamlit secrets.")
        st.stop()

    try:
        with st.spinner("Analyzing your resume..."):

            resume_text = extract_resume(resume_file)

            if len(resume_text.strip()) < 80:
                st.error("Could not extract enough text. Please upload a text-based resume.")
                st.stop()

            client = Groq(api_key=API_KEY)

            system_prompt = """
You are an expert ATS resume analyzer and career advisor.

Compare the candidate's resume with the job description.

Return ONLY valid JSON using this structure:

{
    "ats_score": 75,
    "overall_match": "Your overall assessment",
    "strengths": ["Strength 1", "Strength 2"],
    "missing_keywords": ["Keyword 1", "Keyword 2"],
    "matched_keywords": ["Keyword 1", "Keyword 2"],
    "improvements": [
        {
            "area": "Experience",
            "issue": "Description of issue",
            "suggestion": "How to improve it"
        }
    ],
    "summary": "Improved professional summary",
    "action_plan": ["Step 1", "Step 2"]
}

Rules:
- ATS score must be between 0 and 100.
- Give honest and realistic feedback.
- Never invent skills or experience.
- Identify important missing keywords.
- Only recommend keywords the candidate can genuinely support.
- Give practical improvement suggestions.
- Do not claim this is an actual employer ATS score.
"""

            user_prompt = f"""
JOB DESCRIPTION:

{job_description[:18000]}

RESUME:

{resume_text[:18000]}

Analyze this resume against the job description.
"""

            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.2,
                max_tokens=3000,
                response_format={"type": "json_object"}
            )

            result = json.loads(
                response.choices[0].message.content
            )

        # Results
        st.success("Resume Analysis Completed!")

        score = max(0, min(100, int(result["ats_score"])))

        st.subheader("🎯 ATS Score")

        c1, c2 = st.columns([1, 3])

        with c1:
            st.metric("ATS Score", f"{score}/100")

        with c2:
            st.progress(score / 100)
            st.write(result["overall_match"])

        st.divider()

        st.subheader("✅ Resume Strengths")

        for item in result["strengths"]:
            st.write("✔️", item)

        st.subheader("🔑 Matched Keywords")

        st.write(", ".join(result["matched_keywords"]))

        st.subheader("⚠️ Missing Keywords")

        st.write(", ".join(result["missing_keywords"]))

        st.subheader("🛠️ Areas to Improve")

        for item in result["improvements"]:
            with st.expander(item["area"]):
                st.write("**Issue:**", item["issue"])
                st.write("**Suggestion:**", item["suggestion"])

        st.subheader("✍️ Improved Professional Summary")

        st.info(result["summary"])

        st.subheader("🚀 Recommended Action Plan")

        for i, step in enumerate(result["action_plan"], 1):
            st.write(f"{i}. {step}")

        # Download report
        report = json.dumps(result, indent=4, ensure_ascii=False)

        st.download_button(
            "📥 Download Analysis Report",
            data=report,
            file_name="resume_analysis.json",
            mime="application/json"
        )

    except json.JSONDecodeError:
        st.error("AI returned an invalid response. Please try again.")

    except Exception as e:
        st.error(f"Error: {str(e)}")

st.divider()

st.caption(
    "Powered by Streamlit and Groq API | "
    "ATS score is an AI-generated estimate, not an official employer score."
)
