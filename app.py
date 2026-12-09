
import json
import os
import re
from io import BytesIO

import streamlit as st
from groq import Groq
from pypdf import PdfReader
from docx import Document


# =========================================================
# CONFIGURATION
# =========================================================

MODEL_NAME = "openai/gpt-oss-120b"

st.set_page_config(
    page_title="ResumeIQ | AI Resume Assistant",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM UI
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1180px;
    padding-top: 2rem;
}

h1, h2, h3 {
    font-family: 'Manrope', sans-serif;
    letter-spacing: -0.03em;
}

.hero {
    padding: 1.7rem;
    border: 1px solid rgba(128,128,128,.2);
    border-radius: 22px;
    background: linear-gradient(
        115deg,
        rgba(99,102,241,.13),
        rgba(20,184,166,.08)
    );
    margin-bottom: 1.4rem;
}

.eyebrow {
    color: #818cf8;
    font-size: .75rem;
    font-weight: 800;
    letter-spacing: .14em;
}

.hero-title {
    font-family: Manrope, sans-serif;
    font-size: clamp(2rem, 4vw, 3rem);
    font-weight: 800;
    line-height: 1.1;
    margin: .4rem 0;
}

.muted {
    opacity: .72;
}

.tag {
    display: inline-block;
    padding: .25rem .6rem;
    margin: .15rem;
    border-radius: 99px;
    background: rgba(99,102,241,.13);
    color: #a5b4fc;
    font-size: .8rem;
}

div[data-testid="stFileUploader"] {
    border: 1px dashed rgba(129,140,248,.6);
    border-radius: 14px;
}

.stButton > button[kind="primary"] {
    border-radius: 12px;
    min-height: 3rem;
    font-weight: 700;
    background: linear-gradient(90deg,#6366f1,#0d9488);
    border: 0;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# RESUME TEXT EXTRACTION
# =========================================================

def extract_resume_text(file):

    name = file.name.lower()
    raw = file.getvalue()

    if name.endswith(".pdf"):

        reader = PdfReader(BytesIO(raw))

        text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    elif name.endswith(".docx"):

        doc = Document(BytesIO(raw))

        parts = [
            p.text for p in doc.paragraphs
            if p.text.strip()
        ]

        for table in doc.tables:
            for row in table.rows:
                parts.append(
                    " | ".join(
                        cell.text.strip()
                        for cell in row.cells
                    )
                )

        text = "\n".join(parts)

    elif name.endswith(".txt"):

        text = raw.decode("utf-8", errors="replace")

    else:
        raise ValueError(
            "Upload a PDF, DOCX, or TXT file."
        )

    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


# =========================================================
# JSON RESPONSE PARSER
# =========================================================

def parse_json(content):

    content = (content or "").strip()

    content = re.sub(
        r"^```(?:json)?\s*",
        "",
        content,
        flags=re.I
    )

    content = re.sub(r"\s*```$", "", content)

    try:
        data = json.loads(content)

    except json.JSONDecodeError:

        start = content.find("{")
        end = content.rfind("}")

        if start < 0 or end <= start:
            raise ValueError(
                "The model returned invalid JSON. Please try again."
            )

        data = json.loads(content[start:end + 1])

    if not isinstance(data, dict):
        raise ValueError("Unexpected response format.")

    return data


# =========================================================
# GROQ AI ANALYSIS
# =========================================================

def analyze(resume, job, api_key):

    client = Groq(api_key=api_key)

    system_prompt = """
You are ResumeIQ, an expert resume-to-job-description evaluator.

Your task is to compare the supplied resume with the supplied job description.

ACCURACY RULES:

1. Never invent candidate skills, experience, tools,
   qualifications, dates, certifications or achievements.

2. Distinguish between a skill that is missing from the
   resume and a skill the candidate does not possess.

3. A missing keyword must be relevant to the job and
   not already represented by an equivalent term.

4. Only suggest adding keywords if the candidate
   genuinely has that skill or experience.

5. Never promise interviews or hiring success.

6. The ATS score is an estimated compatibility score,
   not an actual score from an employer's ATS.

7. Do not claim to visually inspect formatting from
   extracted resume text.

8. Keep every response concise, specific and actionable.

SCORING:

Calculate an approximate score from 0 to 100.

Consider:

- Skills match: 40 points
- Experience match: 30 points
- Keywords match: 15 points
- Education: 10 points
- Resume clarity: 5 points

Do not penalize entry-level candidates for not having
senior-level experience.

RETURN ONLY VALID JSON:

{
 "ats_score": 0,

 "score_summary": "One short sentence explaining the score.",

 "match_breakdown": [
  {
   "category": "Skills",
   "score": 0,
   "max_score": 40,
   "note": "Short reason."
  },
  {
   "category": "Experience",
   "score": 0,
   "max_score": 30,
   "note": "Short reason."
  },
  {
   "category": "Keywords",
   "score": 0,
   "max_score": 15,
   "note": "Short reason."
  },
  {
   "category": "Education",
   "score": 0,
   "max_score": 10,
   "note": "Short reason."
  },
  {
   "category": "Clarity",
   "score": 0,
   "max_score": 5,
   "note": "Short reason."
  }
 ],

 "top_strengths": [
  "Maximum 4 short points."
 ],

 "missing_keywords": [
  {
   "keyword": "Keyword",
   "priority": "High",
   "why_it_matters": "Short reason."
  }
 ],

 "priority_improvements": [
  {
   "issue": "Specific issue.",
   "action": "Specific improvement."
  }
 ],

 "bullet_rewrites": [
  {
   "weak_or_missing_point": "Original point or issue.",
   "suggested_bullet": "Truthful improved version."
  }
 ],

 "skills_to_highlight": [
  "Only skills supported by resume."
 ],

 "quick_checklist": [
  "Maximum 5 actions."
 ],

 "limitations": [
  "Important uncertainty, if any."
 ]
}

LIMITS:

- Maximum 8 missing keywords.
- Maximum 5 improvements.
- Maximum 3 bullet rewrites.
- Maximum 8 skills.
- Maximum 5 checklist items.

Use integer scores.

Return JSON only.
"""

    user_prompt = f"""
RESUME TEXT:

{resume[:22000]}

JOB DESCRIPTION:

{job[:12000]}

Compare these documents accurately.
Be specific and concise.
Return JSON only.
"""

    response = client.chat.completions.create(

        model=MODEL_NAME,

        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        temperature=0.1,

        max_completion_tokens=3000,

        response_format={
            "type": "json_object"
        }
    )

    return parse_json(
        response.choices[0].message.content
    )


# =========================================================
# DISPLAY HELPERS
# =========================================================

def items(value):

    return value if isinstance(value, list) else []


def render_simple_list(values):

    if not values:
        st.caption("No specific items identified.")
        return

    for value in values:

        if isinstance(value, str):
            st.markdown(f"- {value}")


def render_keywords(values):

    if not values:
        st.success(
            "No major missing keywords identified."
        )
        return

    for value in values:

        if not isinstance(value, dict):
            st.markdown(f"- {value}")
            continue

        priority = str(
            value.get("priority", "Medium")
        ).capitalize()

        marker = {
            "High": "🔴",
            "Medium": "🟠",
            "Low": "⚪"
        }.get(priority, "⚪")

        st.markdown(
            f"{marker} **{value.get('keyword', 'Keyword')}** · {priority}"
        )

        if value.get("why_it_matters"):
            st.caption(value["why_it_matters"])


def render_improvements(values):

    if not values:
        st.caption("No specific improvements returned.")
        return

    for i, value in enumerate(values, 1):

        if isinstance(value, dict):

            with st.container(border=True):

                st.markdown(
                    f"**{i}. {value.get('issue', 'Improvement')}**"
                )

                st.write(
                    value.get("action", "")
                )


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## ✦ ResumeIQ")

    st.caption("AI-powered resume matching")

    st.divider()

    st.markdown("**AI Model**")

    st.code(MODEL_NAME)

    api_key_input = st.text_input(
        "Groq API key",
        type="password",
        placeholder="gsk_..."
    )

    st.caption(
        "For deployment, add GROQ_API_KEY "
        "in Streamlit Secrets."
    )

    st.divider()

    st.caption(
        "Supported files: PDF · DOCX · TXT"
    )


# =========================================================
# MAIN INTERFACE
# =========================================================

st.markdown("""
<div class="hero">

<div class="eyebrow">
CAREER TOOLKIT · RESUME OPTIMIZATION
</div>

<div class="hero-title">
Make your resume<br>
match the opportunity.
</div>

<div class="muted">
A focused job-match estimate, relevant keywords,
and practical improvements — without fabricated experience.
</div>

</div>
""", unsafe_allow_html=True)


# =========================================================
# INPUT SECTION
# =========================================================

st.subheader("01 · Add your documents")

left, right = st.columns(
    [0.9, 1.1],
    gap="large"
)

with left:

    uploaded = st.file_uploader(
        "Your resume",
        type=["pdf", "docx", "txt"]
    )

    if uploaded:
        st.success(
            f"Ready: {uploaded.name}"
        )


with right:

    job_description = st.text_area(

        "Job description",

        height=190,

        placeholder=(
            "Paste the complete job description, "
            "including responsibilities and requirements..."
        )
    )


st.caption(
    "Text-based PDFs work best. Scanned PDFs may need OCR."
)


go, info = st.columns([1, 2])

with go:

    clicked = st.button(
        "✦ Analyze resume",
        type="primary",
        use_container_width=True
    )

with info:

    st.caption(
        "The score is an AI estimate, not a real ATS result."
    )


# =========================================================
# RUN ANALYSIS
# =========================================================

if clicked:

    api_key = (
        api_key_input.strip()
        or os.getenv("GROQ_API_KEY", "")
    )

    if not uploaded:

        st.error(
            "Please upload your resume."
        )

    elif not job_description.strip():

        st.error(
            "Please paste the job description."
        )

    elif not api_key:

        st.error(
            "Please enter your Groq API key."
        )

    else:

        try:

            with st.spinner(
                "Reading and comparing your documents..."
            ):

                resume_text = extract_resume_text(
                    uploaded
                )

                if len(resume_text) < 80:

                    st.error(
                        "Not enough readable text found. "
                        "This may be a scanned PDF. "
                        "Use OCR or upload a text-based file."
                    )

                    st.stop()

                result = analyze(
                    resume_text,
                    job_description,
                    api_key
                )

            score = max(
                0,
                min(
                    100,
                    int(result.get("ats_score", 0))
                )
            )

            st.session_state["resumeiq_result"] = result

            st.session_state["resumeiq_score"] = score

        except Exception as exc:

            st.error(
                "Analysis failed. Check your API key, "
                "model access, connection and uploaded file."
            )

            st.caption(
                f"Technical detail: {exc}"
            )


# =========================================================
# RESULTS
# =========================================================

if "resumeiq_result" in st.session_state:

    result = st.session_state["resumeiq_result"]

    score = st.session_state["resumeiq_score"]

    st.divider()

    st.subheader("02 · Your match report")

    score_col, summary_col = st.columns(
        [0.7, 1.8],
        gap="large"
    )

    with score_col:

        st.metric(
            "Estimated job match",
            f"{score}/100"
        )

        st.progress(score / 100)

        if score >= 80:

            st.success("Strong alignment")

        elif score >= 60:

            st.info("Moderate alignment")

        else:

            st.warning("Needs improvement")


    with summary_col:

        st.markdown("**Assessment**")

        st.write(
            result.get(
                "score_summary",
                "No summary returned."
            )
        )

        st.caption(
            "AI-generated estimate based on the supplied documents."
        )


    overview, keywords, improvements, rewrites, checklist = st.tabs(
        [
            "Overview",
            "Missing keywords",
            "Improvements",
            "Bullet rewrites",
            "Checklist"
        ]
    )


    # -----------------------------------------------------
    # OVERVIEW
    # -----------------------------------------------------

    with overview:

        st.markdown("#### Match breakdown")

        for row in items(
            result.get("match_breakdown")
        ):

            if not isinstance(row, dict):
                continue

            category = row.get(
                "category",
                "Category"
            )

            value = max(
                0,
                int(row.get("score", 0) or 0)
            )

            maximum = max(
                1,
                int(row.get("max_score", 1) or 1)
            )

            st.markdown(
                f"**{category}** · {value}/{maximum}"
            )

            st.progress(
                min(1.0, value / maximum)
            )

            if row.get("note"):
                st.caption(row["note"])


        st.markdown("#### Your strengths")

        render_simple_list(
            items(result.get("top_strengths"))
        )


        st.markdown("#### Skills to highlight")

        skills = items(
            result.get("skills_to_highlight")
        )

        if skills:

            st.markdown(
                " ".join(
                    f'<span class="tag">{str(skill)}</span>'
                    for skill in skills
                ),
                unsafe_allow_html=True
            )

        else:

            st.caption(
                "No supported skills identified."
            )


    # -----------------------------------------------------
    # MISSING KEYWORDS
    # -----------------------------------------------------

    with keywords:

        st.markdown(
            "#### Relevant keywords not clearly shown"
        )

        render_keywords(
            items(result.get("missing_keywords"))
        )

        st.warning(
            "Only add keywords that accurately reflect "
            "your real skills or experience."
        )


    # -----------------------------------------------------
    # IMPROVEMENTS
    # -----------------------------------------------------

    with improvements:

        st.markdown(
            "#### Highest-value changes"
        )

        render_improvements(
            items(result.get("priority_improvements"))
        )


    # -----------------------------------------------------
    # BULLET REWRITES
    # -----------------------------------------------------

    with rewrites:

        st.markdown(
            "#### Stronger experience bullet points"
        )

        rewrite_list = items(
            result.get("bullet_rewrites")
        )

        if not rewrite_list:

            st.caption(
                "No rewrites suggested."
            )

        for i, row in enumerate(
            rewrite_list,
            1
        ):

            if isinstance(row, dict):

                with st.container(border=True):

                    st.markdown(
                        f"**Suggestion {i}**"
                    )

                    if row.get("weak_or_missing_point"):

                        st.caption(
                            "Current issue / context"
                        )

                        st.write(
                            row["weak_or_missing_point"]
                        )

                    st.caption(
                        "Suggested version"
                    )

                    st.write(
                        row.get("suggested_bullet", "")
                    )


    # -----------------------------------------------------
    # CHECKLIST
    # -----------------------------------------------------

    with checklist:

        st.markdown(
            "#### Before you submit"
        )

        render_simple_list(
            items(result.get("quick_checklist"))
        )

        limitations = items(
            result.get("limitations")
        )

        if limitations:

            st.markdown("#### Limitations")

            render_simple_list(
                limitations
            )


    # -----------------------------------------------------
    # DOWNLOAD REPORT
    # -----------------------------------------------------

    st.divider()

    st.download_button(

        "⬇ Download analysis (JSON)",

        data=json.dumps(
            result,
            indent=2,
            ensure_ascii=False
        ),

        file_name="resumeiq_analysis.json",

        mime="application/json"
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    f"ResumeIQ · Powered by Groq · {MODEL_NAME}"
)
