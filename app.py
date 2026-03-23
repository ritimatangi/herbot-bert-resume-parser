"""
app.py – Streamlit UI for HerBOT Resume Parser & Candidate Shortlisting System.

Run with:
    streamlit run app.py

Features:
    1. Upload resumes (PDF, DOCX, JPG, JPEG, PNG).
    2. Parse and extract structured candidate data via BERT NER.
    3. Score candidates on a 0-100 scale.
    4. View and download the candidate database (CSV).
    5. Filter candidates by skill (with semantic synonym expansion).
    6. Match candidates against a job description.
"""

import os
import tempfile

import streamlit as st
import pandas as pd

from utils.parser import parse_resume, load_candidates, CSV_COLUMNS
from utils.matching import (
    filter_candidates_by_skill,
    rank_candidates_by_skill_match,
    semantic_skill_expand,
    shortlist_by_job_description,
    load_synonyms,
)
from utils.helpers import safe_split_skills


# ===========================================================================
# Page configuration
# ===========================================================================
st.set_page_config(
    page_title="HerBOT – Resume Parser",
    page_icon="🤖",
    layout="wide",
)

# ===========================================================================
# Custom CSS for a clean look
# ===========================================================================
st.markdown("""
<style>
    .main-title  { font-size: 2.2rem; font-weight: 700; color: #2E86AB; }
    .sub-title   { font-size: 1.1rem; color: #555; margin-bottom: 1.5rem; }
    .score-card  { background: #f0f7ff; padding: 1rem; border-radius: 10px;
                   border-left: 5px solid #2E86AB; margin-bottom: 1rem; }
</style>
""", unsafe_allow_html=True)


# ===========================================================================
# Header
# ===========================================================================
st.markdown('<p class="main-title">🤖 HerBOT – Resume Parser & Candidate Shortlisting System</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">'
    'Upload resumes in PDF, DOCX, or image format. The system extracts structured '
    'candidate data using BERT NER, scores resumes, and supports skill-based '
    'shortlisting and job description matching.'
    '</p>',
    unsafe_allow_html=True,
)

st.divider()


# ===========================================================================
# Sidebar
# ===========================================================================
with st.sidebar:
    st.header("📂 Upload & Controls")

    uploaded_file = st.file_uploader(
        "Upload a Resume",
        type=["pdf", "docx", "jpg", "jpeg", "png"],
        help="Supported formats: PDF, DOCX, JPG, JPEG, PNG",
    )

    parse_btn = st.button("🔍 Parse Resume", type="primary", use_container_width=True)

    st.divider()

    st.header("🔎 Skill Search")
    skill_query = st.text_input(
        "Enter a skill to filter candidates",
        placeholder="e.g. Python, ML, NLP",
    )

    st.divider()

    st.header("📋 Job Description Match")
    jd_text = st.text_area(
        "Paste a Job Description",
        placeholder="Paste the job description here to find best-matching candidates...",
        height=150,
    )

    st.divider()

    # Download CSV button
    csv_path = "output.csv"
    if os.path.isfile(csv_path):
        with open(csv_path, "rb") as f:
            st.download_button(
                "⬇️ Download Candidate CSV",
                data=f,
                file_name="candidates.csv",
                mime="text/csv",
                use_container_width=True,
            )


# ===========================================================================
# Check if model is available
# ===========================================================================
model_available = os.path.isdir("models/") and os.path.isfile("models/label_map.json")


# ===========================================================================
# Section 1 – Parse Resume
# ===========================================================================
if parse_btn:
    if uploaded_file is None:
        st.error("⚠️ Please upload a resume file first.")
    elif not model_available:
        st.error(
            "🚫 NER model not found!  \n"
            "Please train the model first by running:  \n"
            "```\npython train.py\n```"
        )
    else:
        # Save uploaded file to a temporary location
        suffix = os.path.splitext(uploaded_file.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        try:
            with st.spinner("Parsing resume... This may take a moment."):
                result = parse_resume(tmp_path, csv_path=csv_path)

            st.success("✅ Resume parsed and saved successfully!")

            # --- Display extracted data ---
            st.subheader("📄 Extracted Candidate Data")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"**Name:** {result.get('Name', 'N/A')}")
                st.markdown(f"**Email:** {result.get('Email', 'N/A')}")
                st.markdown(f"**Degree:** {result.get('Degree', 'N/A')}")
                st.markdown(f"**Company:** {result.get('Company', 'N/A')}")
            with col2:
                st.markdown(f"**Experience:** {result.get('Experience', 'N/A')}")
                st.markdown(f"**Skills:** {result.get('Skills', 'N/A')}")
                st.markdown(f"**Projects:** {result.get('Projects', 'N/A')}")
                st.markdown(f"**Source File:** {result.get('SourceFile', 'N/A')}")

            # --- Score card ---
            breakdown = result.get("_score_breakdown", {})
            st.subheader("📊 Resume Score")
            st.markdown(
                f'<div class="score-card">'
                f'<h2 style="margin:0; color:#2E86AB;">{breakdown.get("total_score", 0)} / 100</h2>'
                f'<p style="margin:0.3rem 0 0 0;">'
                f'Skills: {breakdown.get("skill_score", 0)} &nbsp;|&nbsp; '
                f'Degree: {breakdown.get("degree_score", 0)} &nbsp;|&nbsp; '
                f'Experience: {breakdown.get("experience_score", 0)}'
                f'</p></div>',
                unsafe_allow_html=True,
            )

        except FileNotFoundError as e:
            st.error(f"🚫 {e}")
        except ValueError as e:
            st.error(f"⚠️ {e}")
        except Exception as e:
            st.error(f"❌ An unexpected error occurred: {e}")
        finally:
            # Clean up temp file
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


# ===========================================================================
# Section 2 – Candidate Database
# ===========================================================================
st.divider()
st.subheader("👥 Candidate Database")

df = load_candidates(csv_path)

if df.empty:
    st.info("No candidates parsed yet. Upload and parse a resume to get started.")
else:
    st.dataframe(df, use_container_width=True)
    st.caption(f"Total candidates: {len(df)}")


# ===========================================================================
# Section 3 – Skill Filter
# ===========================================================================
if skill_query and not df.empty:
    st.divider()
    st.subheader(f"🎯 Candidates matching skill: \"{skill_query}\"")

    synonyms_dict = load_synonyms()
    expanded = semantic_skill_expand(skill_query, synonyms_dict)

    with st.expander("ℹ️ Expanded search terms (semantic matching)"):
        st.write(", ".join(expanded))

    filtered = filter_candidates_by_skill(df, skill_query)

    if filtered.empty:
        st.warning(f"No candidates found with skill '{skill_query}' or its synonyms.")
    else:
        ranked = rank_candidates_by_skill_match(filtered, expanded)
        st.dataframe(ranked, use_container_width=True)
        st.caption(f"Matching candidates: {len(ranked)}")


# ===========================================================================
# Section 4 – Job Description Matching
# ===========================================================================
if jd_text and not df.empty:
    st.divider()
    st.subheader("📋 Job Description Match Results")

    jd_results = shortlist_by_job_description(df, jd_text)

    if jd_results.empty:
        st.warning("No candidates available for JD matching.")
    else:
        # Show only candidates with a score > 0
        matched = jd_results[jd_results["JDMatchScore"] > 0]
        if matched.empty:
            st.info("No candidates have matching skills for this job description.")
        else:
            st.dataframe(matched, use_container_width=True)
            st.caption(f"Candidates ranked by JD match score (best first).")


# ===========================================================================
# Footer
# ===========================================================================
st.divider()
st.markdown(
    "<p style='text-align:center; color:#aaa; font-size:0.85rem;'>"
    "HerBOT – NLP-Based Resume Parser &amp; Candidate Shortlisting System &nbsp;|&nbsp; "
    "Built with Streamlit, HuggingFace Transformers, and BERT"
    "</p>",
    unsafe_allow_html=True,
)
