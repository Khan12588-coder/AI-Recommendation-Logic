import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 🔹 Streamlit Configuration
st.set_page_config(page_title="DecodeLabs P3: AI Recommender", page_icon="🎯", layout="wide")
st.title("🎯 Project 3: AI Recommendation Logic")
st.caption("DecodeLabs AI Training 2026 | Content-Based Filtering | TF-IDF + Cosine Similarity Pipeline")
st.markdown("---")

# 📥 1️⃣ INPUT: Raw Material & Cold Start Bypass
st.header("📥 1. INPUT: User State & Onboarding Survey")
st.info("💡 PDF: 'Bypassing the Cold Start Problem' → Force ingestion via structured onboarding survey.")

# Built-in Tech Stack Dataset (Underscores prevent TF-IDF space-splitting issues)
data = {
    "Job Role": [
        "Data Scientist", "DevOps Engineer", "Backend Developer", "Cloud Architect", 
        "ML Engineer", "Frontend Developer", "Cybersecurity Analyst", "System Administrator", 
        "Full Stack Developer", "Data Analyst"
    ],
    "Skills": [
        "Python SQL ML TensorFlow PyTorch Data_Analysis Statistics",
        "AWS Docker Kubernetes CI_CD Linux Bash Automation Scripting",
        "Java Python SQL APIs REST Microservices Git Spring_Boot",
        "AWS Azure Cloud_Computing Networking Automation Security IaC Terraform",
        "Python ML Deep_Learning TensorFlow PyTorch SQL Data_Engineering MLOps",
        "HTML CSS JavaScript React Vue TypeScript UI_UX Tailwind",
        "Network_Security Cryptography Ethical_Hacking Python Linux Firewalls SIEM",
        "Linux Windows_Server Networking Bash PowerShell ITIL Troubleshooting Active_Directory",
        "JavaScript Python React Node.js SQL Docker AWS Git MongoDB",
        "SQL Python Excel Power_BI Tableau Data_Visualization Pandas NumPy"
    ]
}
df = pd.DataFrame(data)

# Extract & clean unique skills for multiselect
all_skills = sorted(set(" ".join(df["Skills"]).split()))

selected_skills = st.multiselect(
    "🔹 Select your skills/interests (Min 3 required):", 
    options=all_skills, 
    default=["Python", "AWS", "Automation"],  # Fixed: Exact matches from generated options
    max_selections=8
)

if len(selected_skills) < 3:
    st.warning("⚠️ Please select at least 3 skills to bypass the 'Cold Start' problem and generate accurate recommendations.")
    st.stop()

user_profile = " ".join(selected_skills)
st.success(f"✅ User Profile Captured: `{user_profile}`")

# ⚙️ 2️⃣ PROCESS: Vector Mapping → TF-IDF → Cosine Similarity
st.header("⚙️ 2. PROCESS: Similarity Engine")
st.info("📘 Pipeline: Ingestion → Scoring (TF-IDF + Cosine) → Sorting → Filtering (Top-N)")

# Combine user profile with job role skill strings
corpus = [user_profile] + df["Skills"].tolist()

# TF-IDF: Penalizes generic words, rewards specific tags
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(corpus)

# Isolate vectors
user_vector = tfidf_matrix[0:1]
job_vectors = tfidf_matrix[1:]

# Cosine Similarity: Measures orientation, invariant to magnitude
similarity_scores = cosine_similarity(user_vector, job_vectors).flatten()

st.success("✅ TF-IDF Weighted Vectors Generated | Cosine Similarity Computed")

# 📊 3️⃣ OUTPUT: Top-N Ranked Recommendations
st.header("📊 3. OUTPUT: Ranked Career Paths (Top-N List)")
st.info("🎯 PDF: 'Prevent choice overload by truncating to Top-N highest-scoring matches.'")

# Sorting & Filtering Pipeline
ranked_indices = np.argsort(similarity_scores)[::-1]
top_n = 3

recommendations = []
for i in range(top_n):
    idx = ranked_indices[i]
    recommendations.append({
        "🥇 Rank": i + 1,
        "💼 Recommended Role": df.iloc[idx]["Job Role"],
        "📈 Match Score": f"{similarity_scores[idx] * 100:.1f}%",
        "🛠 Required Skills": df.iloc[idx]["Skills"]
    })

rec_df = pd.DataFrame(recommendations)
st.dataframe(rec_df, hide_index=True, use_container_width=True)

# 📈 Diagnostic Visualization
st.subheader("🔍 Similarity Distribution (All Roles)")
fig_df = pd.DataFrame({"Job Role": df["Job Role"], "Score (%)": similarity_scores * 100})
st.bar_chart(fig_df.set_index("Job Role"))

st.markdown("---")
st.caption("🚀 DecodeLabs AI Industrial Training 2026 | Project 3 Complete | Content-Based Recommendation Engine")