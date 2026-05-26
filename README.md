# 🎯 Project 3: AI Recommendation Logic
**DecodeLabs Industrial Training | Batch 2026 | Artificial Intelligence Track**

## 📌 Overview
A **Content-Based Recommendation Engine** that maps user skills to optimal tech career paths. Built strictly on the **IPO Framework** (Input → Process → Output), this project implements vector mapping, **TF-IDF weighting**, **Cosine Similarity**, and a 4-step ranking pipeline to transform qualitative preferences into ranked, quantitative recommendations.

## ✅ PDF-Aligned Requirements
- ✅ Capture user input via onboarding survey (bypasses Cold Start problem)
- ✅ Transform qualitative tags into numerical TF-IDF vectors
- ✅ Apply Cosine Similarity (orientation-based, magnitude-invariant)
- ✅ Execute 4-step pipeline: Ingestion → Scoring → Sorting → Top-N Filtering
- ✅ Display truncated, high-signal recommendations to prevent choice overload

## 🛠 Tech Stack
- **Language:** Python 3.8+
- **ML/NLP:** Scikit-learn (TfidfVectorizer, cosine_similarity)
- **Data & UI:** Pandas, NumPy, Streamlit
- **Core Concepts:** Content-Based Filtering, Vector Space Model, TF-IDF, Cosine Similarity, IPO Architecture

## 🚀 Setup & Run
```bash
pip install -r requirements.txt
streamlit run main.py