# NeuroRoute (SNH-AI-02)

Adaptive AI inference router built with Python, Streamlit, and the OpenAI API.

## Overview
NeuroRoute dynamically selects the execution pathway for each query across three model tiers (`Tier-1: Small-Fast`, `Tier-2: RAG + Medium`, and `Tier-3: Deep + Verifier`) based on prompt complexity, keywords, and input modalities.

## Key Features
- **3-Tier Routing:** Routes lightweight requests to fast models and complex or high-risk requests to deeper models.
- **Local Notes Retrieval (`notes.txt`):** Fetches relevant local notes when retrieval is triggered.
- **Calculator Tool:** Evaluates arithmetic expressions when calculation keywords are detected.
- **Multimodal Support:** Handles optional image inputs and audio transcription.
- **Confidence & Verification:** Auto-escalates low-confidence responses below the threshold and runs a secondary verifier check on heavy/escalated paths.
- **Cost & Latency Tracking:** Logs per-request cost and latency alongside a comparison against a fixed heavy pipeline.



## Setup & Run
```powershell
pip install streamlit openai
$env:OPENAI_API_KEY="your-api-key"
python -m streamlit run app.py
