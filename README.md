# 🩺 GenAI Client Intelligence Dashboard

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B.svg)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-Structured%20Outputs-000000.svg)](https://www.langchain.com/)
[![Groq](https://img.shields.io/badge/Groq-Llama--3.3--70B-orange.svg)](https://groq.com/)

An intelligent health & wellness dashboard that analyzes unstructured, multi-day client-coach conversation logs and synthesizes actionable intelligence. Built with **Meta Llama 3.3 70B** on **Groq LPU**, **LangChain**, and **Streamlit**.

---

## 🌟 Key Product & Technical Features

### 1. Epistemic Data Categorization

To prevent misinterpreting client statements, every insight is classified into one of four epistemic categories:

- 🟢 **Confirmed Fact**: Quantifiable telemetry explicitly stated in transcripts.
- 🟡 **Client-Reported**: Subjective statements, physical symptoms, or unverified claims.
- 🔵 **AI-Generated Inference**: Deductions correlating multiple client statements.
- ⚪ **Missing / Unavailable**: Important health metrics omitted from logs.

### 2. Hallucination Control & Independent Quote Verification (`verification.py`)

Asking an LLM for a verbatim quote does not guarantee accuracy. This platform features an independent Python string-verification layer that checks every extracted quote against the raw transcript:

- **Exact Matching**: Identifies verbatim transcript excerpts.
- **Fuzzy Matching**: Detects minor edits or missing words (`difflib` sequence matching).
- **Verification Badging**: Visually flags unconfirmed citations as `⚠️ Unverified` before coach approval.

### 3. Deterministic Telemetry Engine (`telemetry.py`)

Hard telemetry numbers (Sleep hours, Water litres, Step counts, Symptom days) are extracted via deterministic regular expressions rather than LLM generation, ensuring numbers cannot drift or hallucinate.

### 4. Granular Human-in-the-Loop Review System

Coaches retain full control with per-metric review controls (`✅ Approve`, `✏️ Edit`, `❌ Reject`). Edits update the review trail dynamically before exporting.

### 5. Structured Data Export & Observability

- **JSON Export**: Downloads the full audit state (Report, Telemetry, Review Decisions).
- **Token Tracking**: Real-time tracking of input, output, and total token usage per run.
- **LangSmith Ready**: Native support for LLM tracing via environment configuration.

---

## 📁 Repository Structure

```text
client-intelligence-agent/
│
├── .env.example        # Environment variable template
├── .gitignore          # Prevents sensitive file commits
├── requirements.txt    # Python dependencies
├── README.md           # Documentation
│
├── app.py              # Streamlit UI & Granular Human Review Pipeline
├── analyzer.py         # Groq LLM Invocation & Structured Output Chain
├── schema.py           # Pydantic Schemas & Epistemic Enums
├── telemetry.py        # Deterministic Regex Telemetry Engine
└── verification.py     # Independent String Matcher for Evidence Quotes
```

---

# 🚀 Quickstart Guide

## 1. Clone the Repository & Setup Environment

```bash
git clone https://github.com/your-username/client-intelligence-agent.git
cd client-intelligence-agent

# Create virtual environment
python -m venv .venv

# Activate environment
# macOS/Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 2. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=gsk_your_actual_groq_api_key_here

# Optional LangSmith Tracing
LANGCHAIN_API_KEY=your_langchain_key_here
```

---

## 3. Run the Streamlit Dashboard

```bash
streamlit run app.py
```

---

# ⚙️ Deploying to Streamlit Community Cloud

1. Push your repository to GitHub (ensure `.env` is listed in `.gitignore`).

2. Log into Streamlit Community Cloud and create a new app pointing to `app.py`.

3. In **App Settings → Secrets**, add your API key:

```toml
GROQ_API_KEY = "gsk_your_actual_groq_api_key_here"
```

4. Click **Deploy**.

---

# 📄 JSON Output Schema (`schema.py`)

```json
{
  "weekly_summary": "string",
  "metrics": {
    "nutrition_adherence": { "value": "string", "category": "Confirmed Fact | Client-Reported | AI-Generated Inference | Missing / Unavailable Information" },
    "exercise_steps": { "value": "string", "category": "..." },
    "sleep": { "value": "string", "category": "..." },
    "water_intake": { "value": "string", "category": "..." },
    "symptoms_stress": { "value": "string", "category": "..." }
  },
  "qualitative_insights": {
    "engagement_level": { "value": "string", "category": "..." },
    "key_barriers": { "value": "string", "category": "..." },
    "pending_actions": { "value": "string", "category": "..." },
    "risk_attention_flags": { "value": "string", "category": "..." }
  },
  "recommended_next_action": "string",
  "evidence_citations": [
    {
      "insight_key": "string",
      "exact_quote": "string",
      "day": "string",
      "verified": true,
      "verification_note": "string"
    }
  ]
}
```

---

# 🎯 Architecture Assumptions & Failure Modes

## Key Assumption

Self-reported metrics without smartwatch/telemetry hardware integration default to **Client-Reported** rather than **Confirmed Fact**.

## Mitigated Failure Modes

- **Quote Hallucination:** Intercepted and flagged by `verification.py`.
- **Metric Contamination:** Intercepted by `telemetry.py` regex extraction.
- **Medical Overreach:** Guardrails in system prompts restrict outputs to behavioral and lifestyle coaching.