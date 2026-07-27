import os
from typing import Optional

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from schema import ClientIntelligenceReport, TokenUsage
from verification import verify_report_citations

load_dotenv()


def _get_secret(key: str) -> Optional[str]:
    """Check Streamlit Cloud's secrets manager first, then fall back to a
    local .env / real environment variable. This is what lets the exact same
    code work both on `streamlit run app.py` locally and after deploying to
    Streamlit Community Cloud, where secrets are pasted into the app's
    Settings -> Secrets panel rather than read from a committed .env file."""
    try:
        import streamlit as st
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.getenv(key)


# --- Optional observability: if a LangSmith key is present, turn tracing on. ---
# This costs nothing to leave in, and gives you a real trace of every prompt,
# completion, token count, and latency for every run — the kind of thing an
# interviewer will ask "how would you debug this in production" about, and
# you can just show them instead of describing it.
if _get_secret("LANGCHAIN_API_KEY"):
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_PROJECT", "client-intelligence-agent")

SYSTEM_PROMPT = """You are an expert AI Health & Wellness Intelligence Engine working alongside professional health coaches.
Your role is to analyze multi-day client-coach conversation logs and extract structured clinical and behavioral intelligence.

CRITICAL EPISTEMIC CLASSIFICATION RULES:
Classify EVERY extracted finding into EXACTLY one category:
1. 'Confirmed Fact': Quantifiable objective telemetry or device-verified data explicitly stated (e.g., "Water 4 litres", "Steps 8,000").
2. 'Client-Reported': Subjective statements regarding physical feelings, unverified events, or routine habits (e.g., "Feeling acidity", "Slept poorly", "Eating half of what I used to").
3. 'AI-Generated Inference': Analytical conclusions derived by connecting multiple client statements (e.g., "Work pressure directly correlates with sleep drop and acidity flare-ups").
4. 'Missing / Unavailable Information': Explicit note when essential health metrics are omitted (e.g., "Exact protein macros not tracked").

GROUNDING & SAFETY CONSTRAINTS:
- Do NOT hallucinate or synthesize quotes. Every quote must be verbatim from the text.
- Provide EXACT quotes tagged with the respective Day.
- Do NOT make medical diagnoses. Restrict recommendations strictly to lifestyle, stress management, and routines.
"""


def _build_llm(api_key: str) -> ChatGroq:
    return ChatGroq(
        groq_api_key=api_key,
        model_name="llama-3.3-70b-versatile",
        temperature=0.1,
        max_retries=2,  # transient network/rate-limit errors are retried before we give up
        timeout=60,
    )


def analyze_transcript(transcript: str, groq_api_key: Optional[str] = None) -> ClientIntelligenceReport:
    """
    Invokes Llama 3.3 70B Versatile on Groq using LangChain's structured output,
    then independently verifies every "verbatim" citation against the source
    transcript before returning the report.

    Raises:
        ValueError: missing API key, or the model's output failed schema
                    validation after retries (surfaced clearly instead of a
                    raw SDK traceback).
    """
    api_key = groq_api_key or _get_secret("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ API Key missing! Set GROQ_API_KEY inside your .env file.")

    if not transcript or not transcript.strip():
        raise ValueError("Transcript is empty — nothing to analyze.")

    llm = _build_llm(api_key)

    # include_raw=True gives us both the validated Pydantic object AND the raw
    # AIMessage (for token usage) AND any parsing error explicitly, instead of
    # only getting a bare exception if the model's tool call didn't validate.
    structured_llm = llm.with_structured_output(ClientIntelligenceReport, include_raw=True)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Analyze this conversation transcript and generate the structured report:\n\n{transcript}"},
    ]

    result = structured_llm.invoke(messages)

    if result.get("parsing_error"):
        raise ValueError(
            "The model's response did not match the required schema "
            f"(parsing_error: {result['parsing_error']}). Try running the analysis again."
        )

    report: ClientIntelligenceReport = result["parsed"]
    raw_message = result["raw"]

    usage = getattr(raw_message, "usage_metadata", None) or {}
    report.token_usage = TokenUsage(
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
        total_tokens=usage.get("total_tokens"),
    )

    # Independent grounding check — see verification.py. This is what makes
    # "exact_quote" mean something rather than being an unverified LLM claim.
    report = verify_report_citations(report, transcript)

    return report