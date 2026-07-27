from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class DataCategory(str, Enum):
    CONFIRMED_FACT = "Confirmed Fact"
    CLIENT_REPORTED = "Client-Reported"
    AI_INFERENCE = "AI-Generated Inference"
    MISSING = "Missing / Unavailable Information"


class CategorizedValue(BaseModel):
    value: str = Field(description="The extracted insight, metric, or observed behavior.")
    category: DataCategory = Field(description="Epistemic classification of this specific insight.")
    reasoning: Optional[str] = Field(None, description="Short justification for why this category was assigned.")


class MetricOverview(BaseModel):
    nutrition_adherence: CategorizedValue = Field(description="Food tracking, meal quality, timing, and macro observations.")
    exercise_steps: CategorizedValue = Field(description="Activity level, daily step counts, workouts, or general movement.")
    sleep: CategorizedValue = Field(description="Sleep duration, rest quality, and sleep patterns.")
    water_intake: CategorizedValue = Field(description="Daily fluid intake details.")
    symptoms_stress: CategorizedValue = Field(description="Physical symptoms (e.g., acidity, bloating) and mental stress levels.")


class QualitativeInsights(BaseModel):
    engagement_level: CategorizedValue = Field(description="Client responsiveness, motivation, and compliance.")
    key_barriers: CategorizedValue = Field(description="Primary obstacles (e.g., work pressure, lack of time, routine disruptions).")
    pending_actions: CategorizedValue = Field(description="Tasks promised by client or coach that remain open.")
    risk_attention_flags: CategorizedValue = Field(description="Safety warnings, extreme fatigue, micro-sleeping, or urgent behavioral risks.")


class EvidenceCitation(BaseModel):
    insight_key: str = Field(description="The category or topic this quote supports (e.g., 'Sleep', 'Key Barriers').")
    exact_quote: str = Field(description="Exact verbatim quote from the transcript.")
    day: str = Field(description="Associated day identifier (e.g., 'Day 1', 'Day 7').")

    # --- Populated by our code AFTER the LLM call, never by the LLM itself. ---
    # This is what actually makes "exact_quote" trustworthy: we independently
    # check it against the source transcript rather than taking the model's
    # word for it. See verification.py.
    verified: Optional[bool] = Field(
        default=None,
        description="Set programmatically by verification.py — not requested from the LLM.",
    )
    verification_note: Optional[str] = Field(default=None)


class TokenUsage(BaseModel):
    """Populated programmatically from the LLM response metadata, not by the LLM."""
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None


class ClientIntelligenceReport(BaseModel):
    weekly_summary: str = Field(description="A concise 2-3 sentence overview summarizing the client's week.")
    metrics: MetricOverview
    qualitative_insights: QualitativeInsights
    recommended_next_action: str = Field(description="The priority action for the coach to recommend next.")
    evidence_citations: List[EvidenceCitation] = Field(description="Verbatim transcript quotes supporting key findings.")

    # Not requested from the LLM — filled in by analyzer.py after the call.
    token_usage: Optional[TokenUsage] = None