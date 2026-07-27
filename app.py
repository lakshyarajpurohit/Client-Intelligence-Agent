import json

import streamlit as st
from pypdf import PdfReader

from schema import DataCategory
from analyzer import analyze_transcript
from verification import verification_summary
from telemetry import extract_daily_metrics, summarize_telemetry

# Page Setup
st.set_page_config(
    page_title="Client Intelligence Dashboard | AI Coach System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for UI Polishing
st.markdown("""
<style>
    .metric-card {
        background-color: #1E222A;
        border-radius: 10px;
        padding: 16px;
        border: 1px solid #2E3440;
        margin-bottom: 15px;
    }
    .badge-fact {
        background-color: #1b4332;
        color: #52b788;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .badge-reported {
        background-color: #4a3b00;
        color: #ffd166;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .badge-inference {
        background-color: #0c3b5e;
        color: #4cc9f0;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .badge-missing {
        background-color: #2b2d42;
        color: #8d99ae;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .badge-verified {
        background-color: #1b4332; color: #52b788;
        padding: 3px 9px; border-radius: 10px; font-size: 0.75rem; font-weight: 600;
    }
    .badge-unverified {
        background-color: #4a1c1c; color: #ff6b6b;
        padding: 3px 9px; border-radius: 10px; font-size: 0.75rem; font-weight: 600;
    }
    .telemetry-source {
        font-size: 0.72rem; color: #8d99ae; margin-top: -8px;
    }
</style>
""", unsafe_allow_html=True)

st.title("🩺 AI Client Intelligence Dashboard")
st.caption("Powered by Meta Llama 3.3 70B (Groq Engine) | Epistemic Categorization & Evidence Grounding")

# Sidebar Configuration
with st.sidebar:
    st.header("📌 System Info")
    st.markdown("**Engine:** `llama-3.3-70b-versatile`")

    st.divider()
    st.markdown("### Epistemic Legend")
    st.markdown("<span class='badge-fact'>Confirmed Fact</span>", unsafe_allow_html=True)
    st.write("Objective telemetry / explicit numbers.")

    st.markdown("<span class='badge-reported'>Client-Reported</span>", unsafe_allow_html=True)
    st.write("Subjective feelings or self-reported habits.")

    st.markdown("<span class='badge-inference'>AI-Generated Inference</span>", unsafe_allow_html=True)
    st.write("Deductions connecting multiple statements.")

    st.markdown("<span class='badge-missing'>Missing / Unavailable</span>", unsafe_allow_html=True)
    st.write("Essential metrics omitted by client.")

    if "report" in st.session_state:
        usage = st.session_state["report"].token_usage
        if usage and usage.total_tokens:
            st.divider()
            st.markdown("### Run Cost")
            st.caption(f"Input: {usage.input_tokens} · Output: {usage.output_tokens} · Total: {usage.total_tokens} tokens")

# File Uploader and Text Input
uploaded_file = st.file_uploader("Upload Client Conversation PDF or TXT", type=["pdf", "txt"])

raw_text = ""
if uploaded_file is not None:
    if uploaded_file.name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        for page in reader.pages:
            raw_text += (page.extract_text() or "") + "\n"
    else:
        raw_text = uploaded_file.read().decode("utf-8")

transcript = st.text_area(
    "Raw Chat Logs (Day 1 - Day 8)",
    value=raw_text,
    height=180,
    placeholder="Paste or upload conversation transcript..."
)


def render_category_badge(category: DataCategory):
    badge_classes = {
        DataCategory.CONFIRMED_FACT: "badge-fact",
        DataCategory.CLIENT_REPORTED: "badge-reported",
        DataCategory.AI_INFERENCE: "badge-inference",
        DataCategory.MISSING: "badge-missing"
    }
    css_class = badge_classes.get(category, "badge-missing")
    return f"<span class='{css_class}'>{category.value}</span>"


# ---------------------------------------------------------------------------
# Per-section human review state. Every metric/insight gets its own
# Approve / Edit / Reject instead of one status for the whole report — a
# coach might trust the sleep reading but want to correct the barrier note,
# and the review trail should reflect that granularity.
# ---------------------------------------------------------------------------
REVIEW_KEYS = [
    "nutrition_adherence", "exercise_steps", "sleep", "water_intake", "symptoms_stress",
    "engagement_level", "key_barriers", "pending_actions", "risk_attention_flags",
    "recommended_next_action",
]

if "review_state" not in st.session_state:
    st.session_state.review_state = {k: {"status": "Pending Review", "note": ""} for k in REVIEW_KEYS}
if "editing_key" not in st.session_state:
    st.session_state.editing_key = None


def render_review_controls(key: str, current_value: str = ""):
    state = st.session_state.review_state[key]
    c1, c2, c3, c4 = st.columns([1, 1, 1, 2])
    if c1.button("✅ Approve", key=f"approve_{key}"):
        state["status"] = "Approved"
        st.session_state.editing_key = None
        st.rerun()
    if c2.button("✏️ Edit", key=f"edit_{key}"):
        st.session_state.editing_key = key
        st.rerun()
    if c3.button("❌ Reject", key=f"reject_{key}"):
        state["status"] = "Rejected"
        st.session_state.editing_key = None
        st.rerun()
    c4.caption(f"Status: **{state['status']}**")

    if st.session_state.editing_key == key:
        note = st.text_area("Coach correction / note", value=state["note"] or current_value, key=f"note_{key}")
        if st.button("💾 Save edit", key=f"save_{key}"):
            state["note"] = note
            state["status"] = "Edited"
            st.session_state.editing_key = None
            st.rerun()


# Trigger Analysis
if st.button("🚀 Run Intelligence Analysis", type="primary"):
    if not transcript.strip():
        st.error("Please upload or paste a valid conversation transcript.")
    else:
        with st.spinner("Extracting metrics, classifying evidence, and generating report..."):
            try:
                report = analyze_transcript(transcript)
                st.session_state["report"] = report
                st.session_state["transcript_used"] = transcript
                st.session_state.review_state = {k: {"status": "Pending Review", "note": ""} for k in REVIEW_KEYS}
                st.success("Analysis Generated Successfully!")
            except Exception as e:
                st.error(f"Execution Error: {str(e)}")

# Display Intelligence Dashboard
if "report" in st.session_state:
    report = st.session_state["report"]
    transcript_used = st.session_state.get("transcript_used", transcript)

    st.divider()

    # Executive Summary Card
    st.subheader("📋 Executive Summary")
    st.info(report.weekly_summary)

    # --- Telemetry Summary: computed deterministically from the transcript, ---
    # --- never LLM-generated, so it can't drift from what was actually logged.
    st.subheader("📈 Telemetry Summary")
    st.caption(
        "Computed directly from explicit numbers in the transcript via regex — "
        "not model-generated, so these figures can't be hallucinated."
    )
    daily = extract_daily_metrics(transcript_used)
    summary = summarize_telemetry(daily)

    t1, t2, t3, t4 = st.columns(4)
    with t1:
        if summary["avg_sleep_hours"] is not None:
            st.metric("Avg Sleep (logged days)", f"{summary['avg_sleep_hours']} hrs")
            st.markdown(
                f"<div class='telemetry-source'>{summary['sleep_days_logged']}/{summary['total_days']} days logged</div>",
                unsafe_allow_html=True,
            )
        else:
            st.metric("Avg Sleep", "No data logged")
    with t2:
        if summary["peak_water_litres"] is not None:
            st.metric("Peak Water Intake", f"{summary['peak_water_litres']} L")
            st.markdown(
                f"<div class='telemetry-source'>{summary['water_days_logged']}/{summary['total_days']} days logged</div>",
                unsafe_allow_html=True,
            )
        else:
            st.metric("Peak Water Intake", "No data logged")
    with t3:
        if summary["peak_steps"] is not None:
            st.metric("Peak Daily Steps", f"{summary['peak_steps']:,}")
            st.markdown(
                f"<div class='telemetry-source'>{summary['steps_days_logged']}/{summary['total_days']} days logged</div>",
                unsafe_allow_html=True,
            )
        else:
            st.metric("Peak Daily Steps", "No data logged")
    with t4:
        st.metric("Symptom-Flagged Days", summary["symptom_day_fraction"])
        st.markdown(
            "<div class='telemetry-source'>days mentioning acidity/bloating/stress/fatigue</div>",
            unsafe_allow_html=True,
        )

    st.divider()

    # Citation verification rollup
    v = verification_summary(report)
    if v["total"] > 0:
        vc1, vc2 = st.columns([1, 3])
        vc1.metric("Citations Verified", f"{v['verified']}/{v['total']}")
        if v["unverified"] > 0:
            vc2.warning(
                f"{v['unverified']} citation(s) could not be independently confirmed against "
                "the source transcript. Check them in the Grounding section before approving."
            )
        else:
            vc2.success("Every citation was independently confirmed against the source transcript.")

    # Key Metrics Grid
    st.subheader("📊 Quantitative Health Telemetry")
    m1, m2, m3 = st.columns(3)

    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <h4>🥗 Nutrition Adherence</h4>
            <p>{report.metrics.nutrition_adherence.value}</p>
            {render_category_badge(report.metrics.nutrition_adherence.category)}
        </div>
        """, unsafe_allow_html=True)
        render_review_controls("nutrition_adherence", report.metrics.nutrition_adherence.value)

        st.markdown(f"""
        <div class="metric-card">
            <h4>💧 Water Intake</h4>
            <p>{report.metrics.water_intake.value}</p>
            {render_category_badge(report.metrics.water_intake.category)}
        </div>
        """, unsafe_allow_html=True)
        render_review_controls("water_intake", report.metrics.water_intake.value)

    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <h4>🚶 Steps & Physical Movement</h4>
            <p>{report.metrics.exercise_steps.value}</p>
            {render_category_badge(report.metrics.exercise_steps.category)}
        </div>
        """, unsafe_allow_html=True)
        render_review_controls("exercise_steps", report.metrics.exercise_steps.value)

        st.markdown(f"""
        <div class="metric-card">
            <h4>😴 Sleep Duration & Quality</h4>
            <p>{report.metrics.sleep.value}</p>
            {render_category_badge(report.metrics.sleep.category)}
        </div>
        """, unsafe_allow_html=True)
        render_review_controls("sleep", report.metrics.sleep.value)

    with m3:
        st.markdown(f"""
        <div class="metric-card">
            <h4>⚠️ Symptoms & Physiological Stress</h4>
            <p>{report.metrics.symptoms_stress.value}</p>
            {render_category_badge(report.metrics.symptoms_stress.category)}
        </div>
        """, unsafe_allow_html=True)
        render_review_controls("symptoms_stress", report.metrics.symptoms_stress.value)

    st.divider()

    # Qualitative Insights & Flags
    st.subheader("🧠 Qualitative Insights & Risk Flags")
    q1, q2 = st.columns(2)

    with q1:
        st.markdown("#### **Engagement Level**")
        st.write(report.qualitative_insights.engagement_level.value)
        st.markdown(render_category_badge(report.qualitative_insights.engagement_level.category), unsafe_allow_html=True)
        render_review_controls("engagement_level", report.qualitative_insights.engagement_level.value)
        st.write("")

        st.markdown("#### **Key Barriers**")
        st.write(report.qualitative_insights.key_barriers.value)
        st.markdown(render_category_badge(report.qualitative_insights.key_barriers.category), unsafe_allow_html=True)
        render_review_controls("key_barriers", report.qualitative_insights.key_barriers.value)

    with q2:
        st.markdown("#### **Pending Actions**")
        st.write(report.qualitative_insights.pending_actions.value)
        st.markdown(render_category_badge(report.qualitative_insights.pending_actions.category), unsafe_allow_html=True)
        render_review_controls("pending_actions", report.qualitative_insights.pending_actions.value)
        st.write("")

        st.markdown("#### **🚨 Risk / Attention Flags**")
        st.write(report.qualitative_insights.risk_attention_flags.value)
        st.markdown(render_category_badge(report.qualitative_insights.risk_attention_flags.category), unsafe_allow_html=True)
        render_review_controls("risk_attention_flags", report.qualitative_insights.risk_attention_flags.value)

    st.divider()

    # Grounded Evidence Section — now with independent verification per quote.
    st.subheader("🔍 Grounding Supporting Evidence")
    for cite in report.evidence_citations:
        badge_html = (
            '<span class="badge-verified">✅ Verified</span>'
            if cite.verified
            else '<span class="badge-unverified">⚠️ Unverified</span>'
        )
        with st.expander(f"📍 [{cite.day}] Supporting Quote for: {cite.insight_key}"):
            st.markdown(badge_html, unsafe_allow_html=True)
            st.markdown(f"> *\"{cite.exact_quote}\"*")
            st.caption(cite.verification_note)

    st.divider()

    # Recommended action review
    st.subheader("🧑‍🏫 Recommended Next Action")
    st.markdown(f"**AI Recommended Next Action:** {report.recommended_next_action}")
    render_review_controls("recommended_next_action", report.recommended_next_action)

    st.divider()

    # Review rollup + export
    statuses = [s["status"] for s in st.session_state.review_state.values()]
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Reviewed", f"{sum(s != 'Pending Review' for s in statuses)}/{len(statuses)}")
    r2.metric("Approved", statuses.count("Approved"))
    r3.metric("Edited", statuses.count("Edited"))
    r4.metric("Rejected", statuses.count("Rejected"))

    export_payload = {
        "report": json.loads(report.model_dump_json()),
        "telemetry": summary,
        "review_state": st.session_state.review_state,
    }
    st.download_button(
        label="📥 Export Final Structured Report (JSON)",
        data=json.dumps(export_payload, indent=2),
        file_name="client_intelligence_report.json",
        mime="application/json",
    )