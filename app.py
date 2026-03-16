"""
🛡️ FakeGuard — AI Fake Review & Spam Detector
Entry point. All ML logic lives in src/components/ and src/pipeline/.

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""

import time
import pandas as pd
import streamlit as st

from src.components.data_ingestion import DataIngestion
from src.pipeline.predict_pipeline import PredictPipeline
from src.pipeline.train_pipeline import TrainPipeline
from src.logger import logger

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="FakeGuard — Review Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background-color: #0d1117; }
    .block-container { padding: 2rem 2rem 1rem; }

    .score-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 18px 20px;
        text-align: center;
    }
    .score-card .label { font-size: 12px; color: #8b949e; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 6px; }
    .score-card .value { font-size: 32px; font-weight: 800; }
    .score-card .sublabel { font-size: 12px; color: #8b949e; margin-top: 4px; }

    .verdict { border-radius: 12px; padding: 16px 24px; margin: 16px 0; font-size: 20px; font-weight: 700; }
    .verdict-fake  { background: #2d1b1b; border: 1px solid #f85149; color: #f85149; }
    .verdict-spam  { background: #2b1e0e; border: 1px solid #e3b341; color: #e3b341; }
    .verdict-clean { background: #0d2318; border: 1px solid #3fb950; color: #3fb950; }

    .flag-spam    { display: inline-block; background: #2b1e0e; border: 1px solid #e3b34155; color: #e3b341; padding: 3px 10px; border-radius: 20px; font-size: 12px; margin: 3px; }
    .flag-fake    { display: inline-block; background: #2d1b1b; border: 1px solid #f8514955; color: #f87171; padding: 3px 10px; border-radius: 20px; font-size: 12px; margin: 3px; }
    .flag-anomaly { display: inline-block; background: #1a1f3a; border: 1px solid #79c0ff55; color: #79c0ff; padding: 3px 10px; border-radius: 20px; font-size: 12px; margin: 3px; }
    .flag-both    { display: inline-block; background: #2a1a2e; border: 1px solid #d2a8ff55; color: #d2a8ff; padding: 3px 10px; border-radius: 20px; font-size: 12px; margin: 3px; }

    .section-title { color: #8b949e; font-size: 11px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; margin-bottom: 10px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

ingestion = DataIngestion()
DEMO_REVIEWS = ingestion.get_demo_reviews()
SAMPLE_HISTORY = ingestion.get_sample_history()

with st.sidebar:
    st.markdown("## 🛡️ FakeGuard")
    st.markdown("<span style='color:#8b949e;font-size:13px'>Review Integrity System</span>", unsafe_allow_html=True)
    st.divider()

    st.markdown("### ⚡ Load Demo")
    demo_choice = st.selectbox("Pick a sample review:", list(DEMO_REVIEWS.keys()))
    load_demo = st.button("Load Demo", use_container_width=True, type="primary")

    st.divider()
    st.markdown("### ⚙️ Settings")
    include_history = st.checkbox(
        "Simulate reviewer history", value=False,
        help="Adds 5 fake past reviews to trigger behavioral anomaly checks"
    )
    threshold_fake = st.slider("Fake threshold", 0.3, 0.9, 0.55, 0.05)
    threshold_spam = st.slider("Spam threshold", 0.3, 0.9, 0.60, 0.05)

    st.divider()
    st.markdown("""
    <div style='font-size:12px;color:#8b949e;line-height:1.8'>
    <b>Pipeline</b><br>
    → <code>DataIngestion</code><br>
    → <code>DataTransformation</code><br>
    → <code>ModelTrainer</code><br><br>
    <b>Detection checks</b><br>
    • Spam pattern matching<br>
    • Fake language detection<br>
    • Sentiment analysis (VADER)<br>
    • Sentiment-rating mismatch<br>
    • Vocabulary diversity<br>
    • Behavioral anomaly<br>
    • Review velocity<br>
    • Text similarity (Jaccard)
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN — SINGLE REVIEW
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("# 🛡️ Fake Review & Spam Detector")
st.markdown("<p style='color:#8b949e;margin-top:-8px'>Paste any product review to analyze it with NLP + behavioral anomaly detection.</p>", unsafe_allow_html=True)

if "review_text" not in st.session_state:
    st.session_state.review_text = ""
if "review_rating" not in st.session_state:
    st.session_state.review_rating = 5

if load_demo:
    demo = DEMO_REVIEWS[demo_choice]
    st.session_state.review_text = demo["text"]
    st.session_state.review_rating = demo["rating"]

col_text, col_meta = st.columns([3, 1])
with col_text:
    review_text = st.text_area(
        "Review text",
        value=st.session_state.review_text,
        height=150,
        placeholder="Paste a product review here...",
        label_visibility="collapsed",
    )
with col_meta:
    rating = st.selectbox(
        "Star rating",
        options=[1, 2, 3, 4, 5],
        index=st.session_state.review_rating - 1,
        format_func=lambda x: "⭐" * x + f"  ({x}★)",
    )
    st.text_input("Product ID (optional)", placeholder="PROD-001")
    st.text_input("Reviewer ID (optional)", placeholder="USR-042")

analyze_btn = st.button("🔍 Analyze Review", type="primary", use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# RESULTS
# ─────────────────────────────────────────────────────────────────────────────

def score_color(p):
    if p > 0.65: return "#f85149"
    if p > 0.35: return "#e3b341"
    return "#3fb950"


if analyze_btn and review_text.strip():
    with st.spinner("Running detection pipeline..."):
        time.sleep(0.4)
        history = SAMPLE_HISTORY if include_history else []

        # ← PredictPipeline wires together DataTransformation + ModelTrainer
        pipeline = PredictPipeline(
            fake_threshold=threshold_fake,
            spam_threshold=threshold_spam,
        )
        result = pipeline.predict(review_text, rating, history)
        logger.info(f"UI result: verdict={result['verdict']}")

    st.divider()

    # Verdict banner
    v = result["verdict"]
    banner_class = "verdict-fake" if "FAKE" in v else "verdict-spam" if "SPAM" in v else "verdict-clean"
    st.markdown(
        f'<div class="verdict {banner_class}">{result["verdict_color"]} &nbsp; {v}</div>',
        unsafe_allow_html=True,
    )

    # Score cards
    c1, c2, c3, c4 = st.columns(4)
    for col, label, val, sublabel in [
        (c1, "FAKE SCORE",    result["fake_prob"],      f"threshold: {threshold_fake:.0%}"),
        (c2, "SPAM SCORE",    result["spam_prob"],      f"threshold: {threshold_spam:.0%}"),
        (c3, "ANOMALY SCORE", result["anomaly_score"],  "behavioral"),
        (c4, "SENTIMENT",     result["sentiment_score"], result["sentiment_label"]),
    ]:
        display_val = f"{val*100:.0f}%" if label != "SENTIMENT" else f"{val:+.2f}"
        color = (
            score_color(abs(val)) if label != "SENTIMENT"
            else ("#3fb950" if val > 0.05 else "#f85149" if val < -0.05 else "#8b949e")
        )
        col.markdown(f"""
        <div class="score-card">
            <div class="label">{label}</div>
            <div class="value" style="color:{color}">{display_val}</div>
            <div class="sublabel">{sublabel}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Progress bars
    st.markdown('<div class="section-title">Score Breakdown</div>', unsafe_allow_html=True)
    cols = st.columns(3)
    for col, label, val in [
        (cols[0], "Fake Probability",   result["fake_prob"]),
        (cols[1], "Spam Probability",   result["spam_prob"]),
        (cols[2], "Behavioral Anomaly", result["anomaly_score"]),
    ]:
        with col:
            st.markdown(f"<span style='font-size:12px;color:#8b949e'>{label}</span>", unsafe_allow_html=True)
            st.progress(val)

    # Flags
    if result["flags"]:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-title">Detection Flags</div>', unsafe_allow_html=True)
        flag_html = ""
        for ftype, msg in result["flags"]:
            icon = {"spam": "⚠️", "fake": "🚫", "anomaly": "📊", "both": "⚑"}.get(ftype, "•")
            flag_html += f'<span class="flag-{ftype}">{icon} {msg}</span>'
        st.markdown(flag_html, unsafe_allow_html=True)
    else:
        st.success("✅ No suspicious flags detected.")

    # Detail expander
    with st.expander("📊 Full Analysis Details"):
        col_a, col_b = st.columns(2)
        stats = result["text_stats"]
        with col_a:
            st.markdown("**Text Statistics**")
            st.dataframe(pd.DataFrame({
                "Metric": ["Word count", "Character count", "Sentences",
                           "Exclamation marks", "Caps ratio", "Vocabulary diversity (TTR)"],
                "Value": [
                    stats["word_count"], stats["char_count"], stats["sentence_count"],
                    stats["excl_marks"],
                    f"{stats['caps_ratio']:.1%}",
                    f"{stats['ttr']:.2f}",
                ]
            }), hide_index=True, use_container_width=True)
        with col_b:
            st.markdown("**ML Scores**")
            st.dataframe(pd.DataFrame({
                "Model Output": ["Fake probability", "Spam probability", "Anomaly score",
                                 "Sentiment score", "Sentiment label"],
                "Value": [
                    f"{result['fake_prob']:.3f}",
                    f"{result['spam_prob']:.3f}",
                    f"{result['anomaly_score']:.3f}",
                    f"{result['sentiment_score']:.3f}",
                    result["sentiment_label"],
                ]
            }), hide_index=True, use_container_width=True)

elif analyze_btn and not review_text.strip():
    st.warning("Please enter a review text to analyze.")


# ─────────────────────────────────────────────────────────────────────────────
# BATCH ANALYZER
# ─────────────────────────────────────────────────────────────────────────────

st.divider()
st.markdown("## 📋 Batch Analyzer")
st.markdown("<p style='color:#8b949e;font-size:13px'>Upload a CSV with columns: <code>text</code>, <code>rating</code></p>", unsafe_allow_html=True)

col_upload, col_sample = st.columns([2, 1])
with col_upload:
    uploaded = st.file_uploader("Upload CSV", type=["csv"], label_visibility="collapsed")
with col_sample:
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("📥 Generate Sample CSV"):
        sample_df = pd.DataFrame([
            {"text": v["text"], "rating": v["rating"]}
            for v in DEMO_REVIEWS.values()
        ])
        st.download_button(
            "⬇️ Download Sample", sample_df.to_csv(index=False).encode(),
            "sample_reviews.csv", "text/csv", use_container_width=True
        )

if uploaded:
    import tempfile, os
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name

    try:
        st.info("Running batch pipeline...")

        # ← TrainPipeline: DataIngestion → DataTransformation → ModelTrainer
        batch_pipeline = TrainPipeline(
            fake_threshold=threshold_fake,
            spam_threshold=threshold_spam,
        )
        result_df, summary = batch_pipeline.run(tmp_path)

    except Exception as e:
        st.error(f"Pipeline error: {e}")
        result_df, summary = pd.DataFrame(), {}
    finally:
        os.unlink(tmp_path)

    if not result_df.empty:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Reviews", summary.get("total", 0))
        m2.metric("Fake Detected",  summary.get("fake_count", 0))
        m3.metric("Spam Detected",  summary.get("spam_count", 0))
        m4.metric("Avg Fake Score", f"{summary.get('avg_fake_prob', 0):.2f}")

        def color_verdict(val):
            if "FAKE" in str(val): return "background-color: #2d1b1b; color: #f87171"
            if "SPAM" in str(val): return "background-color: #2b1e0e; color: #e3b341"
            return "background-color: #0d2318; color: #3fb950"

        st.dataframe(
            result_df.style.applymap(color_verdict, subset=["verdict"]),
            use_container_width=True, hide_index=True,
        )
        st.download_button(
            "⬇️ Download Results CSV",
            result_df.to_csv(index=False).encode(),
            "detection_results.csv", "text/csv",
        )

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────

st.divider()
st.markdown("""
<div style='text-align:center;color:#484f58;font-size:12px;padding:8px'>
FakeGuard · NLP + Behavioral Anomaly Detection ·
Install VADER for better sentiment: <code>pip install vaderSentiment</code>
</div>
""", unsafe_allow_html=True)