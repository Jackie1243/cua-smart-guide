from datetime import datetime
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from ai_engine import get_ai_response


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="CUA Smart Guide",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def show_ml_results():
    path = Path(__file__).with_name("results") / "summary.json"
    with st.expander("Machine Learning results"):
        st.caption("CLINC150 intent classification benchmark")
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            st.info("Run python ml/run_experiment.py to generate results.")
            return

        rows = [{
            "Classifier": model["model"],
            "Test accuracy": f"{model['test_accuracy']:.2%}",
            "Macro-F1": f"{model['test_macro_f1']:.4f}",
            "Out-of-scope recall": f"{model['oos_recall']:.2%}",
            "In-scope kept": f"{model['in_scope_retention']:.2%}",
        } for model in report["models"]]
        st.table(pd.DataFrame(rows))
        st.caption(
            "The benchmark uses general intent labels. The CUA chat replies use "
            "campus rules, local documents, and Ollama."
        )


# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    /* ---- Global ---- */
    .stApp {
        background: linear-gradient(180deg, #F3F6FA 0%, #E9EEF5 100%);
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1100px;
    }

    /* ---- Typography ---- */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    /* ---- Hero ---- */
    .cua-hero {
        position: relative;
        overflow: hidden;
        background:
            radial-gradient(circle at 88% 12%, rgba(201, 162, 39, 0.34), transparent 34%),
            linear-gradient(135deg, #0B2239 0%, #1F4E79 58%, #2E6DA4 100%);
        border: 1px solid rgba(201, 162, 39, 0.45);
        border-radius: 24px;
        padding: 2.2rem 2.4rem;
        color: #FFFFFF;
        box-shadow: 0 16px 34px rgba(16, 42, 67, 0.28);
        margin-bottom: 1.25rem;
    }
    .cua-hero::after {
        content: "";
        position: absolute;
        right: -70px;
        bottom: -110px;
        width: 260px;
        height: 260px;
        border: 34px solid rgba(255, 255, 255, 0.07);
        border-radius: 50%;
    }
    .hero-grid {
        position: relative;
        z-index: 1;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 2rem;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 1.15rem;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-radius: 999px;
        color: #EAF2FA;
        font-size: 0.82rem;
        font-weight: 650;
        padding: 0.36rem 0.72rem;
    }
    .hero-metric {
        flex: 0 0 190px;
        background: rgba(255, 255, 255, 0.11);
        border: 1px solid rgba(255, 255, 255, 0.24);
        border-radius: 18px;
        padding: 1.15rem;
        text-align: center;
        backdrop-filter: blur(8px);
    }
    .hero-metric strong {
        display: block;
        color: #F2C94C;
        font-size: 2rem;
        line-height: 1;
        margin-bottom: 0.45rem;
    }
    .hero-metric span {
        color: #D6E4F0;
        font-size: 0.84rem;
        line-height: 1.4;
    }
    .topic-label {
        color: #526577;
        font-size: 0.82rem;
        font-weight: 750;
        letter-spacing: 0.08em;
        margin: 0.2rem 0 0.55rem;
        text-transform: uppercase;
    }
    .cua-hero h1 {
        color: #FFFFFF;
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        letter-spacing: -0.5px;
    }
    .cua-hero p {
        color: #D6E4F0;
        font-size: 1.05rem;
        margin: 0;
        line-height: 1.5;
    }
    .cua-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.15);
        border: 1px solid rgba(255, 255, 255, 0.25);
        border-radius: 999px;
        padding: 0.25rem 0.8rem;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.4px;
        text-transform: uppercase;
        margin-bottom: 0.9rem;
    }

    /* ---- Section headings ---- */
    .section-heading {
        color: #102A43;
        font-size: 1.15rem;
        font-weight: 700;
        margin: 1.6rem 0 0.8rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* ---- Info cards ---- */
    .info-card {
        background: #FFFFFF;
        border: 1px solid #E1E8F0;
        border-top: 4px solid #C9A227;
        border-radius: 14px;
        min-height: 118px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(16, 42, 67, 0.06);
        transition: all 0.2s ease;
    }
    .info-card:hover {
        box-shadow: 0 6px 18px rgba(16, 42, 67, 0.12);
        transform: translateY(-2px);
    }

    /* ---- Chat messages ---- */
    [data-testid="stChatMessage"] {
        background: #FFFFFF;
        border: 1px solid #E1E8F0;
        border-radius: 16px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(16, 42, 67, 0.05);
        margin-bottom: 0.8rem;
    }

    /* Black text in chatbot replies */
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"])
        :is([data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] *) {
        color: #000000 !important;
    }

    /* ---- Chat input ---- */
    [data-testid="stChatInput"] textarea {
        border-radius: 14px !important;
    }

    /* ---- Buttons ---- */
    .stButton > button, .stLinkButton > a {
        border-radius: 12px !important;
        font-weight: 600 !important;
        transition: all 0.18s ease !important;
    }
    .stButton > button:hover, .stLinkButton > a:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 16px rgba(16, 42, 67, 0.15) !important;
    }

    /* ---- Sidebar ---- */
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid #E1E8F0;
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }

    /* ---- Footer ---- */
    .cua-footer {
        text-align: center;
        color: #7B8A9A;
        font-size: 0.82rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #E1E8F0;
    }

    /* ---- Hide Streamlit chrome ---- */
    #MainMenu, footer { visibility: hidden; }

    /* ---- Mobile ---- */
    @media (max-width: 768px) {
        .cua-hero { padding: 1.5rem 1.4rem; }
        .cua-hero h1 { font-size: 1.6rem; }
        .block-container { padding-top: 1rem; }
    }
    
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! 👋 I'm **CUA Smart Guide**, your AI-powered "
                "assistant for The Catholic University of America.\n\n"
                "I can help you with **campus life, academic programs, "
                "tuition costs, admissions, scholarships, and the "
                "academic calendar**.\n\n"
                "What would you like to explore?"
            ),
            "time": datetime.now().strftime("%H:%M"),
        }
    ]

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        '<div style="background:linear-gradient(135deg,#102A43,#1F4E79);'
        'border-radius:16px;color:#FFFFFF;padding:1rem 1.05rem;'
        'margin-bottom:1rem;box-shadow:0 8px 20px rgba(16,42,67,0.18);">'
        '<div style="font-size:1.35rem;font-weight:800;">🎓 CUA Smart Guide</div>'
        '<div style="color:#D6E4F0;font-size:0.85rem;line-height:1.45;'
        'margin-top:0.3rem;">AI assistant for The Catholic University '
        'of America</div></div>',
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("**⚡ Quick links**")
    st.link_button(
        "🌐 Official Website",
        "https://www.catholic.edu/",
        use_container_width=True,
    )
    st.link_button(
        "🎓 Graduate Admissions",
        "https://www.catholic.edu/admission-aid/graduate-admission",
        use_container_width=True,
    )
    st.link_button(
        "📚 Academic Programs",
        "https://www.catholic.edu/academic-programs/find-your-program",
        use_container_width=True,
    )
    st.link_button(
        "💰 Tuition & Fees",
        "https://www.catholic.edu/admission-aid/tuition-fees",
        use_container_width=True,
    )
    st.link_button(
        "🏠 Housing & Dining",
        "https://www.catholic.edu/student-experience/housing-dining",
        use_container_width=True,
    )

    st.divider()

    st.markdown("**💡 Try asking**")
    st.caption("Tap a question to send it instantly.")

    example_questions = [
        "What programs does CUA offer?",
        "How much is undergraduate tuition?",
        "Tell me about campus life",
        "When does the Spring 2027 semester start?",
        "What is the AI master's program?",
        "How do I apply as an international student?",
    ]

    for q in example_questions:
        if st.button(q, key=f"chip_{q}", use_container_width=True):
            st.session_state.pending_prompt = q
            st.rerun()

    st.divider()

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Conversation cleared. 👋 What would you like "
                    "to explore about CUA?"
                ),
                "time": datetime.now().strftime("%H:%M"),
            }
        ]
        st.rerun()

    st.divider()
    st.caption(
        "⚠️ Responses are generated from a curated knowledge base "
        "and may not reflect the latest official information. "
        "Always confirm with the university."
    )


# ---------------------------------------------------------------------------
# Main — Hero
# ---------------------------------------------------------------------------

st.markdown("""
<div class="cua-hero">
    <div class="hero-grid">
        <div>
            <div class="cua-badge">AI-Powered Assistant</div>
            <h1>Welcome to CUA Smart Guide</h1>
            <p>Explore The Catholic University of America — programs, tuition,
            admissions, campus life and more. Ask me anything.</p>
            <div class="hero-pills">
                <span class="hero-pill">Programs</span>
                <span class="hero-pill">Admissions</span>
                <span class="hero-pill">Tuition</span>
                <span class="hero-pill">Campus life</span>
            </div>
        </div>
        <div class="hero-metric">
            <strong>90.64%</strong>
            <span>Machine-learning test accuracy on CLINC150</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main — Quick stat cards
# ---------------------------------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <div style="font-size:1.5rem;">📚</div>
        <div style="font-weight:700;color:#102A43;font-size:1.05rem;">
            250+ Programs
        </div>
        <div style="color:#526577;font-size:0.85rem;">
            Across 12 schools &amp; colleges
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <div style="font-size:1.5rem;">📍</div>
        <div style="font-weight:700;color:#102A43;font-size:1.05rem;">
            Washington, D.C.
        </div>
        <div style="color:#526577;font-size:0.85rem;">
            Brookland neighbourhood
        </div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <div style="font-size:1.5rem;">🎯</div>
        <div style="font-weight:700;color:#102A43;font-size:1.05rem;">
            Fall &amp; Spring Intakes
        </div>
        <div style="color:#526577;font-size:0.85rem;">
            Plus summer sessions
        </div>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main — Chat
# ---------------------------------------------------------------------------

st.markdown(
    '<div class="topic-label">Start with a topic</div>',
    unsafe_allow_html=True,
)
topic_questions = [
    ("🎓 Programs", "What programs does CUA offer?"),
    ("📝 Admissions", "How do I apply as an international student?"),
    ("💰 Tuition", "How much is undergraduate tuition?"),
    ("🏠 Campus life", "Tell me about campus life"),
]
for topic_col, (topic_label, topic_question) in zip(
    st.columns(4), topic_questions
):
    with topic_col:
        if st.button(
            topic_label,
            key=f"topic_{topic_label}",
            use_container_width=True,
        ):
            st.session_state.pending_prompt = topic_question
            st.rerun()

st.markdown(
    '<div class="section-heading">💬 Chat with CUA Smart Guide</div>',
    unsafe_allow_html=True,
)


def render_message(message):
    """Render a single chat message with metadata."""
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("time"):
            st.caption(f"🕒 {message['time']}")


for message in st.session_state.messages:
    render_message(message)


# ---------------------------------------------------------------------------
# Handle pending prompt from sidebar chips
# ---------------------------------------------------------------------------

if st.session_state.pending_prompt:
    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    user_msg = {
        "role": "user",
        "content": prompt,
        "time": datetime.now().strftime("%H:%M"),
    }
    st.session_state.messages.append(user_msg)
    render_message(user_msg)

    with st.chat_message("assistant"):
        with st.spinner("CUA Smart Guide is thinking..."):
            try:
                history = st.session_state.messages[:-1]
                answer = get_ai_response(prompt, chat_history=history)
                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "time": datetime.now().strftime("%H:%M"),
                })
            except Exception as e:
                st.error(
                    "I couldn't process your question. "
                    "Please try again in a moment."
                )
                with st.expander("Technical details"):
                    st.code(f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# Handle chat input
# ---------------------------------------------------------------------------

if prompt := st.chat_input("Ask me anything about CUA…"):

    user_msg = {
        "role": "user",
        "content": prompt,
        "time": datetime.now().strftime("%H:%M"),
    }
    st.session_state.messages.append(user_msg)
    render_message(user_msg)

    with st.chat_message("assistant"):
        with st.spinner("CUA Smart Guide is thinking..."):
            try:
                history = st.session_state.messages[:-1]
                answer = get_ai_response(prompt, chat_history=history)
                st.markdown(answer)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "time": datetime.now().strftime("%H:%M"),
                })
            except Exception as e:
                st.error(
                    "I couldn't process your question. "
                    "Please try again in a moment."
                )
                with st.expander("Technical details"):
                    st.code(f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown("""
<div class="cua-footer">
    CUA Smart Guide · Independent student project<br>
    Responses are generated from a curated knowledge base. Always verify
    official information with the university.
</div>
""", unsafe_allow_html=True)

show_ml_results()
