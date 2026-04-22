"""
Internal Knowledge Search Engine — Streamlit Dashboard
=======================================================
Search interface with:
- Query input with auto-classification display
- Answer with inline citations and source expansion
- Confidence/hallucination score display
- Metadata filters (company, year, section)
- Feedback buttons (thumbs up/down)
- Admin metrics view

Run: streamlit run dashboards/app.py
"""

import sys
import os
import time
import json
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import yaml

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Knowledge Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# Load Config
# ─────────────────────────────────────────────
CONFIG_PATH = os.path.join(PROJECT_ROOT, "config/settings.yaml")

@st.cache_resource
def load_pipeline():
    """Load RAG pipeline (cached across reruns)."""
    from dotenv import load_dotenv
    load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
    
    from src.pipeline import RAGPipeline
    return RAGPipeline(CONFIG_PATH)


# ─────────────────────────────────────────────
# Styling
# ─────────────────────────────────────────────
CONFIDENCE_COLORS = {
    "HIGH": "#16A34A",
    "MEDIUM": "#CA8A04",
    "LOW": "#DC2626",
}

QUERY_TYPE_ICONS = {
    "factoid": "📊",
    "analytical": "🔍",
    "comparative": "⚖️",
    "ambiguous": "❓",
}

QUERY_TYPE_DESCRIPTIONS = {
    "factoid": "Specific fact or number",
    "analytical": "Explanation or analysis",
    "comparative": "Comparing entities",
    "ambiguous": "Needs clarification",
}


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.title("🔍 Knowledge Search")
    st.caption("SEC 10-K Filing Search with RAG")
    
    page = st.radio("Navigate", ["Search", "Admin Metrics"], index=0)
    
    st.divider()
    
    # Metadata filters
    st.subheader("Filters")
    
    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)
    
    companies = [c["ticker"] for c in config["edgar"]["companies"]]
    selected_companies = st.multiselect(
        "Companies", companies, default=[]
    )
    
    selected_year = st.text_input("Fiscal Year (e.g., 2023)", value="")
    
    st.divider()
    st.caption("Powered by BGE + ChromaDB + Gemini")
    st.caption(f"Model: {config['generation']['model']}")


# ─────────────────────────────────────────────
# Build filters dict
# ─────────────────────────────────────────────
def build_filters():
    filters = {}
    if selected_companies:
        if len(selected_companies) == 1:
            filters["ticker"] = selected_companies[0]
        else:
            filters["ticker"] = selected_companies
    if selected_year.strip():
        filters["fiscal_year"] = selected_year.strip()
    return filters or None


# ═════════════════════════════════════════════
# PAGE: Search
# ═════════════════════════════════════════════
if page == "Search":
    st.header("Internal Knowledge Search Engine")
    st.caption("Ask questions about SEC 10-K filings from Apple, Microsoft, Alphabet, Tesla, and Amazon")
    
    # Query input
    query = st.text_input(
        "Ask a question",
        placeholder="e.g., What was Apple's revenue in 2023?",
        key="query_input"
    )
    
    # Example queries
    with st.expander("Example queries by type"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**📊 Factoid**")
            st.code("What was Apple's revenue in FY2023?", language=None)
            st.code("How much did Microsoft spend on R&D?", language=None)
            st.markdown("**⚖️ Comparative**")
            st.code("Compare Apple and Microsoft operating margins", language=None)
            st.code("How do Tesla and Amazon differ in R&D?", language=None)
        with col2:
            st.markdown("**🔍 Analytical**")
            st.code("What are the main risk factors facing Apple?", language=None)
            st.code("Explain Tesla's approach to autonomous driving", language=None)
            st.markdown("**❓ Ambiguous**")
            st.code("Tell me about Tesla", language=None)
            st.code("Revenue trends", language=None)
    
    if query:
        # Check if pipeline data is available
        chroma_dir = os.path.join(PROJECT_ROOT, "data", "chroma_db")
        if not os.path.exists(chroma_dir):
            st.error("No data indexed yet. Run `python run_ingest.py` first to download and index SEC filings.")
            st.stop()
        
        with st.spinner("Searching..."):
            try:
                pipeline = load_pipeline()
                filters = build_filters()
                response = pipeline.query(query, filters=filters)
            except Exception as e:
                st.error(f"Error: {str(e)}")
                if "GOOGLE_API_KEY" in str(e) or "API key" in str(e).lower():
                    st.info("Set your Google API key in `.env` file. "
                            "Get a free key at https://aistudio.google.com/apikey")
                st.stop()
        
        # ── Classification Badge ──
        icon = QUERY_TYPE_ICONS.get(response.query_type, "❓")
        desc = QUERY_TYPE_DESCRIPTIONS.get(response.query_type, "")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Query Type",
                     f"{icon} {response.query_type.upper()}",
                     f"{desc}")
        col2.metric("Confidence",
                     response.confidence,
                     f"Hallucination: {response.hallucination_score:.0%}")
        col3.metric("Sources", response.num_sources)
        col4.metric("Latency", f"{response.total_latency_ms:.0f}ms",
                     f"Cost: ${response.cost_estimate:.4f}")
        
        st.divider()
        
        # ── Sub-queries (for comparative) ──
        if response.sub_queries and len(response.sub_queries) > 1:
            st.info(f"**Decomposed into sub-queries:** " +
                    " | ".join(f"`{sq}`" for sq in response.sub_queries))
        
        # ── Answer ──
        st.subheader("Answer")
        
        # Color the confidence indicator
        conf_color = CONFIDENCE_COLORS.get(response.confidence, "#6B7280")
        st.markdown(
            f'<div style="border-left: 4px solid {conf_color}; padding-left: 16px;">'
            f'{response.answer}</div>',
            unsafe_allow_html=True
        )
        
        # ── Flagged Sentences ──
        if response.flagged_sentences:
            with st.expander(f"⚠️ {len(response.flagged_sentences)} potentially unsupported claims"):
                for sent in response.flagged_sentences:
                    st.warning(sent)
        
        # ── Sources ──
        st.subheader(f"Sources ({len(response.citations)})")
        
        for citation in response.citations:
            with st.expander(
                f"[{citation['index']}] {citation.get('ticker', '')} "
                f"{citation.get('fiscal_year', '')} — {citation.get('section', '')} "
                f"(score: {citation.get('score', 0):.3f})"
            ):
                st.text(citation.get("text_snippet", ""))
        
        # ── Feedback ──
        st.divider()
        col1, col2, col3 = st.columns([1, 1, 4])
        
        with col1:
            if st.button("👍 Helpful", key="thumbs_up"):
                from src.feedback import FeedbackLogger, FeedbackLog
                logger = FeedbackLogger(config)
                logger.log_feedback(FeedbackLog(
                    interaction_id=response.interaction_id,
                    timestamp=datetime.now().isoformat(),
                    feedback_type="thumbs_up",
                ))
                st.success("Thanks for the feedback!")
        
        with col2:
            if st.button("👎 Not helpful", key="thumbs_down"):
                from src.feedback import FeedbackLogger, FeedbackLog
                logger = FeedbackLogger(config)
                logger.log_feedback(FeedbackLog(
                    interaction_id=response.interaction_id,
                    timestamp=datetime.now().isoformat(),
                    feedback_type="thumbs_down",
                ))
                st.warning("Thanks — we'll use this to improve.")


# ═════════════════════════════════════════════
# PAGE: Admin Metrics
# ═════════════════════════════════════════════
elif page == "Admin Metrics":
    st.header("Admin Metrics")
    st.caption("Analytics from interaction logs")
    
    from src.feedback import FeedbackLogger
    logger_obj = FeedbackLogger(config)
    analytics = logger_obj.get_analytics()
    
    if analytics.get("total_queries", 0) == 0:
        st.info("No queries logged yet. Use the search page to generate data.")
        st.stop()
    
    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Queries", analytics["total_queries"])
    col2.metric("Avg Latency", f"{analytics.get('avg_latency_ms', 0):.0f}ms")
    col3.metric("Avg Hallucination", f"{analytics.get('avg_hallucination_score', 0):.1%}")
    col4.metric("Avg Cost", f"${analytics.get('avg_cost', 0):.4f}")
    
    st.divider()
    
    # Query type distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Query Type Distribution")
        type_dist = analytics.get("query_type_distribution", {})
        if type_dist:
            import plotly.express as px
            import pandas as pd
            df = pd.DataFrame(list(type_dist.items()), columns=["Type", "Count"])
            fig = px.pie(df, values="Count", names="Type",
                         color_discrete_sequence=px.colors.qualitative.Set2)
            fig.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Confidence Distribution")
        conf_dist = analytics.get("confidence_distribution", {})
        if conf_dist:
            df = pd.DataFrame(list(conf_dist.items()), columns=["Confidence", "Count"])
            fig = px.bar(df, x="Confidence", y="Count",
                         color="Confidence",
                         color_discrete_map=CONFIDENCE_COLORS)
            fig.update_layout(height=300, margin=dict(l=20, r=20, t=20, b=20),
                              showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
    
    # Per-type metrics
    st.subheader("Metrics by Query Type")
    
    latency_by_type = analytics.get("avg_latency_by_type", {})
    hall_by_type = analytics.get("avg_hallucination_by_type", {})
    
    if latency_by_type:
        import pandas as pd
        metrics_data = []
        for qtype in latency_by_type:
            metrics_data.append({
                "Type": qtype,
                "Avg Latency (ms)": latency_by_type.get(qtype, 0),
                "Avg Hallucination": hall_by_type.get(qtype, 0),
            })
        st.dataframe(pd.DataFrame(metrics_data), use_container_width=True,
                      hide_index=True)
    
    # Feedback summary
    if "feedback_distribution" in analytics:
        st.subheader("Feedback Summary")
        fb = analytics["feedback_distribution"]
        st.json(fb)
        if "reformulation_rate" in analytics:
            st.metric("Reformulation Rate",
                       f"{analytics['reformulation_rate']:.1%}",
                       help="Users who rephrased their query (proxy for retrieval failure)")
    
    # Raw logs
    with st.expander("Raw Interaction Logs"):
        interactions = logger_obj.load_interactions()
        if interactions:
            import pandas as pd
            df = pd.DataFrame(interactions)
            display_cols = [c for c in ["timestamp", "query", "query_type",
                            "confidence", "hallucination_score", "total_latency_ms",
                            "cost_estimate"] if c in df.columns]
            st.dataframe(df[display_cols].tail(50), use_container_width=True,
                          hide_index=True)
