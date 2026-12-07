import streamlit as st
from router import run_neuroroute

st.set_page_config(page_title="NeuroRoute | SNH-AI-02", layout="wide")

# Basic drk styling + activ preset button highlight
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0e1117;
        color: #f0f2f6;
    }
    .header-box {
        background: linear-gradient(90deg, #132238, #1b2a41);
        padding: 18px 22px;
        border-radius: 10px;
        border: 1px solid #2b3e5a;
        margin-bottom: 18px;
    }
    /* Active preset button (cyan-blue fill) */
    div[data-testid="column"] button[kind="primary"] {
        background-color: #1d4ed8 !important;
        border: 1px solid #60a5fa !important;
        color: #ffffff !important;
        font-weight: 600 !important;
    }
    .metric-card {
        background-color: #161b26;
        border: 1px solid #283244;
        border-radius: 10px;
        padding: 14px 16px;
    }
    .trace-box {
        background-color: #121824;
        border: 1px solid #26354d;
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header
st.markdown(
    """
    <div class="header-box">
        <h3 style="margin:0;">⚡ NeuroRoute: Self-Optimizing AI Inference</h3>
        <p style="margin:4px 0 0 0; color:#9fb3c8; font-size:14px;">
            SNH-AI-02 • Dynamic Routing, Local RAG, Vision/Audio, Calculator Tool, Verification & Escalation
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Session state setup
if "query_input" not in st.session_state:
    st.session_state.query_input = "What is a stack?"
if "active_preset" not in st.session_state:
    st.session_state.active_preset = "easy"
if "logs" not in st.session_state:
    st.session_state.logs = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None

# Quick Test Cases with active selection highlight
st.markdown("**Quick Test Cases:**")
c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    if st.button(
        "1. Easy (Small)",
        use_container_width=True,
        type="primary" if st.session_state.active_preset == "easy" else "secondary",
    ):
        st.session_state.active_preset = "easy"
        st.session_state.query_input = "What is a stack?"
        st.rerun()

with c2:
    if st.button(
        "2. Moderate (RAG)",
        use_container_width=True,
        type="primary" if st.session_state.active_preset == "rag" else "secondary",
    ):
        st.session_state.active_preset = "rag"
        st.session_state.query_input = "Check our latest guideline and explain why latency spiked."
        st.rerun()

with c3:
    if st.button(
        "3. High-Risk (Deep)",
        use_container_width=True,
        type="primary" if st.session_state.active_preset == "deep" else "secondary",
    ):
        st.session_state.active_preset = "deep"
        st.session_state.query_input = "compare sql vs nosql"
        st.rerun()

with c4:
    if st.button(
        "4. Auto-Escalate",
        use_container_width=True,
        type="primary" if st.session_state.active_preset == "escalate" else "secondary",
    ):
        st.session_state.active_preset = "escalate"
        st.session_state.query_input = "compare cloud costs"
        st.rerun()

with c5:
    if st.button("Clear Log", use_container_width=True, type="secondary"):
        st.session_state.active_preset = None
        st.session_state.logs = []
        st.session_state.last_result = None
        st.rerun()

# Query input box
query = st.text_area("Enter Query", key="query_input", height=80)

# Optional multimodal uploads
u1, u2 = st.columns(2)
with u1:
    image_file = st.file_uploader("Image (Optional)", type=["png", "jpg", "webp"])
with u2:
    audio_file = st.file_uploader("Audio (Optional)", type=["wav", "mp3", "m4a", "ogg"])

# Run button (stays default primary red)
if st.button("▶ Run NeuroRoute Pipeline", type="primary"):
    if query.strip():
        with st.spinner("Running NeuroRoute pipeline..."):
            res = run_neuroroute(
                query=query.strip(),
                image_file=image_file,
                audio_file=audio_file,
            )
            st.session_state.last_result = res
            st.session_state.logs.append(res)

# Display latest result
res = st.session_state.last_result
if res:
    st.info(
        f"**Model:** `{res.get('model')}`  |  "
        f"**Modalities:** `{res.get('modalities', 'Text')}`  |  "
        f"**Path:** `{res.get('route_label')}`"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Final Route", res.get("tier", "Tier-1"))
    m2.metric("Confidence", f"{int(res.get('confidence', 0) * 100)}%")
    m3.metric(
        "Cost",
        f"${res.get('cost', 0):.4f}",
        delta=f"{res.get('cost_saving_pct', 0)}% vs fixed",
        delta_color="inverse",
    )
    m4.metric("Latency", f"{res.get('latency_ms', 0)} ms")

    if res.get("escalated"):
        st.warning(
            f"**Auto-Escalated:** Confidence {res.get('confidence'):.2f} is below 0.70, "
            "so escalated to Tier-3 with verifier."
        )

    left, right = st.columns([1.4, 1])

    with left:
        st.subheader("Generated Output")
        st.markdown(
            f"<div class='metric-card'>{res.get('output', '')}</div>",
            unsafe_allow_html=True,
        )

        if res.get("verifier_note"):
            st.caption(f"**Verifier Check:** {res['verifier_note']}")

        if res.get("tool_used"):
            st.subheader("External Tool Execution")
            st.markdown(f"- **Tool:** `{res['tool_used']}` | **Result:** `{res['tool_result']}`")

        if res.get("rag_context"):
            st.subheader("Retrieved Context (notes.txt)")
            st.code(res["rag_context"], language="text")

    with right:
        st.subheader("Execution Trace")
        st.markdown(
            f"""
            <div class="trace-box">
                <b>1. Routing & Inputs</b><br>
                Initial: <code>{res.get('initial_route')}</code> • Modalities: <code>{res.get('modalities', 'Text')}</code><br>
                RAG: <code>{bool(res.get('rag_context'))}</code> • Tool: <code>{res.get('tool_used') or 'None'}</code>
            </div>
            <div class="trace-box">
                <b>2. Confidence & Cost</b><br>
                Score: <code>{res.get('confidence', 0):.2f}</code> (Min: <code>0.70</code>) • Cost: <code>${res.get('cost', 0):.4f}</code>
            </div>
            <div class="trace-box">
                <b>3. Stop & Verify</b><br>
                Final: <code>{res.get('route_label')}</code> • Verifier: <code>{bool(res.get('verified'))}</code>
            </div>
            """,
            unsafe_allow_html=True,
        )

# Cumlative savings dasboard
if st.session_state.logs:
    st.markdown("---")
    st.subheader("Measurable Improvement vs Fixed Heavy Pipeline")

    total_cost = sum(x.get("cost", 0) for x in st.session_state.logs)
    fixed_cost = sum(x.get("fixed_cost", 0.005) for x in st.session_state.logs)
    total_lat = sum(x.get("latency_ms", 0) for x in st.session_state.logs)
    fixed_lat = sum(x.get("fixed_latency_ms", 6500) for x in st.session_state.logs)

    cost_saved = ((fixed_cost - total_cost) / fixed_cost * 100) if fixed_cost else 0
    lat_saved = ((fixed_lat - total_lat) / fixed_lat * 100) if fixed_lat else 0

    s1, s2, s3 = st.columns(3)
    s1.metric("Total Requests", len(st.session_state.logs))
    s2.metric("Total Cost (NeuroRoute)", f"${total_cost:.4f}", f"-{cost_saved:.1f}% vs fixed")
    s3.metric("Total Latency", f"{total_lat} ms", f"-{lat_saved:.1f}% vs fixed")

    table_rows = [
        {
            "Query": x.get("query"),
            "Route": x.get("tier"),
            "Model": x.get("model"),
            "Confidence": f"{int(x.get('confidence', 0) * 100)}%",
            "Cost ($)": f"{x.get('cost', 0):.4f}",
            "Latency (ms)": x.get("latency_ms"),
        }
        for x in st.session_state.logs
    ]
    st.dataframe(table_rows, use_container_width=True)
