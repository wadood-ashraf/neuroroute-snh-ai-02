import streamlit as st
from router import run_pipeline

st.set_page_config(page_title="NeuroRoute — SNH-AI-02", page_icon="⚡", layout="wide")

#code strt from here

st.markdown(
    """
    <style>
        .top-box {
            background: #141b26;
            border: 1px solid #2b384c;
            border-radius: 12px;
            padding: 18px 22px;
            margin-bottom: 16px;
        }
        .top-title {
            font-size: 1.8rem;
            font-weight: 700;
            color: #f8fafc;
            margin: 0 0 4px 0;
        }
        .top-sub {
            color: #9aa7b8;
            font-size: 0.92rem;
            margin: 0;
        }
        .route-tag {
            display: inline-block;
            background: rgba(56, 189, 248, 0.12);
            border: 1px solid rgba(56, 189, 248, 0.35);
            color: #7dd3fc;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            margin-bottom: 10px;
        }
        .trace-box {
            background: #111824;
            border: 1px solid #222f42;
            border-left: 4px solid #38bdf8;
            border-radius: 10px;
            padding: 12px 15px;
            margin-bottom: 8px;
        }
        div[data-testid="stMetric"] {
            background: #111824;
            border: 1px solid #222f42;
            border-radius: 10px;
            padding: 12px 15px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="top-box">
        <p class="top-title">⚡ NeuroRoute: Self-Optimizing AI Inference</p>
        <p class="top-sub">SNH-AI-02 • Dynamic Routing, Local RAG, Vision/Audio, Calculator Tool, Verification &amp; Escalation</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "sample_query" not in st.session_state:
    st.session_state.sample_query = "Check our latest guideline and explain why latency spiked."
if "run_logs" not in st.session_state:
    st.session_state.run_logs = []

st.markdown("**Quick Test Cases:**")
b1, b2, b3, b4, b5 = st.columns([2, 2, 2, 2, 1.3])
if b1.button("1. Easy (Small)", use_container_width=True):
    st.session_state.sample_query = "What is a stack?"
if b2.button("2. Moderate (RAG)", use_container_width=True):
    st.session_state.sample_query = "Check our latest guideline and explain why latency spiked."
if b3.button("3. High-Risk (Deep)", use_container_width=True):
    st.session_state.sample_query = "Compare microservices vs monolith with trade-offs and failure examples."
if b4.button("4. Auto-Escalate", use_container_width=True):
    st.session_state.sample_query = "jee mains competition why large"
if b5.button("Clear Log", use_container_width=True):
    st.session_state.run_logs = []
    st.rerun()

query_text = st.text_area(
    "Enter Query",
    value=st.session_state.sample_query,
    height=82,
    placeholder="Ask a question or try 'calculate 250 * 4'...",
)

col_img, col_aud = st.columns(2)
uploaded_img = col_img.file_uploader("Image (Optional)", type=["png", "jpg", "jpeg", "webp"])
uploaded_aud = col_aud.file_uploader("Audio (Optional)", type=["wav", "mp3", "m4a", "ogg"])

if st.button("▶ Run NeuroRoute Pipeline", type="primary"):
    img_data = uploaded_img.getvalue() if uploaded_img else None
    img_type = uploaded_img.type if uploaded_img else "image/png"
    aud_data = uploaded_aud.getvalue() if uploaded_aud else None
    aud_fname = uploaded_aud.name if uploaded_aud else "audio.wav"

    out = run_pipeline(
        query_text,
        image_bytes=img_data,
        image_mime=img_type,
        audio_bytes=aud_data,
        audio_name=aud_fname,
    )

    if "error" in out:
        st.warning(out["error"])
    else:
        base_cost = 0.0050
        base_ms = 2500
        cost_cut = round(((base_cost - out["cost"]) / base_cost) * 100)
        speed_gain = round(((base_ms - out["latency_ms"]) / base_ms) * 100)

        st.session_state.run_logs.append({
            "Query": (query_text[:30] + "..." if len(query_text) > 30 else query_text) or "[Media]",
            "Modalities": out["modalities"],
            "Final Path": out["final_path"],
            "Model": out["model_used"],
            "Conf.": out["confidence"],
            "Escalated": "Yes" if out["escalated"] else "No",
            "Cost ($)": out["cost"],
            "Latency (ms)": out["latency_ms"],
        })

        st.markdown(
            f'<span class="route-tag">Model: {out["model_used"]} &nbsp;|&nbsp; Modalities: {out["modalities"]} &nbsp;|&nbsp; Path: {out["final_path"]}</span>',
            unsafe_allow_html=True,
        )


        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Final Route", out["final_path"].split(":")[0])
        k2.metric("Confidence", f"{int(out['confidence'] * 100)}%", "Escalated" if out["escalated"] else "Passed")
        k3.metric("Cost", f"${out['cost']:.4f}", f"-{cost_cut}% vs fixed" if cost_cut > 0 else "Max tier")
        k4.metric("Latency", f"{out['latency_ms']} ms", f"-{speed_gain}% faster" if speed_gain > 0 else "Verified")

        if out["escalated"]:
            st.warning(f"**Auto-Escalated:** {out['escalation_reason']}")

        left, right = st.columns([1.35, 1])

        with left:
            st.markdown("### Generated Output")
            with st.container(border=True):
                st.markdown(out["output"])

            if out["tool_used"]:
                st.markdown("### External Tool Execution")
                st.markdown(f"- **Tool:** `{out['tool_name']}` | **Result:** `{out['tool_result']}`")

            if out["retrieval"]:
                st.markdown("### Retrieved Context (`notes.txt`)")
                if out["retrieved_docs"]:
                    for item in out["retrieved_docs"]:
                        st.markdown(f"- {item}")
                else:
                    st.markdown("- *No matching lines found in `notes.txt`.*")

        with right:
            st.markdown("### Execution Trace")
            st.markdown(
                f"""
                <div class="trace-box">
                    <strong>1. Routing &amp; Inputs</strong><br/>
                    Initial: <code>{out['initial_path']}</code> • Modalities: <code>{out['modalities']}</code><br/>
                    RAG: <code>{out['retrieval']}</code> • Tool: <code>{out['tool_name']}</code>
                </div>
                <div class="trace-box">
                    <strong>2. Confidence &amp; Cost</strong><br/>
                    Score: <code>{out['confidence']}</code> (Min: <code>0.70</code>) • Cost: <code>${out['cost']:.4f}</code>
                </div>
                <div class="trace-box">
                    <strong>3. Stop &amp; Verify</strong><br/>
                    Final: <code>{out['final_path']}</code> • Verifier: <code>{out['verified']}</code>
                </div>
                """,
                unsafe_allow_html=True,
            )

if st.session_state.run_logs:
    st.divider()
    st.markdown("### Measurable Improvement vs Fixed Heavy Pipeline")
    spent = sum(r["Cost ($)"] for r in st.session_state.run_logs)
    heavy_total = len(st.session_state.run_logs) * 0.0050
    saved_pct = round(((heavy_total - spent) / heavy_total) * 100, 1) if heavy_total > 0 else 0.0

    s1, s2, s3 = st.columns(3)
    s1.metric("Requests", len(st.session_state.run_logs))
    s2.metric("NeuroRoute Total", f"${spent:.4f}", f"-{saved_pct}% saved")
    s3.metric("Fixed Heavy Total", f"${heavy_total:.4f}")
    st.table(st.session_state.run_logs)