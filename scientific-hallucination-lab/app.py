"""Evidence-Aware Metacognitive Self-Evaluation for Hallucination Detection and Mitigation in Scientific QA.

Interactive Streamlit Application (Phase 3).
"""

import os
import time
from typing import Any, Dict, List, Optional
import streamlit as st

# Configure page layout and meta
st.set_page_config(
    page_title="SciHallucinationLab | Scientific Claim Verification",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Cavern theme (see src/ui_theme.py)
from src.ui_theme import CSS, claim_card_html, header_html, risk_meter_html  # noqa: E402

st.markdown(CSS, unsafe_allow_html=True)

# Imports of project modules with safe exception trapping
try:
    from src.answer_generator import (
        DEFAULT_GEMINI_MODEL,
        GeminiClientManager,
        get_client_manager,
    )
    from src.config import EXPECTED_COUNTS
    from src.evidence_retriever import get_evidence_retriever
    from src.pipeline import ScientificHallucinationPipeline
except Exception as e:

    st.error(f"Failed to import core pipeline dependencies: {e}")
    st.stop()


SAMPLE_QUESTIONS = [
    "-- Select a curated benchmark question --",
    "Do 0-dimensional biomaterials show inductive properties?",
    "Does microRNA-21 promote osteoclast differentiation and bone remodeling?",
    "Does ALK7 expression decrease during breast cancer progression?",
    "Are personalized vaccines using synthetic neoantigen DNA effective against murine melanoma?",
    "What are the effects of caffeine on quantum entanglement in macroscopic diamonds?",
]


def render_sidebar():
    """Renders configuration, API credentials status, and model metadata."""
    st.sidebar.title("⚙️ System Configuration")

    api_key_env = os.getenv("GEMINI_API_KEY", "")
    has_api_key = bool(api_key_env and api_key_env.strip() not in ["", "your_gemini_api_key_here", "your_key_here"])

    st.sidebar.subheader("API Status")
    if has_api_key:
        masked_key = f"{api_key_env[:4]}...{api_key_env[-4:]}" if len(api_key_env) > 8 else "***"
        st.sidebar.success(f"Gemini API Connected ({masked_key})")
    else:
        st.sidebar.warning("No API Key detected. Running in Deterministic Mock/Offline Mode.")

    use_mock_override = st.sidebar.checkbox(
        "Force Mock Mode (Save Credits)",
        value=not has_api_key,
        help="Simulates Gemini API responses using pre-computed deterministic scientific examples.",
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Inference Settings")

    configured_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    model_choice = st.sidebar.selectbox(
        "Gemini Generation Model",
        options=["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3-flash-preview"],
        index=0 if "3.5" in configured_model else 1,
    )

    verifier_choice = st.sidebar.selectbox(
        "Evidence Verifier Model",
        options=["auto", "improved", "nli", "baseline"],
        index=0,
        help=(
            "'auto': improved learned engine (hybrid retrieval + trained verifier), falling back to NLI/baseline.\n"
            "'improved': force the improved engine.\n"
            "'nli': Strict DeBERTa-v3-xsmall Cross-Encoder.\n"
            "'baseline': TF-IDF + Logistic Regression."
        ),
    )

    max_revisions = st.sidebar.slider(
        "Max Revision Iterations",
        min_value=0,
        max_value=2,
        value=1,
        help="Set to 0 to inspect initial generation without mitigation, or 1+ for evidence revision.",
    )

    retrieval_k = st.sidebar.slider(
        "Retrieval Top-K Abstracts",
        min_value=1,
        max_value=5,
        value=3,
        help="Number of candidate scientific abstracts retrieved via BM25.",
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Corpus Provenance")
    st.sidebar.info(
        f"**Source:** SciFact Official Benchmark (EMNLP 2020)\n\n"
        f"**Corpus Size:** {EXPECTED_COUNTS.get('corpus', 5183):,} peer-reviewed abstracts\n\n"
        f"**Index:** BM25Okapi over full vocabulary\n\n"
        f"**Note:** Questions outside biomedicine will trigger explicit `INSUFFICIENT_EVIDENCE`."
    )

    return {
        "use_mock": use_mock_override,
        "model_name": model_choice,
        "verifier_model": verifier_choice,
        "max_revisions": max_revisions,
        "retrieval_k": retrieval_k,
    }


def main():
    st.markdown(
        header_html(
            "SciHallucinationLab",
            "Evidence-aware metacognitive self-evaluation for hallucination detection and mitigation in scientific QA",
        ),
        unsafe_allow_html=True,
    )

    config = render_sidebar()

    # Question Input Section
    st.subheader("1. Scientific Inquiry")

    selected_sample = st.selectbox(
        "Benchmark Examples",
        options=SAMPLE_QUESTIONS,
        index=0,
    )

    default_text = "" if selected_sample == SAMPLE_QUESTIONS[0] else selected_sample

    user_question = st.text_area(
        "Enter your scientific research question:",
        value=default_text,
        height=100,
        placeholder="e.g., Do 0-dimensional biomaterials show inductive properties?",
    )

    col_btn, col_clear = st.columns([1, 5])
    with col_btn:
        submit_btn = st.button("🚀 Verify & Mitigate", type="primary", use_container_width=True)

    if submit_btn:
        if not user_question or not user_question.strip():
            st.warning("⚠️ Please enter a scientific question before submitting.")
            return

        # Prepare client manager with user configuration
        client_mgr = GeminiClientManager(model_name=config["model_name"])
        if config["use_mock"]:
            client_mgr._is_mock_mode = True

        pipeline = ScientificHallucinationPipeline(
            verifier_model=config["verifier_model"],
            max_revisions=config["max_revisions"],
            retrieval_top_k=config["retrieval_k"],
            client_manager=client_mgr,
        )

        with st.spinner("Executing 11-step evidence retrieval, verification, and mitigation workflow..."):
            try:
                result = pipeline.run(user_question.strip())
            except Exception as e:
                st.error(f"❌ Pipeline execution encountered an unexpected error: {e}")
                return

        if result.get("status") == "INPUT_ERROR":
            st.error(f"Input Error: {result.get('error')}")
            return
        elif result.get("status") == "ERROR":
            st.error(f"Pipeline Error: {result.get('error')}")
            return

        # Success Display
        st.markdown("---")
        st.subheader("2. Verification and mitigation")

        risk = result.get("final_risk_assessment", {})
        composite_score = risk.get("composite_risk_score", 0.0)
        risk_level = risk.get("qualitative_risk_level", "LOW")
        action = risk.get("action_recommendation", "ACCEPT")

        st.markdown(risk_meter_html(composite_score, risk_level, action), unsafe_allow_html=True)

        # Top summary KPI cards
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)
        with kpi1:
            st.metric("Composite Risk Score", f"{composite_score:.2f}", delta=None)
        with kpi2:
            st.metric("Risk Tier", risk_level)
        with kpi3:
            st.metric("Mitigation Action", action)
        with kpi4:
            st.metric("Latency", f"{result.get('metrics', {}).get('total_latency_s', 0):.2f}s")

        # Side-by-side Answer Comparison
        st.markdown("### Answer evolution")
        ans_col1, ans_col2 = st.columns(2)

        with ans_col1:
            st.markdown("#### Initial Gemini Generation")
            st.info(result.get("initial_answer", "N/A"))

        with ans_col2:
            st.markdown("#### Evidence-Mitigated Final Answer")
            if result.get("was_revised"):
                st.success(result.get("final_answer", "N/A"))
                changes = result.get("revision_history", {}).get("changes_made", [])
                if changes:
                    st.caption(f"🔧 **Changes applied:** {'; '.join(changes)}")
            else:
                st.info(result.get("final_answer", "N/A"))
                st.caption("✅ No contradictions detected; initial answer preserved.")

        # Atomic Claim-by-Claim Verification Breakdown
        st.markdown("### Claims and evidence")

        verifications = result.get("claim_verifications", [])
        if not verifications:
            st.info("No atomic claims were extracted from the answer.")
        else:
            assessed_by_id = {a.get("claim_id"): a for a in risk.get("evaluated_claims", [])}
            for c in verifications:
                st.markdown(claim_card_html(c, assessed_by_id.get(c.get("claim_id"))), unsafe_allow_html=True)

            # Experimental: the model's own evidence-free confidence on the INITIAL answer's claims
            initial = result.get("initial_risk_assessment", {}).get("evaluated_claims", [])
            if any(a.get("self_confidence") is not None for a in initial):
                with st.expander("Experimental: model self-confidence on the initial answer (not yet validated)"):
                    for a in initial:
                        if a.get("self_confidence") is None:
                            continue
                        flag = " (confident but unsupported)" if a.get("confident_but_unsupported") else ""
                        st.write(f"- {a.get('claim_text', '')}: {a['self_confidence']:.0f}/100{flag}")

        # Metacognitive Audit & Scoring Formulation Tab
        st.markdown("### Metacognitive audit and risk policy")
        tab_meta, tab_policy = st.tabs(["Metacognitive Self-Evaluation", "Risk Policy Formulation"])

        with tab_meta:
            meta = result.get("metacognitive_review", {})
            st.write(f"**Epistemic Self-Confidence:** `{meta.get('epistemic_confidence', 'N/A')}`")
            st.write(f"**Internal Consistency:** {meta.get('internal_consistency', 'N/A')}")
            st.write(f"**Critique:** {meta.get('critique', 'N/A')}")
            if meta.get("unsupported_claims"):
                st.write("**Self-Flagged Unsupported Claims:**")
                for u in meta["unsupported_claims"]:
                    st.write(f"- {u}")
            st.caption(f"ℹ️ {meta.get('disclaimer', '')}")

        with tab_policy:
            st.markdown("""
            **Composite Risk Policy Equation:**
            $$R_{\\text{composite}} = \\frac{1}{N} \\sum_{i=1}^{N} w(c_i) + \\Delta_{\\text{meta}}$$

            - **Contradicted (REFUTES):** Weight $w = 1.00$ (Highest severity: scientific contradiction)
            - **Unsupported (NOT ENOUGH INFO with evidence):** Weight $w = 0.60$ (Uncorroborated statement)
            - **Insufficient Evidence (Corpus Boundary):** Weight $w = 0.35$ (Coverage gap, NOT false)
            - **Corroborated (SUPPORTS):** Weight $w = 0.00$ (Verified fact)
            - **Metacognitive Adjustment ($\\Delta_{\\text{meta}}$):** Bounded by $[-0.05, +0.08]$ based on self-critique.
            """)


if __name__ == "__main__":
    main()
