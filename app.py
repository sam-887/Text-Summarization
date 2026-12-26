import os

import pandas as pd
import streamlit as st

from document_processing.pdf_reader import extract_pdf_details
from document_processing.text_preprocessing import clean_text, split_into_chunks, text_stats
from summarization.abstractive import (
    DEFAULT_MODEL,
    get_available_models,
    has_local_transformers,
    summarize_long_document,
)
from summarization.evaluation import rouge_scores
from summarization.extractive import extractive_summary


def _get_configured_hf_token() -> str:
    """Read HF_API_TOKEN from environment variables or Streamlit secrets."""
    env_token = os.environ.get("HF_API_TOKEN", "").strip()
    if env_token:
        return env_token
    try:
        return str(st.secrets.get("HF_API_TOKEN", "")).strip()
    except Exception:
        return ""

SAMPLE_ARTICLE = """Artificial intelligence is transforming how students, researchers, and professionals process large volumes of written information. Every day, organizations publish thousands of research papers, technical reports, policy briefs, and meeting transcripts. Reading every document in full is often impractical, which makes automated text summarization an essential tool for rapid comprehension.

There are two primary approaches to automated text summarization: extractive and abstractive. Extractive summarization identifies and selects the most important sentences directly from the source document without altering their wording. Because it copies original sentences, extractive summarization is fast, deterministic, and preserves exact phrasing, though transitions between selected sentences can sometimes feel abrupt.

Abstractive summarization, by contrast, uses neural sequence-to-sequence models such as BART, T5, or Pegasus to generate new sentences that paraphrase the core ideas of the source text. Abstractive summaries tend to read more fluently and concisely than extractive ones. However, they require significantly more computation and can occasionally omit nuance or introduce factual inaccuracies if the input exceeds the model's context window.

To handle long documents that exceed a transformer's token limit, modern pipelines split the text along paragraph and sentence boundaries into manageable chunks. Each chunk is summarized independently, and an optional second-stage refinement pass can combine those partial summaries into a single cohesive overview. Evaluating summary quality typically combines automated metrics such as ROUGE-1, ROUGE-2, and ROUGE-L with human review for factual accuracy and readability."""

st.set_page_config(
    page_title="AI text summarizer · Project 02",
    page_icon=":material/summarize:",
    layout="wide",
)

# Initialize session state in one clear place
st.session_state.setdefault("pasted_text", "")
st.session_state.setdefault("summary", "")
st.session_state.setdefault("source_text", "")
st.session_state.setdefault("method_used", "")
st.session_state.setdefault("model_used", "")
st.session_state.setdefault("rouge_result", None)

with st.sidebar:
    st.header("Summary settings", icon=":material/tune:")
    method = st.segmented_control(
        "Summarization method",
        options=["Extractive", "Abstractive"],
        default="Extractive",
        key="method_selector",
        width="stretch",
    )
    if method is None:
        method = "Extractive"

    if method == "Extractive":
        ratio = st.slider(
            "Extractive summary length (%)",
            min_value=10,
            max_value=60,
            value=25,
            step=5,
            key="extractive_ratio",
            help="Percentage of original sentences to retain.",
        )
        model_name = DEFAULT_MODEL
        max_words = 120
        chunk_size = 750
        two_stage = False
        hf_token = ""
    else:
        available_models = get_available_models()
        model_options = list(available_models.keys())
        model_name = st.selectbox(
            "Pretrained model",
            options=model_options,
            format_func=lambda key: available_models[key]["label"],
            key="abstractive_model",
        )
        model_info = available_models[model_name]
        st.caption(
            f"Size: {model_info['size']} · License: {model_info['license']}  \n"
            f"{model_info['notes']}"
        )
        max_words = st.slider(
            "Target summary length (words)",
            min_value=40,
            max_value=250,
            value=120,
            step=10,
            key="abstractive_max_words",
        )
        chunk_size = st.slider(
            "Chunk size for long documents (words)",
            min_value=150,
            max_value=400,
            value=250,
            step=50,
            key="chunk_size",
        )
        two_stage = st.toggle(
            "Two-stage refinement",
            value=False,
            key="two_stage_refine",
            help="For multi-chunk documents, run a second pass to merge chunk summaries.",
        )
        configured_token = _get_configured_hf_token()
        local_ml_ready = has_local_transformers()
        use_hf_api = st.toggle(
            "Use Hugging Face Inference API",
            value=bool(configured_token) or not local_ml_ready,
            key="use_hf_api_toggle",
            help="Recommended on Streamlit Community Cloud (1 GB RAM) for larger models. "
            "Requires a free HF_API_TOKEN.",
        )
        hf_token = ""
        if use_hf_api:
            if configured_token:
                hf_token = configured_token
                st.caption("Inference backend: Hugging Face API (token from Secrets/env)")
            else:
                hf_token = st.text_input(
                    "Hugging Face API token",
                    type="password",
                    key="hf_api_token_input",
                    placeholder="hf_...",
                    help="Get a free Read token at huggingface.co/settings/tokens, "
                    "or add HF_API_TOKEN in Streamlit Cloud App Settings -> Secrets.",
                )
        else:
            st.caption("Inference backend: Local PyTorch / Transformers")
            if model_name != DEFAULT_MODEL:
                st.caption(
                    "Tip: On Streamlit Cloud's 1 GB RAM tier, Falconsai T5-Small is safest "
                    "locally; enable Hugging Face Inference API for larger models."
                )
        ratio = 25

    st.space("small")
    st.caption(
        "Project 02 · Standalone Text Summarization. "
        "Abstractive mode downloads the selected Hugging Face model on first run."
    )

st.title("AI text summarizer", icon=":material/summarize:")
st.caption(
    "Project 02 · Extract key sentences or generate concise abstractive summaries "
    "from PDFs, TXT files, and pasted text."
)

col_input, col_output = st.columns([1.05, 1], gap="large")

with col_input:
    with st.container(border=True):
        st.subheader("Source document", icon=":material/upload_file:")
        uploaded = st.file_uploader(
            "Upload a PDF or TXT document",
            type=["pdf", "txt"],
            key="document_uploader",
            help="Text-based PDFs and UTF-8 TXT files are supported.",
        )

        header_row = st.container(horizontal=True, vertical_alignment="bottom")
        with header_row:
            st.caption("Or paste text directly below:")
            if st.button("Load sample article", icon=":material/article:", key="load_sample_btn"):
                st.session_state["pasted_text"] = SAMPLE_ARTICLE

        typed_text = st.text_area(
            "Paste document text",
            height=220,
            key="pasted_text",
            placeholder="Paste an article, report, notes, or meeting transcript…",
            label_visibility="collapsed",
        )

        source_text = ""
        pdf_pages = None
        if uploaded is not None:
            try:
                if uploaded.name.lower().endswith(".pdf"):
                    details = extract_pdf_details(uploaded)
                    source_text = str(details["text"])
                    pdf_pages = int(details["pages"])
                    st.success(
                        f"Loaded {uploaded.name} ({pdf_pages} pages)",
                        icon=":material/check_circle:",
                    )
                else:
                    raw_bytes = uploaded.getvalue()
                    source_text = raw_bytes.decode("utf-8", errors="ignore")
                    if not source_text.strip():
                        raise ValueError("The uploaded TXT file is empty.")
                    st.success(
                        f"Loaded {uploaded.name}",
                        icon=":material/check_circle:",
                    )
            except Exception as exc:
                st.error(f"Could not read the file: {exc}", icon=":material/error:")
        elif typed_text.strip():
            source_text = typed_text

        if source_text:
            cleaned = clean_text(source_text)
            stats = text_stats(cleaned)
            chunks = split_into_chunks(cleaned, max_words=chunk_size)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Words", f"{stats['words']:,}")
            m2.metric("Characters", f"{stats['characters']:,}")
            m3.metric("Read time", f"{stats['reading_time_min']} min")
            m4.metric("Chunks", f"{len(chunks)}")

            with st.expander("Preview cleaned text", icon=":material/visibility:"):
                preview = cleaned[:2500] + ("…" if len(cleaned) > 2500 else "")
                st.text(preview)

            if st.button(
                "Generate summary",
                type="primary",
                icon=":material/auto_awesome:",
                key="generate_btn",
                width="stretch",
            ):
                if stats["words"] < 30:
                    st.warning(
                        "Please provide at least 30 words for a useful summary.",
                        icon=":material/warning:",
                    )
                else:
                    try:
                        if method == "Extractive":
                            with st.spinner("Selecting key sentences…"):
                                summary = extractive_summary(cleaned, ratio=ratio)
                            st.session_state["model_used"] = "Frequency baseline"
                        elif use_hf_api and not hf_token:
                            st.warning(
                                "Enter a Hugging Face API token in the sidebar (or add HF_API_TOKEN "
                                "to Streamlit Secrets), or turn off 'Use Hugging Face Inference API' "
                                "to run Falconsai T5-Small locally.",
                                icon=":material/warning:",
                            )
                            st.stop()
                        else:
                            progress_bar = st.progress(0, text="Loading model and summarizing…")

                            def _on_progress(step: int, total: int) -> None:
                                pct = min(100, int((step / max(total, 1)) * 100))
                                progress_bar.progress(
                                    pct,
                                    text=f"Summarizing step {step} of {total}…",
                                )

                            summary = summarize_long_document(
                                cleaned,
                                max_words=max_words,
                                chunk_size=chunk_size,
                                model_name=model_name,
                                two_stage=two_stage,
                                progress_callback=_on_progress,
                                api_token=hf_token or None,
                            )
                            progress_bar.empty()
                            st.session_state["model_used"] = model_name

                        st.session_state["summary"] = summary
                        st.session_state["source_text"] = cleaned
                        st.session_state["method_used"] = method
                        st.session_state["rouge_result"] = None
                    except Exception as exc:
                        st.error(f"Summary generation failed: {exc}", icon=":material/error:")

with col_output:
    with st.container(border=True):
        st.subheader("Generated summary", icon=":material/description:")
        if st.session_state.get("summary"):
            summary_text = st.session_state["summary"]
            src_words = len(st.session_state.get("source_text", "").split())
            sum_words = len(summary_text.split())
            compression = (
                f"{max(0, round((1 - sum_words / src_words) * 100))}%"
                if src_words > 0
                else "0%"
            )

            s1, s2, s3 = st.columns(3)
            s1.metric("Summary words", f"{sum_words:,}")
            s2.metric("Source words", f"{src_words:,}")
            s3.metric("Reduction", compression)

            st.markdown(summary_text)
            st.caption(
                f"Method: {st.session_state.get('method_used', '')} · "
                f"Engine: {st.session_state.get('model_used', '')}"
            )

            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    "Download .txt",
                    data=summary_text,
                    file_name="generated_summary.txt",
                    mime="text/plain",
                    icon=":material/download:",
                    key="download_txt_btn",
                    width="stretch",
                )
            with dl_col2:
                md_export = (
                    f"# Generated Summary\n\n"
                    f"- **Method:** {st.session_state.get('method_used', '')}\n"
                    f"- **Engine:** {st.session_state.get('model_used', '')}\n"
                    f"- **Words:** {sum_words} (from {src_words})\n\n"
                    f"{summary_text}\n"
                )
                st.download_button(
                    "Download .md",
                    data=md_export,
                    file_name="generated_summary.md",
                    mime="text/markdown",
                    icon=":material/markdown:",
                    key="download_md_btn",
                    width="stretch",
                )
        else:
            st.info(
                "Upload a PDF/TXT file or paste text on the left, then click Generate summary.",
                icon=":material/info:",
            )

    if st.session_state.get("summary"):
        with st.expander(
            "Evaluate against a reference summary (ROUGE)",
            icon=":material/analytics:",
        ):
            reference = st.text_area(
                "Human-written reference summary",
                height=130,
                key="reference_summary",
                placeholder="Paste a reference summary to compute ROUGE-1, ROUGE-2, and ROUGE-L…",
            )
            if st.button(
                "Calculate ROUGE scores",
                icon=":material/calculate:",
                key="calc_rouge_btn",
                width="stretch",
            ):
                if not reference.strip():
                    st.warning(
                        "Enter a reference summary first.",
                        icon=":material/warning:",
                    )
                else:
                    try:
                        st.session_state["rouge_result"] = rouge_scores(
                            reference, st.session_state["summary"]
                        )
                    except Exception as exc:
                        st.error(f"Could not compute ROUGE scores: {exc}", icon=":material/error:")

            if st.session_state.get("rouge_result"):
                scores = st.session_state["rouge_result"]
                r1, r2, r3 = st.columns(3)
                r1.metric("ROUGE-1 F1", f"{scores['rouge1']['f1']:.4f}")
                r2.metric("ROUGE-2 F1", f"{scores['rouge2']['f1']:.4f}")
                r3.metric("ROUGE-L F1", f"{scores['rougeL']['f1']:.4f}")

                df_scores = pd.DataFrame.from_dict(scores, orient="index")
                df_scores.index = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
                df_scores.columns = ["Precision", "Recall", "F1"]
                st.dataframe(
                    df_scores,
                    alt="Table of ROUGE-1, ROUGE-2, and ROUGE-L precision, recall, and F1 scores",
                    width="stretch",
                )

st.caption(
    "Note: Always review generated summaries. Abstractive models can omit details or occasionally alter facts."
)
