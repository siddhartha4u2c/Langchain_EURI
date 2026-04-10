"""Streamlit UI: LangChain chat, embeddings, similarity, presets, images, and speech-to-text via EURI."""

from __future__ import annotations

import base64
import math
import os
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import OpenAI

from explanations import (
    IMAGE_MODEL,
    explain_chat_and_chain,
    explain_chat_subtask,
    explain_compare,
    explain_compare_model_side,
    explain_embeddings,
    explain_image,
    explain_preset,
    explain_similarity,
    explain_speech_stt,
)

load_dotenv()

EURI_BASE_URL_DEFAULT = "https://api.euron.one/api/v1/euri"
EURI_MAX_COMPLETION_TOKENS = 16384

# Display label -> model id (EURI catalog)
CHAT_MODELS: dict[str, str] = {
    # OpenAI
    "OpenAI · GPT-4.1 Nano": "gpt-4.1-nano",
    "OpenAI · GPT-4.1 Mini": "gpt-4.1-mini",
    "OpenAI · GPT-OSS 20B": "openai/gpt-oss-20b",
    "OpenAI · GPT-OSS 120B": "openai/gpt-oss-120b",
    # Google
    "Google · Gemini 2.0 Flash": "gemini-2.0-flash",
    "Google · Gemini 2.5 Pro": "gemini-2.5-pro",
    "Google · Gemini 2.5 Flash": "gemini-2.5-flash",
    # Meta
    "Meta · Llama 4 Scout": "llama-4-scout-17b-16e-instruct",
    "Meta · Llama 3.3 70B": "llama-3.3-70b-versatile",
    "Meta · Llama 3.1 8B Instant": "llama-3.1-8b-instant",
    "Meta · Llama Guard 4 12B": "llama-guard-4-12b",
    # Sarvam
    "Sarvam · Sarvam M": "sarvam-m",
    # Groq
    "Groq · Compound": "groq/compound",
    "Groq · Compound Mini": "groq/compound-mini",
    # Alibaba
    "Alibaba · Qwen 3 32B": "qwen/qwen3-32b",
    # Legacy OpenAI (often available)
    "OpenAI · GPT-4o-mini": "gpt-4o-mini",
    "OpenAI · GPT-4o": "gpt-4o",
}

EMBEDDING_MODELS: dict[str, str] = {
    "OpenAI · text-embedding-3-small": "text-embedding-3-small",
    "Google · gemini-embedding-001": "gemini-embedding-001",
    "Together · M2 Bert 80M 32k Retrieval": "togethercomputer/m2-bert-80M-32k-retrieval",
}
EMBEDDING_LABELS = list(EMBEDDING_MODELS.keys())

st.set_page_config(
    page_title="LangChain Playground",
    page_icon="🔗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main { padding-top: 1.2rem; }
    .stApp { background: #0f172a !important; }
    section[data-testid="stSidebar"] {
        background: #1e293b !important;
        border-right: 1px solid #334155;
    }
    h1 { font-weight: 700 !important; letter-spacing: -0.03em; margin-bottom: 0.25rem !important; }
    .hero { color: #94a3b8; font-size: 1.05rem; margin-bottom: 1rem; }
    div[data-testid="stVerticalBlock"] > div { gap: 0.6rem; }
    /* Keep popover trigger labels on one line (avoid "Expl" / "ain" style breaks) */
    [data-testid="stPopover"] {
        flex-shrink: 0;
    }
    [data-testid="stPopover"] button {
        white-space: nowrap !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _secret_or_env(name: str, default: str = "") -> str:
    try:
        v = st.secrets.get(name)
        if v is not None and str(v).strip():
            return str(v).strip()
    except Exception:
        pass
    return (os.getenv(name) or default).strip()


def _effective_euri_api_key() -> str:
    """API key from the sidebar only (per session). Not read from env or secrets."""
    return (st.session_state.get("euri_api_key_session") or "").strip()


def build_llm(
    *,
    model: str,
    temperature: float,
    api_key: str,
    max_output_tokens: int,
    euri_base_url: str,
) -> ChatOpenAI:
    capped = min(max_output_tokens, EURI_MAX_COMPLETION_TOKENS)
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=api_key,
        base_url=euri_base_url.rstrip("/"),
        max_tokens=capped,
        extra_body={"max_tokens": capped},
    )


def build_embeddings(
    *,
    model: str,
    api_key: str,
    euri_base_url: str,
) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=model,
        api_key=api_key,
        base_url=euri_base_url.rstrip("/"),
    )


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def openai_client(*, api_key: str, euri_base_url: str) -> OpenAI:
    return OpenAI(api_key=api_key, base_url=euri_base_url.rstrip("/"))


# --- Sidebar: EURI API key (session only; not from environment) ---
with st.sidebar:
    st.text_input(
        "EURI API key",
        type="password",
        key="euri_api_key_session",
        autocomplete="new-password",
        placeholder="Required — paste your EURI API key",
        help="Required. Not loaded from .env or host environment.",
    )
    temperature = st.slider("Temperature", 0.0, 1.5, 0.2, 0.05)
    max_output_tokens = st.slider(
        "Max output tokens (chat)",
        min_value=256,
        max_value=EURI_MAX_COMPLETION_TOKENS,
        value=min(4096, EURI_MAX_COMPLETION_TOKENS),
        step=256,
        help=f"EURI chat completion cap: {EURI_MAX_COMPLETION_TOKENS}.",
    )

api_key = _effective_euri_api_key()
euri_base_url = EURI_BASE_URL_DEFAULT

st.markdown(
    '<p class="hero">Chat · compare · embeddings · similarity · presets · images · speech-to-text — LangChain & OpenAI SDK</p>',
    unsafe_allow_html=True,
)
st.title("LangChain + EURI playground")

tab_chat, tab_compare, tab_embed, tab_sim, tab_presets, tab_img, tab_speech = st.tabs(
    [
        "Chat & chain",
        "Compare models",
        "Embeddings",
        "Semantic similarity",
        "Assistants",
        "Image",
        "Speech-to-text",
    ]
)

chat_labels = list(CHAT_MODELS.keys())
default_chat_idx = chat_labels.index("OpenAI · GPT-4.1 Mini") if "OpenAI · GPT-4.1 Mini" in chat_labels else 0

# ----- Tab: Chat -----
with tab_chat:
    st.subheader("Prompt template → chain → invoke / stream / batch")
    c1, c2 = st.columns([1, 1])
    with c1:
        chat_model_label = st.selectbox("Chat model", chat_labels, index=default_chat_idx)
    with c2:
        with st.popover("Explain"):
            st.markdown(explain_chat_and_chain(chat_model_label, CHAT_MODELS[chat_model_label]))
    chat_model = CHAT_MODELS[chat_model_label]

    llm = build_llm(
        model=chat_model,
        temperature=temperature,
        api_key=api_key,
        max_output_tokens=max_output_tokens,
        euri_base_url=euri_base_url,
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a concise, helpful assistant."),
            ("human", "{topic}"),
        ]
    )
    chain = prompt | llm | StrOutputParser()

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        h_inv_a, h_inv_b = st.columns([4, 1])
        with h_inv_a:
            st.markdown("**Invoke**")
        with h_inv_b:
            with st.popover("Explain"):
                st.markdown(
                    explain_chat_subtask("invoke", chat_model_label, chat_model)
                )
        topic = st.text_input(
            "Question / topic",
            "What is a retriever in RAG? Answer in 3 bullets.",
            key="invoke_topic",
        )
        if st.button("Run chain", type="primary", use_container_width=True):
            with st.spinner("Running…"):
                result = chain.invoke({"topic": topic})
            st.markdown(result)

    with col_b:
        h_str_a, h_str_b = st.columns([4, 1])
        with h_str_a:
            st.markdown("**Stream**")
        with h_str_b:
            with st.popover("Explain"):
                st.markdown(
                    explain_chat_subtask("stream", chat_model_label, chat_model)
                )
        stream_topic = st.text_input(
            "Streaming prompt",
            "Write a haiku about vector databases.",
            key="stream_topic",
        )
        if st.button("Stream", use_container_width=True):
            box = st.empty()
            text = ""
            for chunk in chain.stream({"topic": stream_topic}):
                text += chunk
                box.markdown(text + "▌")
            box.markdown(text)

    st.divider()
    h_ba, h_bb = st.columns([4, 1])
    with h_ba:
        st.markdown("**Batch**")
    with h_bb:
        with st.popover("Explain"):
            st.markdown(explain_chat_subtask("batch", chat_model_label, chat_model))
    lines_in = st.text_area(
        "One prompt per line",
        "Summarize LangChain in one sentence.\nSummarize LangGraph in one sentence.",
        height=100,
        key="batch_lines",
    )
    if st.button("Batch run"):
        lines = [ln.strip() for ln in lines_in.splitlines() if ln.strip()]
        if not lines:
            st.info("Add at least one non-empty line.")
        else:
            with st.spinner("Batching…"):
                outs = chain.batch([{"topic": t} for t in lines])
            for i, out in enumerate(outs, start=1):
                st.markdown(f"**{i}.** {out}")

# ----- Tab: Compare -----
with tab_compare:
    st.subheader("Same prompt, two models side by side")
    r1, r2 = st.columns(2)
    with r1:
        m1_label = st.selectbox("Model A", chat_labels, index=default_chat_idx, key="cmp_a")
        with st.popover("Explain A"):
            st.markdown(explain_compare_model_side("A", m1_label, CHAT_MODELS[m1_label]))
    with r2:
        m2_label = st.selectbox(
            "Model B",
            chat_labels,
            index=min(default_chat_idx + 1, len(chat_labels) - 1),
            key="cmp_b",
        )
        with st.popover("Explain B"):
            st.markdown(explain_compare_model_side("B", m2_label, CHAT_MODELS[m2_label]))
    with st.popover("Explain comparison (both)"):
        st.markdown(
            explain_compare(
                m1_label,
                CHAT_MODELS[m1_label],
                m2_label,
                CHAT_MODELS[m2_label],
            )
        )
    cmp_prompt = st.text_area("Prompt", "Explain RAG in 2 sentences.", height=100, key="cmp_prompt")
    if st.button("Run comparison", type="primary"):
        llm_a = build_llm(
            model=CHAT_MODELS[m1_label],
            temperature=temperature,
            api_key=api_key,
            max_output_tokens=max_output_tokens,
            euri_base_url=euri_base_url,
        )
        llm_b = build_llm(
            model=CHAT_MODELS[m2_label],
            temperature=temperature,
            api_key=api_key,
            max_output_tokens=max_output_tokens,
            euri_base_url=euri_base_url,
        )
        p = ChatPromptTemplate.from_messages(
            [("system", "You are a helpful assistant."), ("human", "{q}")]
        )
        with st.spinner("Calling both models…"):
            out_a = (p | llm_a | StrOutputParser()).invoke({"q": cmp_prompt})
            out_b = (p | llm_b | StrOutputParser()).invoke({"q": cmp_prompt})
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**{m1_label}**")
            st.markdown(out_a)
        with c2:
            st.markdown(f"**{m2_label}**")
            st.markdown(out_b)

# ----- Tab: Embeddings -----
with tab_embed:
    st.subheader("Text → embedding vector (LangChain OpenAIEmbeddings)")
    e1, e2 = st.columns([3, 1])
    with e1:
        emb_label = st.selectbox("Embedding model", EMBEDDING_LABELS)
    with e2:
        with st.popover("Explain"):
            st.markdown(explain_embeddings(emb_label, EMBEDDING_MODELS[emb_label]))
    emb_model = EMBEDDING_MODELS[emb_label]
    embed_text = st.text_area("Text to embed", "LangChain connects LLMs to tools and data.", height=100)
    if st.button("Embed", type="primary"):
        emb = build_embeddings(
            model=emb_model,
            api_key=api_key,
            euri_base_url=euri_base_url,
        )
        with st.spinner("Embedding…"):
            vec = emb.embed_query(embed_text)
        st.metric("Dimensions", len(vec))
        preview = vec[:16]
        st.write("First 16 values:", preview)
        st.caption("Full vector is truncated in the UI; length is shown above.")

# ----- Tab: Similarity -----
with tab_sim:
    st.subheader("Cosine similarity between two texts (embed + compare)")
    s1, s2 = st.columns([3, 1])
    with s1:
        sim_emb_label = st.selectbox("Embedding model", EMBEDDING_LABELS, key="sim_emb")
    with s2:
        with st.popover("Explain"):
            st.markdown(explain_similarity(sim_emb_label, EMBEDDING_MODELS[sim_emb_label]))
    sim_model = EMBEDDING_MODELS[sim_emb_label]
    t1 = st.text_area("Text A", "The cat sits on the mat.", key="sim_a")
    t2 = st.text_area("Text B", "A kitten rests on the rug.", key="sim_b")
    if st.button("Compute similarity"):
        emb = build_embeddings(
            model=sim_model,
            api_key=api_key,
            euri_base_url=euri_base_url,
        )
        with st.spinner("Embedding both…"):
            v1 = emb.embed_query(t1)
            v2 = emb.embed_query(t2)
        sim = cosine_similarity(v1, v2)
        st.metric("Cosine similarity", f"{sim:.4f}")

# ----- Tab: Presets -----
with tab_presets:
    st.subheader("Preset assistants (same chain, different system prompts)")
    assistant_presets = {
        "Translate to French": "You translate the user's text to French. Reply with only the translation.",
        "Summarize (bullet points)": "Summarize the user's text in concise bullet points.",
        "Code review (find issues)": "Review the code for bugs, style, and security. Use short bullet points.",
        "Explain like I'm five": "Explain the user's text in very simple language a child could understand.",
    }
    _preset_key = "assistant_preset_name"
    _task_key = "assistant_task_instructions"
    _last_key = "assistant_preset_last"
    preset_options = [""] + list(assistant_presets.keys())
    # If the task no longer matches the selected preset template, treat as custom (blank preset).
    if _preset_key in st.session_state and _task_key in st.session_state:
        _p = st.session_state[_preset_key]
        if _p in assistant_presets:
            if st.session_state[_task_key].strip() != assistant_presets[_p].strip():
                st.session_state[_preset_key] = ""
                st.session_state[_last_key] = ""
    def _preset_label(opt: str) -> str:
        return opt if opt else "—"

    preset = st.selectbox(
        "Preset",
        preset_options,
        key=_preset_key,
        format_func=_preset_label,
    )
    if _last_key not in st.session_state:
        st.session_state[_last_key] = preset
    if preset != st.session_state[_last_key]:
        st.session_state[_last_key] = preset
        if preset in assistant_presets:
            st.session_state[_task_key] = assistant_presets[preset]
    if _task_key not in st.session_state:
        st.session_state[_task_key] = assistant_presets[preset] if preset in assistant_presets else ""
    task_instructions = st.text_area(
        "Task",
        key=_task_key,
        height=140,
        help="System instructions for the assistant. Editable. Choosing a named preset fills this; editing the task clears the preset to blank (custom).",
    )
    p1, p2 = st.columns([3, 1])
    with p1:
        preset_model_label = st.selectbox("Model", chat_labels, key="preset_m")
    with p2:
        with st.popover("Explain"):
            st.markdown(
                explain_preset(
                    preset or "Custom",
                    preset_model_label,
                    CHAT_MODELS[preset_model_label],
                )
            )
    user_in = st.text_area("Your text", "Replace with your paragraph or code.", height=160)

    if st.button("Run preset", type="primary"):
        system_msg = task_instructions.strip()
        if not system_msg and preset in assistant_presets:
            system_msg = assistant_presets[preset]
        if not system_msg:
            st.error("Enter a **Task** or choose a **Preset**.")
        else:
            llm_p = build_llm(
                model=CHAT_MODELS[preset_model_label],
                temperature=temperature,
                api_key=api_key,
                max_output_tokens=max_output_tokens,
                euri_base_url=euri_base_url,
            )
            pt = ChatPromptTemplate.from_messages(
                [("system", system_msg), ("human", "{text}")]
            )
            with st.spinner("Generating…"):
                out = (pt | llm_p | StrOutputParser()).invoke({"text": user_in})
            st.markdown(out)

# ----- Tab: Image -----
with tab_img:
    st.subheader("Image generation (OpenAI SDK · EURI)")
    i1, i2 = st.columns([3, 1])
    with i1:
        st.caption(f"Model: `{IMAGE_MODEL}`")
    with i2:
        with st.popover("Explain"):
            st.markdown(explain_image())
    img_prompt = st.text_area("Prompt", "A minimal vector illustration of a robot reading a book.", height=80)
    if st.button("Generate image", type="primary"):
        client = openai_client(api_key=api_key, euri_base_url=euri_base_url)
        try:
            with st.spinner("Generating…"):
                resp = client.images.generate(
                    model=IMAGE_MODEL,
                    prompt=img_prompt,
                    n=1,
                )
            data = resp.data[0]
            if getattr(data, "b64_json", None):
                raw = base64.b64decode(data.b64_json)
                st.image(BytesIO(raw), caption=img_prompt[:80])
            elif getattr(data, "url", None):
                st.image(data.url, caption=img_prompt[:80])
            else:
                st.json(resp.model_dump() if hasattr(resp, "model_dump") else str(resp))
        except Exception as e:
            st.error(str(e))
            st.caption("If this fails, your gateway may use a different images API or model id.")

# ----- Tab: Speech (STT) -----
with tab_speech:
    st.subheader("Speech-to-text")
    speech_client = openai_client(api_key=api_key, euri_base_url=euri_base_url)

    default_stt = _secret_or_env("EURI_STT_MODEL", "whisper-large-v3-turbo")
    default_stt_lang = _secret_or_env("EURI_STT_LANGUAGE", "en")

    st.markdown("#### Speech-to-text")
    st1, st2, st3 = st.columns([2, 1, 1])
    with st1:
        stt_model = st.text_input(
            "STT model id",
            value=default_stt or "whisper-large-v3-turbo",
            placeholder="whisper-large-v3-turbo",
            help="Euron: whisper-large-v3-turbo. Set EURI_STT_MODEL in .env to override.",
        )
    with st2:
        stt_lang = st.text_input(
            "Language",
            value=default_stt_lang,
            placeholder="en",
            help="ISO-639-1 code (e.g. en, hi). Empty = let the API auto-detect.",
            key="stt_language",
        )
    with st3:
        with st.popover("Explain STT"):
            st.markdown(
                explain_speech_stt(
                    stt_model.strip() or "whisper-large-v3-turbo",
                    stt_lang.strip() or "en",
                )
            )

    uploaded = st.file_uploader(
        "Upload audio (mp3, wav, m4a, webm, …)",
        type=["mp3", "wav", "m4a", "webm", "mpeg", "mpga", "mp4"],
        key="stt_upload",
    )
    recorded = None
    if hasattr(st, "audio_input"):
        recorded = st.audio_input("Or record from microphone", key="stt_mic")

    src = recorded if recorded is not None else uploaded
    if st.button("Transcribe", type="primary", key="stt_btn"):
        if src is None:
            st.warning("Upload a file or record audio first.")
        elif not stt_model.strip():
            st.error(
                "Set an **STT model id** above or add `EURI_STT_MODEL=...` to `.env`."
            )
        else:
            try:
                data = src.getvalue()
                name = getattr(src, "name", None) or "recording.mp3"
                with st.spinner("Transcribing…"):
                    tc_kwargs: dict = {
                        "model": stt_model.strip(),
                        "file": (name, BytesIO(data)),
                    }
                    if stt_lang.strip():
                        tc_kwargs["language"] = stt_lang.strip()
                    tr = speech_client.audio.transcriptions.create(**tc_kwargs)
                text_out = getattr(tr, "text", None) or str(tr)
                st.success("Transcription")
                st.markdown(text_out)
            except Exception as e:
                st.error(str(e))
                st.caption("Confirm EURI exposes `audio/transcriptions` and the STT model id.")
