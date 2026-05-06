
import tempfile
from pathlib import Path
from typing import Optional

import streamlit as st

from rag.embedder import Embedder
from rag.pdf_loader import load_and_chunk
from rag.qa_chain import generate_podcast_script, rag_answer
from rag.vector_store import VectorStore
from tts.speaker import Speaker, synthesize_dialogue

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Notebook RAG",
    page_icon="📓",
    layout="wide",
)

# ── Session state defaults ────────────────────────────────────────────────────
def _init_state() -> None:
    if "vector_store" not in st.session_state:
        st.session_state.vector_store: Optional[VectorStore] = None
    if "embedder" not in st.session_state:
        st.session_state.embedder: Optional[Embedder] = None
    if "history" not in st.session_state:
        st.session_state.history: list = []  # list of {"role": str, "content": str}
    if "doc_loaded" not in st.session_state:
        st.session_state.doc_loaded: bool = False
    if "doc_name" not in st.session_state:
        st.session_state.doc_name: str = ""
    if "chunks" not in st.session_state:
        st.session_state.chunks: list = []
    if "speaker" not in st.session_state:
        st.session_state.speaker: Optional[Speaker] = None
    if "podcast_audio" not in st.session_state:
        st.session_state.podcast_audio: Optional[bytes] = None


_init_state()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📓 Notebook RAG")
    st.caption("Powered by Ollama · sentence-transformers · FAISS")

    st.divider()
    st.subheader("1 · Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"], label_visibility="collapsed")

    ollama_model = st.text_input("Ollama model", value="llama3.2", help="Must be pulled locally via `ollama pull <model>`")
    top_k = st.slider("Retrieved chunks", min_value=1, max_value=10, value=5)

    process_btn = st.button("📥 Process PDF", use_container_width=True, disabled=uploaded_file is None)

    if process_btn and uploaded_file is not None:
        with st.spinner("Loading & embedding PDF…"):
            # Write upload to a temp file so PyMuPDF can open it
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            chunks = load_and_chunk(tmp_path, chunk_size=500, chunk_overlap=50)

            if not chunks:
                st.error("No text could be extracted from this PDF.")
            else:
                embedder = Embedder()
                embeddings = embedder.embed(chunks)

                dim = embeddings.shape[1]
                store = VectorStore(embedding_dim=dim)
                store.add(chunks, embeddings)

                st.session_state.embedder = embedder
                st.session_state.vector_store = store
                st.session_state.doc_loaded = True
                st.session_state.doc_name = uploaded_file.name
                st.session_state.chunks = chunks
                st.session_state.history = []  # reset chat on new doc
                st.session_state.podcast_audio = None

                Path(tmp_path).unlink(missing_ok=True)
                st.success(f"✅ Indexed {len(chunks)} chunks from **{uploaded_file.name}**")

    if st.session_state.doc_loaded:
        st.divider()
        st.caption(f"Active doc: **{st.session_state.doc_name}**")
        if st.button("🗑 Clear & reset", use_container_width=True):
            st.session_state.vector_store = None
            st.session_state.embedder = None
            st.session_state.doc_loaded = False
            st.session_state.doc_name = ""
            st.session_state.chunks = []
            st.session_state.history = []
            st.session_state.podcast_audio = None
            st.rerun()

    if st.session_state.doc_loaded:
        st.divider()
        st.subheader("🎙 Audio Overview")
        st.caption("Two-host podcast dialogue about your document.")
        if st.button("Generate Audio Overview", use_container_width=True):
            with st.spinner("Writing podcast script…"):
                script = generate_podcast_script(
                    st.session_state.chunks, model=ollama_model
                )
            if not script:
                st.error("Could not generate a podcast script. Is Ollama running?")
            else:
                with st.spinner("Synthesising audio (first run downloads ~82 MB model)…"):
                    st.session_state.podcast_audio = synthesize_dialogue(script)
        if st.session_state.podcast_audio:
            st.audio(st.session_state.podcast_audio, format="audio/wav")

# ── Main chat area ─────────────────────────────────────────────────────────────
st.header("Ask your document")

if not st.session_state.doc_loaded:
    st.info("Upload and process a PDF using the sidebar to get started.")
else:
    def _get_speaker() -> Speaker:
        if st.session_state.speaker is None:
            st.session_state.speaker = Speaker()
        return st.session_state.speaker

    # Render chat history
    for idx, msg in enumerate(st.session_state.history):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("sources"):
                    with st.expander("📄 Source chunks"):
                        for i, src in enumerate(msg["sources"], 1):
                            st.markdown(f"**Chunk {i}:** {src}")
                audio_key = f"msg_audio_{idx}"
                if st.button("🔊 Listen", key=f"listen_{idx}"):
                    with st.spinner("Synthesising (first run downloads ~82 MB model)…"):
                        st.session_state[audio_key] = _get_speaker().synthesize(msg["content"])
                if st.session_state.get(audio_key):
                    st.audio(st.session_state[audio_key], format="audio/wav")

    # Chat input
    question = st.chat_input("Ask a question about the document…")
    if question:
        # Show user message
        st.session_state.history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Retrieve + generate
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                query_vec = st.session_state.embedder.embed_one(question)
                results = st.session_state.vector_store.search(query_vec, top_k=top_k)
                answer, sources = rag_answer(
                    question,
                    results,
                    model=ollama_model,
                )
            st.markdown(answer)
            with st.expander("📄 Source chunks"):
                for i, src in enumerate(sources, 1):
                    st.markdown(f"**Chunk {i}:** {src}")
            new_idx = len(st.session_state.history)  # index this message will get
            if st.button("🔊 Listen", key=f"listen_{new_idx}"):
                with st.spinner("Synthesising…"):
                    audio_bytes = _get_speaker().synthesize(answer)
                st.session_state[f"msg_audio_{new_idx}"] = audio_bytes
            if st.session_state.get(f"msg_audio_{new_idx}"):
                st.audio(st.session_state[f"msg_audio_{new_idx}"], format="audio/wav")

        st.session_state.history.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
