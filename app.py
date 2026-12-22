import streamlit as st
import tempfile
import os
from groq import Groq
from rag_backend import process_pdfs, ask


# ─── Page Configuration ───────────────────────────────────────────────────────

st.set_page_config(
    page_title="InsightRAG",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ─── Session State Initialization ─────────────────────────────────────────────
# Initialize BEFORE using any session state variables

if "chain" not in st.session_state:
    st.session_state.chain = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdfs_processed" not in st.session_state:
    st.session_state.pdfs_processed = False

if "uploaded_files_count" not in st.session_state:
    st.session_state.uploaded_files_count = 0


# ─── Custom CSS (Dark Mode) ──────────────────────────────────────────────────

st.markdown("""
<style>
.main-header {font-size: 2.4rem; font-weight: 600; color: #a8d5ba; text-align: center; letter-spacing: -1px;}
.sub-header {color: #a7b8ac; text-align: center; margin-bottom: 2rem;}
.stButton > button {width: 100%; border-radius: 8px; font-weight: 600;}
[data-testid="stChatMessage"] {border: 1px solid #344a3b; border-radius: 12px; padding: 1rem;}
.feature-card {background: #1b2820; border: 1px solid #344a3b; border-radius: 12px; padding: 1.2rem; margin-bottom: 1rem;}
.feature-card strong {color: #a8d5ba;}
.feature-card p {color: #c0cec4; margin: .5rem 0 0;}
html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {font-family: Inter, "Segoe UI", Arial, sans-serif;}
.hero-icon {display:flex; justify-content:center; margin-bottom: .8rem;}
.feature-card svg {display:block; margin-bottom:.65rem;}
.feature-card strong {font-weight: 500;}
.green-notice {background:#1b2820; border:1px solid #344a3b; color:#b9d4c2; padding: .9rem 1rem; border-radius:8px;}
</style>
""", unsafe_allow_html=True)


# ─── Helper Functions ─────────────────────────────────────────────────────────

def transcribe_audio(audio):
    """Convert recorded audio into text using Groq Whisper."""
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))

    transcription = client.audio.transcriptions.create(
        file=("recording.wav", audio.getvalue()),
        model="whisper-large-v3-turbo",
        response_format="json",
        temperature=0.0
    )

    return transcription.text.strip()


def save_uploaded_files(uploaded_files):
    """Save uploaded PDFs to temp directory and return paths."""
    temp_dir = tempfile.mkdtemp()
    file_paths = []
    
    for uploaded_file in uploaded_files:
        file_path = os.path.join(temp_dir, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        file_paths.append(file_path)
    
    return file_paths


def process_uploaded_pdfs(uploaded_files):
    """Process PDFs and initialize the RAG chain."""
    with st.spinner("Processing documents..."):
        file_paths = save_uploaded_files(uploaded_files)
        st.session_state.chain = process_pdfs(file_paths)
        st.session_state.pdfs_processed = True
        st.session_state.uploaded_files_count = len(uploaded_files)
    st.success(f"Successfully processed {len(uploaded_files)} PDF(s)!")


def clear_conversation():
    """Clear the conversation history."""
    st.session_state.messages = []
    st.rerun()


def reset_all():
    """Reset everything including uploaded PDFs."""
    st.session_state.chain = None
    st.session_state.messages = []
    st.session_state.pdfs_processed = False
    st.session_state.uploaded_files_count = 0
    st.rerun()


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## InsightRAG")
    
    st.caption("Document intelligence workspace")
    st.markdown("### Document workspace")
    uploaded_files = st.file_uploader(
        "Upload PDF Documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="Select one or more PDF files to analyze",
        key="pdf_uploader"
    )
    
    if uploaded_files:
        if len(uploaded_files) != st.session_state.uploaded_files_count:
            if st.button("Process documents", type="primary"):
                process_uploaded_pdfs(uploaded_files)
    
    st.markdown("---")
    
    # Status indicator
    if st.session_state.pdfs_processed:
        st.success(f"✓ {st.session_state.uploaded_files_count} PDF(s) loaded")
    else:
        st.markdown('<div class="green-notice">Upload PDF files to begin</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Action buttons
    st.markdown("### Session controls")
    
    if st.button("Clear conversation", disabled=not st.session_state.messages):
        clear_conversation()
    if st.button("Reset workspace", disabled=not st.session_state.pdfs_processed):
        reset_all()
    
    st.markdown("---")
    
    # Instructions
    st.markdown("### Quick guide")
    st.markdown("""
    1. **Upload** one or more PDF files
    2. Click **Process documents** button
    3. **Ask questions** about the documents
    4. View **answers** based on document content
    """)
    
    st.markdown("---")
    st.markdown("### Technology")
    st.markdown("""
    This chatbot uses **RAG (Retrieval-Augmented Generation)** 
    to answer questions from your PDF documents.
    
    - **Model:** openai/gpt-oss-120b
    - **Embeddings:** HuggingFace MiniLM
    - **Vector Store:** FAISS
    """)


# ─── Main Content ─────────────────────────────────────────────────────────────


ICONS = {'search': '<path d="M14 2H6a2 2 0 0 0-2 2v6m10-8 6 6v12a2 2 0 0 1-2 2h-6M14 2v6h6"/><circle cx="8" cy="15" r="4"/><path d="m11 18 4 4"/>', 'list': '<path d="M9 6h12M9 12h12M9 18h12M3 6h.01M3 12h.01M3 18h.01"/>', 'bulb': '<path d="M9 18h6m-5 4h4M8 15a7 7 0 1 1 8 0c-1 1-1 2-1 3H9c0-1 0-2-1-3Z"/>', 'chat': '<path d="M21 11a2 2 0 0 1-2 2h-3l-4 4v-4H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2Z"/><path d="M21 16v5l-4-3h-3"/>'}

def line_icon(name, size=24):
    return f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="#A8D5BA" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICONS[name]}</svg>'

# Header
st.markdown(f'<div class="hero-icon">{line_icon("search", 42)}</div><div class="main-header">InsightRAG</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Your documents. Deeper insights.</div>', unsafe_allow_html=True)

# Main chat area
if not st.session_state.pdfs_processed:
    cards = [
        ("search", "Explore documents", "Find relevant information across PDFs."),
        ("list", "Summarize content", "Understand the main ideas in your files."),
        ("bulb", "Extract insights", "Discover key details and concepts."),
        ("chat", "Ask questions", "Get answers grounded in document context."),
    ]
    columns = st.columns(2)
    for i, (icon, title, description) in enumerate(cards):
        with columns[i % 2]:
            st.markdown(f'<div class="feature-card">{line_icon(icon)}<strong>{title}</strong><p>{description}</p></div>', unsafe_allow_html=True)
    st.markdown('<div class="green-notice">Upload and process PDF documents using the sidebar to get started.</div>', unsafe_allow_html=True)
else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    if not st.session_state.messages:
        st.markdown("### Start a conversation")
        st.caption("Ask a question about your processed documents.")

    # Chat input
   
    # Chat input with voice support
    st.markdown("---")

    prompt = st.chat_input(
        "Ask or speak a question about your documents...",
        key="chat_input",
        accept_audio=True
    )

    question = ""

    if prompt:
        question = (prompt.text or "").strip()

        # Convert recorded voice into text
        if prompt.audio is not None:
            with st.spinner("Transcribing your voice..."):
                try:
                    voice_text = transcribe_audio(prompt.audio)

                    if voice_text:
                        question = f"{question} {voice_text}".strip()
                    else:
                        st.warning("No speech detected. Please try again.")

                except Exception as e:
                    st.error(f"Voice transcription failed: {str(e)}")

        # Process the question
        if question:
            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):
                st.markdown(question)

            with st.spinner("Analyzing your documents..."):
                try:
                    history = st.session_state.messages[:-1]

                    response = ask(
                        chain=st.session_state.chain,
                        question=question,
                        messages=history
                    )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": response
                    })

                    st.rerun()

                except Exception as e:
                    st.error(f"An error occurred: {str(e)}")
                    st.session_state.messages.pop()
