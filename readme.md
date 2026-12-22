
# InsightRAG

InsightRAG is an AI-powered document question-answering application built using Retrieval-Augmented Generation (RAG). It enables users to interact with PDF documents, retrieve relevant information through semantic search, and generate context-aware responses using large language models.

## Features

- Multiple PDF upload and processing
- Context-aware conversational AI
- Semantic search using vector embeddings
- Retrieval-Augmented Generation
- Conversation history and session management
- Interactive Streamlit interface
- Voice Input: Ask questions using your microphone, powered by Groq Whisper.
- Advanced LLM: Powered by OpenAI GPT-OSS 120B through Groq.
- Source Citations: Answers include PDF filenames and page references.
- Optimized Performance: Cached embedding model for faster repeated document processing.
- Error Handling: Validation for invalid PDFs and documents without readable text.

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| Frontend | Streamlit |
| Framework | LangChain |
| LLM | openai/gpt-oss-120b |
| Inference | Groq API |
| Embeddings | Hugging Face all-MiniLM-L6-v2 |
| Vector Store | FAISS |
| PDF Processing | PyPDF |

## Architecture

```mermaid
flowchart TD
    A[PDF Documents] --> B[Text Extraction]
    B --> C[Text Chunking]
    C --> D[Vector Embeddings]
    D --> E[FAISS Vector Store]
    F[User Query] --> G[Semantic Retrieval]
    E --> G
    G --> H[Groq LLM]
    F --> H
    H --> I[Generated Response]
```

## Project Structure

```text
InsightRAG/
├── app.py
├── rag_backend.py
├── requirements.txt
├── .gitignore
└── readme.md
```

## Installation and Setup

### 1. Create a virtual environment

```bash
python -m venv venv
```

Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API key

Create a `.env` file in the project directory:

```env
GROQ_API_KEY=your_api_key_here
```

Obtain an API key from the [Groq Console](https://console.groq.com/keys).

### 4. Run the application

```bash
streamlit run app.py
```

Access the application at `http://localhost:8501`.

## Usage

1. Upload one or more PDF documents.
2. Process the uploaded documents.
3. Ask questions about the document content.
4. Explore responses and ask follow-up questions.

## Configuration

RAG parameters can be adjusted in `rag_backend.py`.

| Parameter | Default |
|---|---|
| Chunk Size | 1000 |
| Chunk Overlap | 200 |
| Retrieval Count | 3 |
| LLM | openai/gpt-oss-120b |