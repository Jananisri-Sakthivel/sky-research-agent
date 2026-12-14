# Research Desk – RAG Document Chatbot

## Project Description

Research Desk is an AI-powered Retrieval-Augmented Generation (RAG) application built using Python and Streamlit. It allows users to upload their own documents and ask questions based on the uploaded content.

The application uses Groq LLM for generating answers, FastEmbed for semantic search, and BM25 for keyword-based retrieval.

## Features

- Upload multiple documents.
- Supports PDF, DOCX, TXT, MD, CSV, and IPYNB files.
- AI-powered question answering.
- Semantic document search using FastEmbed.
- Keyword search using BM25.
- Hybrid search using Reciprocal Rank Fusion.
- Groq API integration.
- Displays relevant document passages as evidence.
- Adjustable answer settings.
- Conversation history.
- Download conversation as Markdown.
- Option to answer strictly from uploaded documents.

## Technologies Used

- Python
- Streamlit
- Groq API
- FastEmbed
- NumPy
- PyPDF
- Python-docx

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd Research-Desk-RAG-Chatbot
```

### 3. Install dependencies

```bash
pip install -U streamlit groq fastembed pypdf python-docx numpy
```

### 4. Run the application

```bash
streamlit run rag_app.py
```

## API Configuration

1. Get a Groq API key from https://console.groq.com/keys
2. Run the application.
3. Enter your Groq API key in the sidebar.
4. Upload your documents.
5. Start asking questions.

**Security:** Never upload your actual API key or `.env` file to GitHub.

## Project Structure

```text
Research-Desk-RAG-Chatbot/
│
├── rag_app.py
├── requirements.txt
└── README.md
```

## How It Works

1. User uploads documents.
2. The application extracts document text.
3. Text is divided into smaller passages.
4. FastEmbed generates semantic embeddings.
5. BM25 performs keyword-based retrieval.
6. Relevant passages are retrieved using hybrid search.
7. Groq LLM generates answers based on the retrieved information.

## Author

Jananisri Sakthivel

## Project Type

Artificial Intelligence | Machine Learning | Retrieval-Augmented Generation (RAG)
