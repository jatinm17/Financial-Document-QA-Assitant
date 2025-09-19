#  Financial Document Q&A Assistant

This is an interactive web application built with Streamlit that allows you to upload financial documents (PDF, Excel, CSV), automatically extract key information, and ask questions about them using a locally-run Large Language Model (LLM) via Ollama.

The application leverages a Retrieval-Augmented Generation (RAG) pipeline to provide accurate, context-aware answers, ensuring that the LLM's responses are grounded in the data from your documents. This makes it a powerful tool for financial analysts, researchers, and anyone who needs to quickly query and understand complex financial reports.

!(placeholder.png)
*(Replace placeholder.png with a screenshot of your app)*

## Features

* **Multi-Format Document Upload**: Supports PDF, Excel (`.xlsx`, `.xls`), and CSV files.
* **Automated Data Extraction**:
    * Extracts plain text and tables from PDFs using `pdfplumber`.
    * Parses all sheets from Excel files into dataframes using `pandas`.
* **Financial Metrics Detection**: Automatically scans the document text and tables to identify and highlight key financial metrics like Revenue, Net Income, EBITDA, Assets, Liabilities, etc.
* **Semantic Search Engine**:
    * Chunks document text into manageable pieces.
    * Uses `sentence-transformers` to create high-quality vector embeddings for the text chunks.
    * Builds a local, efficient `FAISS` vector index for fast similarity searches.
* **Private & Local Q&A**: Integrates with **Ollama** to run powerful LLMs (like Llama 3, Mistral, gpt-4o-mini) entirely on your local machine, ensuring data privacy and security.
* **Interactive Chat Interface**: A user-friendly chat to ask questions and receive answers based on the uploaded documents.
* **Persistent Vector Store**: Saves the FAISS index and document chunks to disk, so you don't need to re-process documents every time you run the app.

---

##  How It Works (RAG Pipeline)

The application follows a Retrieval-Augmented Generation (RAG) architecture to provide answers.

1.  **Ingestion & Parsing**: You upload your financial documents. The app uses specialized libraries to parse the content into raw text and structured tables.
2.  **Chunking**: The extracted text is divided into smaller, overlapping chunks. This is crucial for the embedding model to capture specific contextual details.
3.  **Embedding & Indexing**: Each text chunk is converted into a numerical vector (an "embedding") using a Sentence Transformer model. These vectors are then stored in a FAISS index, which is a highly efficient library for similarity searching.
4.  **Retrieval**: When you ask a question, your question is also converted into a vector. The FAISS index is then queried to find the text chunks with vectors most similar to your question's vector.
5.  **Generation**: The most relevant text chunks (the "context") are combined with your original question into a detailed prompt. This prompt is sent to the local Ollama LLM.
6.  **Response**: The LLM generates an answer based *only* on the provided context, ensuring the response is factual and derived directly from your documents. The answer is then displayed in the chat interface.

This process prevents the LLM from hallucinating and forces it to act as a pure reasoning engine over the provided data.

---

##  Technology Stack

* **Application Framework**: Streamlit
* **LLM Hosting**: Ollama
* **Vector Embeddings**: Sentence-Transformers (`all-MiniLM-L6-v2`)
* **Vector Store**: FAISS (Facebook AI Similarity Search)
* **Data Parsing**:
    * PDFs: `pdfplumber`
    * Excel/CSV: `pandas` & `openpyxl`
* **Core Libraries**: `requests`, `numpy`

---

##  Getting Started

Follow these steps to set up and run the application on your local machine.

### 1. Prerequisites

* **Python**: Ensure you have Python 3.9 or newer installed.
* **Ollama**: You must have **Ollama** installed and running.
    * Download it from [ollama.com](https://ollama.com/).
    * After installation, pull a model to use for Q&A. The app defaults to `llama3`, which is a good, small model. Run the following command in your terminal:
        ```bash
        ollama pull llama3
        ```
    * Make sure the Ollama server is running in the background.

### 2. Installation

First, clone the repository (or save the `app.py` script in a new folder).

```bash
git clone <your-repo-url>
cd <your-repo-folder>