# Document Q&A — RAG + Web Scraping

A Streamlit PDF question-answering application built around Retrieval-Augmented Generation (RAG). It answers from uploaded PDFs first. When the question requires external factual information that the PDFs do not contain, it asks permission before discovering public webpages, scraping their readable content, chunking it, embedding it, retrieving relevant passages, and generating a source-grounded answer.

This is an educational portfolio project, not a production security or crawling platform.

## Features

- Multiple PDF uploads and page-level text extraction with PyMuPDF.
- Overlapping PDF chunks with filename and page metadata.
- Gemini embeddings and an in-memory FAISS vector index for PDF retrieval.
- Gemini routing: document-grounded questions and derivable recommendations stay on the PDF route; external/current factual questions can request web access.
- Permission-based webpage discovery using the `ddgs` package.
- Public webpage extraction and boilerplate removal using Trafilatura.
- Webpage chunking, Gemini embeddings, cosine-similarity retrieval, and source URL attribution.
- Gemini answers that distinguish PDF evidence from scraped webpage evidence.
- No Tavily API key required. A Gemini API key is required for embeddings and generation.

## Architecture

```mermaid
flowchart TD
    A[Question] --> B[Gemini query embedding]
    B --> C[FAISS PDF Top-K retrieval]
    C --> D[Gemini route classifier]
    D --> E{Can PDF answer or support a recommendation?}
    E -->|Yes| F[Generate PDF-grounded / derived answer]
    E -->|No, external facts needed| G[Ask user permission]
    G -->|No| H[Stay PDF-only; do not guess]
    G -->|Yes| I[Discover public webpage URLs with DDGS]
    I --> J[Fetch and extract text with Trafilatura]
    J --> K[Clean and chunk webpage text]
    K --> L[Gemini embeddings]
    L --> M[Semantic Top-K retrieval]
    M --> N[Gemini answer with PDF + web evidence]
    F --> O[Show answer and PDF page citations]
    N --> P[Show answer, PDF citations and webpage URLs]
```

## Project structure

```text
document-qa-rag/
├── app.py
├── config.py
├── requirements.txt
├── .env.example
├── README.md
├── src/
│   ├── document_processing/   # PDF extraction and chunking
│   ├── embeddings/            # Gemini embeddings
│   ├── vector_store/          # FAISS PDF index
│   ├── retrieval/             # PDF Top-K retrieval
│   ├── generation/            # Question routing and Gemini answers
│   └── web_scraping/          # URL discovery, extraction, chunking, retrieval
└── tests/
```

## Setup on Windows / VS Code

1. Extract the ZIP and open the `document-qa-rag` folder in VS Code.
2. Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

3. Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

4. Copy `.env.example` to `.env` and add your Gemini API key:

```env
GEMINI_API_KEY=your_real_gemini_api_key
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_MODEL=gemini-3.5-flash-lite
```

Get a key from https://aistudio.google.com/app/apikey. Do not commit or share `.env`.

5. Start the application:

```bash
streamlit run app.py
```

## How to use

1. Upload one or more text-based PDFs in the sidebar.
2. Select **Process documents** and wait for the PDF index to finish.
3. Ask a question about the documents.
4. For questions answerable from the PDF, the app answers using retrieved PDF passages.
5. If the question requires external/current factual information, the app asks before accessing public webpages.
6. Select **Yes, search and scrape webpages** to discover candidate URLs, extract page text, chunk it, embed it, retrieve relevant chunks, and generate an answer. Select **No, use PDF only** to decline.
7. Expand the PDF and scraped webpage source panels to inspect evidence.

## How the web route works

- `ddgs` discovers candidate public webpage URLs for the user's question. It is URL discovery, not the RAG retrieval step.
- Trafilatura fetches pages and extracts their main readable text while removing much of the navigation/boilerplate.
- Extracted text is divided into overlapping chunks with title and URL metadata.
- Gemini creates embeddings for those chunks and the user's query.
- Cosine similarity ranks the chunks; only the most relevant passages are passed to Gemini.
- Gemini generates an answer grounded in the retrieved passages and the app displays their source URLs.

This is web-enabled RAG because scraped content is processed and semantically retrieved before generation. Scraping alone would not be RAG.

## Tests

```bash
pytest -q
```

Unit tests cover chunking, source metadata, and similarity ranking. They do not call live Gemini APIs or crawl the web.

## Limitations and responsible use

- Search discovery and scraping can fail, return irrelevant pages, or be blocked. Some pages require JavaScript and are not extractable by Trafilatura.
- Respect each site's terms, robots.txt guidance, rate limits, copyright, and access restrictions. Do not bypass logins, paywalls, CAPTCHAs, or anti-bot controls.
- The app fetches a small number of candidate pages per approved question; it is not a general-purpose crawler.
- Scanned/image-only PDFs need OCR; OCR is not included.
- PDF FAISS index is in Streamlit session memory and is rebuilt when documents are processed. Web chunks are embedded and retrieved per approved question, not permanently stored.
- Gemini calls require internet access and may incur usage costs or rate limits.
- The route classifier is an LLM judgement and can misclassify a question. Verify important answers against the original sources.
- This is not a production multi-user deployment or confidential-document security system.

## License

MIT License.
