import streamlit as st

from config import settings

from src.document_processing.pdf_loader import load_pdf
from src.document_processing.chunker import split_pages
from src.embeddings.embedding_service import GeminiEmbeddings
from src.vector_store.faiss_manager import FaissStore
from src.retrieval.retriever import retrieve
from src.generation.llm_service import GeminiAnswerer

from src.web_scraping.web_pipeline import (
    extract_urls,
    validate_url,
    scrape_direct_urls,
    scrape_search_results,
    chunk_web_pages,
    retrieve_web_chunks,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DocuMind | Document Q&A using RAG & Web Scraping",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# CUSTOM THEME / CSS
# --------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    :root { --ink:#172033; --muted:#55627A; --indigo:#4F46E5; --blue:#2563EB; --line:#DDE1F5; }

    .stApp, .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, .stApp button {
        font-family:'Plus Jakarta Sans', 'Segoe UI', sans-serif;
    }
    .stApp {
        color:var(--ink);
        background:radial-gradient(circle at 90% 0%, rgba(37,99,235,.10), transparent 32%),
                   linear-gradient(180deg,#F3F2FF 0%,#F5F8FF 100%);
    }
    [data-testid="stHeader"] { background:transparent; }
    #MainMenu, footer, [data-testid="stDecoration"] { visibility:hidden; height:0; }
    .block-container { max-width:1180px; padding-top:2.5rem; padding-bottom:3rem; }
    h2, h3 { color:var(--ink); letter-spacing:-.02em; }
    hr { border-color:var(--line); }

    /* Hero */
    .hero-card {
        background:linear-gradient(120deg,#312E81 0%,#4F46E5 52%,#2563EB 100%);
        padding:2.2rem 2.4rem; border-radius:22px; margin-bottom:1.6rem;
        box-shadow:0 16px 36px rgba(67,56,202,.24);
    }
    .hero-card h1 { color:#FFF; font-size:3rem; font-weight:800; letter-spacing:-.04em; margin:0; padding:0; }
    .hero-card .subtitle { color:#FFF; font-size:1.2rem; font-weight:600; margin:.4rem 0 1.1rem; }
    .hero-card .desc { color:#E0E7FF; max-width:68ch; line-height:1.65; margin:1.1rem 0 0; }
    .badges { display:flex; flex-wrap:wrap; gap:.5rem; }
    .badges span {
        color:#FFF; background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.34);
        border-radius:999px; padding:.3rem .8rem; font-size:.8rem; font-weight:600;
    }

    /* Sidebar */
    [data-testid="stSidebar"] { background:#ECEBFD; border-right:1px solid var(--line); }
    .sidebar-brand {
        background:linear-gradient(135deg,#312E81,#2563EB); border-radius:16px; padding:1.1rem;
    }
    .sidebar-brand strong { color:#FFF; font-size:1.25rem; }
    .sidebar-brand p { color:#E0E7FF; font-size:.8rem; line-height:1.5; margin:.35rem 0 0; }
    .side-title {
        font-weight:700; color:#312E81; border-top:1px solid #CFD0F3;
        padding-top:.9rem; margin-top:.5rem;
    }
    [data-testid="stSidebar"] [data-testid="stMetric"] { padding:.7rem .8rem; }
    [data-testid="stSidebar"] [data-testid="stMetricValue"] { font-size:1.15rem; }

    /* Cards */
    [data-testid="stFileUploader"] section {
        background:#FFF; border:2px dashed #A5B4FC; border-radius:14px;
    }
    [data-testid="stExpander"] { background:#FFF; border:1px solid var(--line); border-radius:13px; }
    [data-testid="stMetric"] {
        background:#FFF; border:1px solid var(--line); border-top:4px solid var(--indigo);
        border-radius:16px; padding:1rem 1.15rem; box-shadow:0 6px 18px rgba(49,46,129,.09);
    }
    [data-testid="stMetricLabel"] { color:var(--muted); }
    [data-testid="stMetricValue"] { color:#3730A3; font-weight:800; }
    [data-testid="stAlert"] { border-radius:12px; }
    .step-card {
        background:#FFF; border:1px solid var(--line); border-radius:16px;
        padding:1.2rem; margin-bottom:.8rem; min-height:11rem;
        box-shadow:0 6px 18px rgba(49,46,129,.07);
    }
    .step-card .icon { font-size:1.5rem; }
    .step-card b { display:block; margin:.4rem 0 .25rem; }
    .step-card .text { color:var(--muted); font-size:.9rem; }
    .permission-card {
        background:linear-gradient(90deg,#EEF2FF,#EFF6FF); border:1px solid #A5B4FC;
        border-left:6px solid var(--indigo); border-radius:14px;
        padding:1rem 1.2rem; margin:.5rem 0 .8rem;
    }
    .permission-card b { font-size:1.1rem; color:#312E81; }
    .permission-card div { color:var(--muted); font-size:.9rem; margin-top:.2rem; }

    /* Buttons */
    .stButton button {
        border-radius:11px; border:1px solid #C7CBF0; background:#FFF;
        font-weight:600; min-height:2.7rem; transition:all .18s ease;
    }
    .stButton button:hover {
        border-color:var(--indigo); color:var(--indigo); transform:translateY(-1px);
        box-shadow:0 6px 16px rgba(79,70,229,.16);
    }
    .stButton button[kind="primary"], .stButton button[data-testid="stBaseButton-primary"] {
        background:linear-gradient(135deg,#4F46E5,#2563EB); border:0; color:#FFF;
    }
    .stButton button[kind="primary"]:hover,
    .stButton button[data-testid="stBaseButton-primary"]:hover { color:#FFF; }
    .stButton button:disabled { opacity:.5; transform:none; box-shadow:none; }

    /* Chat: assistant is white, user is indigo tinted */
    [data-testid="stChatMessage"] {
        background:#FFF; border:1px solid var(--line); border-left:4px solid var(--blue);
        border-radius:16px; padding:1rem 1.1rem; margin-bottom:.8rem;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]),
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background:#E6E7FF; border-color:#C7CBF5; border-left-color:var(--indigo);
    }

    @media (max-width:768px) {
        .block-container { padding:3rem 1rem 2rem; }
        .hero-card { padding:1.4rem; }
        .hero-card h1 { font-size:2.2rem; }
        .hero-card .subtitle { font-size:1rem; }
        .step-card { min-height:0; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_web" not in st.session_state:
    st.session_state.pending_web = None


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def display_pdf_sources(sources):
    """Display retrieved PDF passages, including an empty state."""

    with st.expander("📄 PDF source passages", expanded=False):

        if not sources:
            st.info("No PDF passages were retrieved.")
            return

        for index, source in enumerate(sources, start=1):

            filename = (
                source.get("source_filename")
                or source.get("filename")
                or source.get("source")
                or "Unknown PDF"
            )

            page_number = (
                source.get("page_number")
                or source.get("page")
                or "Unknown"
            )

            passage_text = (
                source.get("text")
                or source.get("content")
                or "Passage text is unavailable."
            )

            st.markdown(
                f"**{index}. {filename} — page {page_number}**"
            )
            st.write(passage_text)

            if index < len(sources):
                st.divider()


def display_web_sources(web_sources):
    """Display retrieved webpage passages, including an empty state."""

    with st.expander("🌐 Scraped webpage passages", expanded=False):

        if not web_sources:
            st.info("No webpage passages were retrieved.")
            return

        for index, source in enumerate(web_sources, start=1):

            title = (
                source.get("source_title")
                or source.get("title")
                or "Untitled webpage"
            )

            url = (
                source.get("source_url")
                or source.get("url")
                or ""
            )

            similarity = source.get("similarity")

            passage_text = (
                source.get("text")
                or source.get("content")
                or "Passage text is unavailable."
            )

            if url:
                st.markdown(f"**{index}. [{title}]({url})**")
            else:
                st.markdown(f"**{index}. {title}**")

            if similarity is not None:
                st.caption(f"Similarity score: {similarity:.3f}")

            st.write(passage_text)

            if index < len(web_sources):
                st.divider()


# --------------------------------------------------
# SIDEBAR — DOCUMENTS & RETRIEVAL SETTINGS
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-brand">
            <strong>📚 DocuMind</strong>
            <p>Answers from your PDFs, with approved public webpages when needed.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-title">📂 Document upload</div>', unsafe_allow_html=True)

    uploads = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more text-based PDF documents.",
    )

    st.markdown('<div class="side-title">⚙️ Retrieval configuration</div>', unsafe_allow_html=True)
    st.caption("Tune how your documents are split and searched.")

    with st.expander("⚙️ Retrieval settings", expanded=True):

        chunk_size = st.slider(
            "Chunk size (characters)",
            300,
            1500,
            settings.chunk_size,
            100,
        )

        overlap = st.slider(
            "Chunk overlap",
            0,
            300,
            settings.chunk_overlap,
            25,
        )

        top_k = st.slider(
            "PDF passages (Top-K)",
            1,
            8,
            4,
        )

        web_top_k = st.slider(
            "Web passages (Top-K)",
            1,
            8,
            5,
        )

        max_pages = st.slider(
            "Maximum webpages to scrape",
            1,
            8,
            5,
        )

    st.markdown('<div class="side-title">🔌 Service status</div>', unsafe_allow_html=True)

    api_col, web_col = st.columns(2)

    with api_col:
        st.metric(
            "Gemini API",
            "Ready" if settings.gemini_api_key else "Missing",
        )

    with web_col:
        st.metric("Web access", "Available")

    st.caption(
        "External webpages are accessed only after you approve the request."
    )

    process_clicked = st.button(
        "🚀 Process documents",
        type="primary",
        use_container_width=True,
        disabled=not uploads or not settings.gemini_api_key,
    )

    if process_clicked:

        try:

            all_pages = []

            for upload in uploads:
                all_pages.extend(
                    load_pdf(
                        upload.getvalue(),
                        upload.name,
                    )
                )

            chunks = split_pages(
                all_pages,
                chunk_size,
                overlap,
            )

            if not chunks:

                st.error(
                    "No readable text was found in the uploaded PDFs."
                )

            else:

                with st.spinner(
                    "Creating embeddings and building the PDF index..."
                ):

                    embedder = GeminiEmbeddings(
                        settings.gemini_api_key,
                        settings.embedding_model,
                    )

                    vectors = embedder.embed_documents(
                        [chunk["text"] for chunk in chunks]
                    )

                    store = FaissStore()
                    store.build(vectors, chunks)

                    st.session_state.store = store
                    st.session_state.embedder = embedder
                    st.session_state.chunks_count = len(chunks)

                    st.session_state.documents = [
                        upload.name for upload in uploads
                    ]

                    st.session_state.chunk_size = chunk_size
                    st.session_state.overlap = overlap

                    st.session_state.messages = []
                    st.session_state.pending_web = None

                st.success(
                    f"Indexed {len(chunks)} passages from {len(uploads)} PDF(s)."
                )
                st.toast("Your document knowledge base is ready.", icon="✅")

        except Exception as exc:
            st.error(f"Could not process documents: {exc}")


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

technologies = [
    "🐍 Python",
    "🎈 Streamlit",
    "✨ Gemini API",
    "🧬 Text Embeddings",
    "🗂️ FAISS",
    "🔎 Retrieval-Augmented Generation (RAG)",
    "🌐 Web Scraping",
]
badges = "".join(f"<span>{name}</span>" for name in technologies)

st.markdown(
    f"""
    <div class="hero-card">
        <h1>DocuMind</h1>
        <div class="subtitle">Document Q&amp;A System using Retrieval-Augmented Generation (RAG) &amp; Web Scraping</div>
        <div class="badges">{badges}</div>
        <p class="desc">Upload PDF documents, ask questions and see the passages retrieved for each answer. When more information is needed, DocuMind can extend the answer using publicly accessible webpages, only after you give permission.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


if "store" not in st.session_state:

    st.markdown("### 👋 Get started")

    st.info(
        "Upload your PDF files from the sidebar and select "
        "**Process documents** to build your searchable knowledge base."
    )

    st.markdown("### 🧭 How it works")

    steps = [
        ("📄", "PDF extraction", "Read text from your uploaded files."),
        ("✂️", "Smart chunking", "Split content into searchable passages."),
        ("🧠", "Semantic retrieval", "Find relevant context with Gemini embeddings and FAISS."),
        ("💬", "Grounded answers", "Generate answers and show the source passages."),
    ]

    for column, (icon, name, text) in zip(st.columns(4), steps):
        column.markdown(
            f'<div class="step-card"><div class="icon">{icon}</div>'
            f'<b>{name}</b><div class="text">{text}</div></div>',
            unsafe_allow_html=True,
        )

else:

    # ----------------------------------------------
    # KNOWLEDGE BASE OVERVIEW
    # ----------------------------------------------

    st.markdown("### 📊 Knowledge base overview")

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    with metric_col1:
        st.metric(
            "🧩 Indexed passages",
            st.session_state.chunks_count,
            help="Total PDF chunks stored in the FAISS index.",
        )

    with metric_col2:
        st.metric(
            "📄 Indexed documents",
            len(st.session_state.documents),
        )

    with metric_col3:
        st.metric(
            "📏 Chunk size",
            f"{st.session_state.chunk_size:,} chars",
        )

    with st.expander("📁 View indexed documents", expanded=False):
        for name in st.session_state.documents:
            st.write(f"📄 {name}")

    st.divider()

    # ----------------------------------------------
    # CHAT HISTORY
    # ----------------------------------------------

    st.markdown("### 💬 Conversation")
    st.caption(
        "Ask a question about your indexed PDFs. If outside information is needed, "
        "the app will request permission before accessing webpages."
    )

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message["role"] == "assistant":

                display_pdf_sources(
                    message.get("sources", [])
                )

                display_web_sources(
                    message.get("web_sources", [])
                )

    # ----------------------------------------------
    # PERMISSION-BASED WEB SCRAPING
    # ----------------------------------------------

    pending = st.session_state.pending_web

    if pending:

        st.divider()
        st.markdown(
            '<div class="permission-card"><b>🔐 External source permission</b>'
            '<div>No webpage is accessed unless you approve it below.</div></div>',
            unsafe_allow_html=True,
        )

        if pending["urls"]:

            st.warning(
                "You supplied an external webpage URL. May I access this URL, "
                "extract its content, and retrieve relevant passages?"
            )

        else:

            st.warning(
                "The uploaded PDFs do not contain enough information to answer "
                "this question. May I discover public webpages, scrape their "
                "content, and retrieve relevant passages?"
            )

        col_yes, col_no = st.columns([1, 1])

        with col_yes:

            if st.button(
                "✅ Yes, access webpages",
                type="primary",
                key="approve_web_scrape",
                use_container_width=True,
            ):

                try:

                    with st.spinner(
                        "Accessing webpages, extracting content and retrieving passages..."
                    ):

                        # DIRECT URL: skip search discovery.
                        if pending["urls"]:

                            pages = scrape_direct_urls(
                                pending["urls"][:max_pages]
                            )

                        # SEARCH QUERY: discover webpages first.
                        else:

                            pages = scrape_search_results(
                                pending["question"],
                                max_results=max_pages,
                                max_pages=max_pages,
                            )

                        # Chunk extracted webpage content.
                        web_chunks = chunk_web_pages(
                            pages,
                            st.session_state.chunk_size,
                            st.session_state.overlap,
                        )

                        web_sources = []

                        if not web_chunks:

                            answer = (
                                "I could not extract readable content from the "
                                "supplied or discovered webpages. The websites "
                                "may block automated access, require JavaScript, "
                                "or contain no extractable article text."
                            )

                        else:

                            # Generate embeddings for scraped content.
                            web_vectors = (
                                st.session_state.embedder.embed_documents(
                                    [chunk["text"] for chunk in web_chunks]
                                )
                            )

                            # Embed the user's question.
                            query_vector = (
                                st.session_state.embedder.embed_query(
                                    pending["question"]
                                )
                            )

                            # Retrieve relevant webpage passages.
                            web_sources = retrieve_web_chunks(
                                web_chunks,
                                web_vectors,
                                query_vector,
                                web_top_k,
                            )

                            if not web_sources:

                                answer = (
                                    "The webpages were accessed and their content "
                                    "was extracted, but no relevant passages were "
                                    "retrieved for your question. I cannot provide "
                                    "a reliable answer from the available webpage content."
                                )

                            else:

                                # Generate an answer grounded in both sources.
                                answerer = GeminiAnswerer(
                                    settings.gemini_api_key,
                                    settings.answer_model,
                                )

                                answer = answerer.answer_with_web(
                                    pending["question"],
                                    pending["passages"],
                                    web_sources,
                                    pending["history"],
                                )

                        # Save answer and source passages.
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": pending["passages"],
                            "web_sources": web_sources,
                        })

                    st.session_state.pending_web = None
                    st.toast("Webpage retrieval completed.", icon="🌐")
                    st.rerun()

                except Exception as exc:
                    st.error(f"Web scraping failed: {exc}")

        with col_no:

            if st.button(
                "✋ No, use PDF only",
                key="decline_web_scrape",
                use_container_width=True,
            ):

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": (
                        "Okay. I will not access external webpages. "
                        "I will use only the uploaded PDFs and will "
                        "not invent information that they do not contain."
                    ),
                    "sources": pending["passages"],
                    "web_sources": [],
                })

                st.session_state.pending_web = None
                st.rerun()

    # ----------------------------------------------
    # USER QUESTION
    # ----------------------------------------------

    question = st.chat_input(
        "Ask about your PDFs or paste a webpage URL...",
        disabled=bool(st.session_state.pending_web),
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question,
        })

        history = st.session_state.messages[-7:-1]

        try:

            # Extract URLs before classifying the question.
            supplied_urls = extract_urls(question)

            # Reject unsupported URL schemes or destinations.
            invalid_urls = [
                url for url in supplied_urls
                if not validate_url(url)
            ]

            if invalid_urls:

                st.error(
                    "One or more supplied URLs are invalid or unsupported. "
                    "Please provide publicly accessible HTTP/HTTPS URLs."
                )

                st.stop()

            with st.spinner("Retrieving relevant PDF passages..."):

                query_vector = (
                    st.session_state.embedder.embed_query(question)
                )

                passages = retrieve(
                    st.session_state.store,
                    query_vector,
                    top_k,
                )

                answerer = GeminiAnswerer(
                    settings.gemini_api_key,
                    settings.answer_model,
                )

                # Explicitly supplied URLs take priority.
                if supplied_urls:
                    route = "web"

                else:
                    route = answerer.classify_question(
                        question,
                        passages,
                        history,
                    )

                if route == "web":

                    # Wait for explicit permission before scraping.
                    st.session_state.pending_web = {
                        "question": question,
                        "passages": passages,
                        "history": history,
                        "urls": supplied_urls,
                    }

                else:

                    answer = answerer.answer(
                        question,
                        passages,
                        history,
                    )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": passages,
                        "web_sources": [],
                    })

            st.rerun()

        except Exception as exc:
            st.error(f"Something went wrong: {exc}")

    # ----------------------------------------------
    # CLEAR CONVERSATION
    # ----------------------------------------------

    st.divider()

    clear_col, _ = st.columns([1, 4])

    with clear_col:

        if st.button(
            "🗑️ Clear conversation",
            use_container_width=True,
        ):

            st.session_state.messages = []
            st.session_state.pending_web = None
            st.rerun()