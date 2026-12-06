from __future__ import annotations

import logging

import streamlit as st

from docqa.config import DATABASE_PATH, INDEX_PATH, UPLOAD_DIR, ensure_data_dirs
from docqa.database.store import Database
from docqa.documents.manager import DocumentManager
from docqa.providers.router import ProviderRouter
from docqa.rag.service import RAGService
from docqa.ui import views

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="Document Q&A | Multi-Provider",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading local embeddings and document index...")
def services() -> tuple[Database, DocumentManager, RAGService, ProviderRouter]:
    ensure_data_dirs()
    database = Database(DATABASE_PATH)
    manager = DocumentManager(database, UPLOAD_DIR)
    rag = RAGService(database, INDEX_PATH, embeddings=None)
    return database, manager, rag, ProviderRouter()


st.markdown(
    """
    <style>
    .block-container {
        max-width: 1440px;
        padding: 2.2rem 2rem 3rem;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #11182a 0%, #0c1220 100%);
        border-right: 1px solid #26314a;
    }
    [data-testid="stMetric"] {
        background: #141d30;
        border: 1px solid #283550;
        border-radius: 14px;
        padding: 1rem 1.1rem;
    }
    [data-testid="stChatMessage"] {
        background: #121b2c;
        border: 1px solid #25324a;
        border-radius: 14px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.7rem;
    }
    .stButton > button {
        border-radius: 10px;
        transition: border-color 120ms ease, transform 120ms ease;
    }
    .stButton > button:hover {
        border-color: #9c8cff;
        transform: translateY(-1px);
    }
    h1, h2, h3 { letter-spacing: -0.025em; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.sidebar.title("📚 Document Q&A")
st.sidebar.caption("Gemini + Groq · Local workspace")
page = st.sidebar.radio(
    "Workspace",
    [
        "Document Management",
        "Chat",
        "Activity Log",
        "Guardrails",
        "Usage Monitoring",
    ],
)

try:
    database, manager, rag, router = services()
    if page == "Document Management":
        views.document_management(database, manager, rag)
    elif page == "Chat":
        views.chat(database, router, rag)
    elif page == "Activity Log":
        views.activity_log(database)
    elif page == "Guardrails":
        views.guardrails()
    else:
        views.usage_monitoring(database)
except Exception:
    logger.exception("Application initialization or page rendering failed")
    st.error(
        "The application could not start this page. Review the terminal logs and "
        "check that the required packages are installed."
    )
