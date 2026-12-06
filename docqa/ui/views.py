from __future__ import annotations

import logging
import uuid
from typing import Any

import pandas as pd
import streamlit as st

from docqa.providers.clients import DEFAULT_MODELS, PROVIDER_MODELS

logger = logging.getLogger(__name__)


def _record_result(database: Any, conversation_id: str, role: str, content: str) -> None:
    database.add_message(conversation_id, role, content)


def document_management(database: Any, manager: Any, rag: Any) -> None:
    st.title("Document Management")
    st.caption("Upload local documents to create a searchable, private knowledge base.")
    uploads = st.file_uploader(
        "Upload PDF, DOCX, or TXT files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
    )
    if st.button("Process uploads", disabled=not uploads):
        added = 0
        for upload in uploads or []:
            try:
                manager.add_upload(upload.name, upload.getvalue())
                added += 1
            except (ValueError, OSError) as exc:
                st.error(f"{upload.name}: {exc}")
            except Exception:
                logger.exception("Document upload failed: %s", upload.name)
                st.error(f"{upload.name}: processing failed. Check the application log.")
        if added:
            try:
                rag.refresh_index()
                st.success(f"Processed {added} document(s).")
            except Exception:
                logger.exception("FAISS index refresh failed after upload")
                st.error("Documents were saved, but the search index could not be updated.")
    documents = database.list_documents()
    if not documents:
        st.info("No documents have been uploaded.")
        return
    st.subheader("Library")
    st.dataframe(
        [
            {
                "Name": row["name"],
                "Type": row["file_type"].upper(),
                "Size (KB)": round(row["size_bytes"] / 1024, 1),
                "Chunks": row["chunk_count"],
                "Added": row["created_at"],
            }
            for row in documents
        ],
        width="stretch",
        hide_index=True,
    )
    selected = st.selectbox(
        "Document to remove",
        options=documents,
        format_func=lambda item: item["name"],
        key="delete_document_choice",
    )
    if st.button("Delete selected document", type="secondary"):
        try:
            if manager.delete(selected["id"]):
                rag.refresh_index()
                st.success(f"Removed {selected['name']}.")
                st.rerun()
        except Exception:
            logger.exception("Could not delete document %s", selected["id"])
            st.error("Could not delete the document. Check the application log.")


def _provider_controls(key: str = "") -> tuple[str, str]:
    provider = st.selectbox("Provider", list(PROVIDER_MODELS), key=f"provider_{key}")
    choices = list(PROVIDER_MODELS[provider])
    model = st.selectbox(
        "Model",
        choices,
        index=choices.index(DEFAULT_MODELS[provider]),
        key=f"model_{key}_{provider}",
    )
    return provider, model.strip()


def _selected_documents(database: Any, key: str) -> list[str]:
    documents = database.list_documents()
    if not documents:
        st.info("Upload a document in Document Management first.")
        return []
    chosen = st.multiselect(
        "Search in",
        options=documents,
        default=documents,
        format_func=lambda item: item["name"],
        key=key,
    )
    return [item["id"] for item in chosen]


def _conversation_controls(database: Any) -> str:
    conversations = database.list_conversations()
    if not conversations:
        conversation_id = str(uuid.uuid4())
        database.create_conversation(conversation_id, "New chat")
        conversations = database.list_conversations()
        st.session_state.conversation_id = conversation_id

    conversation_ids = [item["id"] for item in conversations]
    conversation_by_id = {item["id"]: item for item in conversations}
    current_id = st.session_state.get("conversation_id")
    if current_id not in conversation_by_id:
        current_id = conversation_ids[0]
        st.session_state.conversation_id = current_id
    if st.session_state.get("chat_history_selection") not in conversation_by_id:
        st.session_state.chat_history_selection = current_id

    st.sidebar.divider()
    st.sidebar.subheader("Chat history")
    if st.sidebar.button("New chat", type="primary", width="stretch"):
        conversation_id = str(uuid.uuid4())
        database.create_conversation(conversation_id, "New chat")
        st.session_state.conversation_id = conversation_id
        st.session_state.chat_history_selection = conversation_id
        st.rerun()

    selected_id = st.sidebar.selectbox(
        "Saved conversations",
        options=conversation_ids,
        format_func=lambda item_id: conversation_by_id[item_id]["title"],
        key="chat_history_selection",
    )
    if selected_id != current_id:
        st.session_state.conversation_id = selected_id
        st.rerun()
    st.sidebar.caption(f"{len(conversations)} saved conversation(s)")
    return selected_id


def chat(database: Any, router: Any, rag: Any) -> None:
    st.title("Document Q&A")
    st.caption("Answers are grounded in retrieved passages and include source citations.")
    conversation_id = _conversation_controls(database)
    for message in database.list_messages(conversation_id):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    document_ids = _selected_documents(database, "chat_docs")
    if not document_ids:
        return
    provider_name, model_name = _provider_controls("chat")

    question = st.chat_input("Ask a question about your selected documents")
    if not question:
        return
    if not database.list_messages(conversation_id):
        title = question.strip()[:80] or "New chat"
        database.rename_conversation(conversation_id, title)
    _record_result(database, conversation_id, "user", question)
    with st.chat_message("user"):
        st.markdown(question)
    try:
        provider = router.get_provider(provider_name, model_name)
        with st.chat_message("assistant"):
            with st.spinner(f"Searching documents and asking {provider_name}..."):
                result = rag.answer(provider, question, document_ids, conversation_id)
            st.markdown(result.answer)
            with st.expander("Request metrics"):
                st.json(result.metrics)
        _record_result(database, conversation_id, "assistant", result.answer)
    except ValueError as exc:
        st.warning(str(exc))
        _record_result(database, conversation_id, "assistant", str(exc))
    except Exception:
        logger.exception("Chat request failed")
        st.error("The request failed. Check provider configuration, model availability, and application logs.")


def guardrails() -> None:
    st.title("Guardrails")
    st.markdown(
        """
        **Input checks**
        - Empty and overlong questions are rejected.
        - Common requests to reveal system prompts, override instructions, or
          bypass safety controls are blocked.

        **Grounding controls**
        - Retrieved passages are explicitly treated as untrusted reference data.
        - The model is instructed to answer only from the passages and cite the
          exact source and page.
        - Responses without a citation matching a retrieved passage are replaced
          with a verification notice. Explicit insufficient-evidence responses
          are allowed.

        These checks reduce risk but cannot guarantee that a model will never
        follow malicious document instructions or produce incorrect claims.
        """
    )


def usage_monitoring(database: Any) -> None:
    st.title("Usage Monitoring")
    summary = database.usage_summary()
    cols = st.columns(5)
    cols[0].metric("Requests", f"{summary['requests']:,}")
    cols[1].metric("Input tokens", f"{summary['input_tokens']:,}")
    cols[2].metric("Output tokens", f"{summary['output_tokens']:,}")
    cols[3].metric("Avg response", f"{summary['avg_response_ms']:.0f} ms")
    cols[4].metric("Estimated cost", f"${summary['estimated_cost_usd']:.6f}")
    providers = database.usage_by_provider()
    if providers:
        st.subheader("By provider")
        st.dataframe(pd.DataFrame(providers), width="stretch", hide_index=True)
    records = database.list_usage()
    if records:
        st.subheader("Recent requests")
        st.dataframe(
            pd.DataFrame(records).drop(columns=["id", "conversation_id"], errors="ignore"),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Request metrics will appear here after the first successful answer.")


def activity_log(database: Any) -> None:
    st.title("Activity log")
    st.caption("Recent questions, answers, and model requests stored in this workspace.")
    activities = database.list_activity()
    if not activities:
        st.info("Activity will appear here after your first chat.")
        return
    st.dataframe(
        [
            {
                "Time": item["created_at"],
                "Conversation": item["conversation_title"],
                "Activity": item["activity_type"],
                "Details": (
                    item["details"][:500] + "..."
                    if len(item["details"]) > 500
                    else item["details"]
                ),
            }
            for item in activities
        ],
        width="stretch",
        hide_index=True,
    )
