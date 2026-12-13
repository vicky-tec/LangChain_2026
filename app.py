import hashlib
import tempfile
from pathlib import Path

from google.genai.errors import APIError
from langchain_core.messages import AIMessage, HumanMessage
import streamlit as st

from AI_doc import (
    answer_pdf_question,
    create_pdf_retriever,
    load_pdf_chunks,
    summarize_chunks,
)


st.set_page_config(page_title="PDF Summarizer")
st.title("AI PDF Summarizer")
st.write("Upload a PDF and summarize it with the Gemini API.")

uploaded_pdf = st.file_uploader("Choose a PDF", type=["pdf"])

st.session_state.setdefault("pdf_digest", None)
st.session_state.setdefault("pdf_chunks", [])
st.session_state.setdefault("pdf_retriever", None)
st.session_state.setdefault("pdf_summary", None)
st.session_state.setdefault("chat_messages", [])

if uploaded_pdf is None:
    st.info("Choose a PDF file to summarize or chat about.")
else:
    pdf_bytes = uploaded_pdf.getvalue()
    pdf_digest = hashlib.sha256(pdf_bytes).hexdigest()

    if pdf_digest != st.session_state.pdf_digest:
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_file:
                temp_file.write(pdf_bytes)
                temporary_path = Path(temp_file.name)

            with st.spinner("Reading the PDF and building local search..."):
                chunks = load_pdf_chunks(temporary_path)
                retriever = create_pdf_retriever(chunks)

            st.session_state.pdf_digest = pdf_digest
            st.session_state.pdf_chunks = chunks
            st.session_state.pdf_retriever = retriever
            st.session_state.pdf_summary = None
            st.session_state.chat_messages = []
        except (FileNotFoundError, ValueError) as error:
            st.error(str(error))
        except (APIError, RuntimeError) as error:
            st.error(f"Gemini API error: {error}")
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    if pdf_digest == st.session_state.pdf_digest:
        st.caption(
            f"Loaded {uploaded_pdf.name}; {len(st.session_state.pdf_chunks)} "
            "text chunks are indexed locally."
        )

        if st.button("Summarize PDF", type="primary"):
            try:
                with st.spinner("Summarizing with Gemini..."):
                    st.session_state.pdf_summary = summarize_chunks(
                        st.session_state.pdf_chunks
                    )
            except (APIError, RuntimeError) as error:
                st.error(f"Gemini API error: {error}")

        if st.session_state.pdf_summary:
            st.subheader("Summary")
            st.markdown(st.session_state.pdf_summary)

        st.divider()
        st.subheader("Chat with this PDF")

        for message in st.session_state.chat_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        question = st.chat_input("Ask a question about the uploaded PDF")
        if question:
            history = [
                HumanMessage(content=message["content"])
                if message["role"] == "user"
                else AIMessage(content=message["content"])
                for message in st.session_state.chat_messages
            ]
            with st.chat_message("user"):
                st.markdown(question)

            try:
                with st.chat_message("assistant"):
                    with st.spinner("Searching the PDF and asking Gemini..."):
                        answer = answer_pdf_question(
                            st.session_state.pdf_retriever,
                            question,
                            history,
                        )
                    st.markdown(answer)

                st.session_state.chat_messages.extend(
                    [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ]
                )
            except (APIError, RuntimeError) as error:
                st.error(f"Gemini API error: {error}")
