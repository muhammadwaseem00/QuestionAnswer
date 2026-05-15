from __future__ import annotations

import base64
import tempfile
from pathlib import Path

import streamlit as st

from agent import (
    DEFAULT_MODEL,
    MAX_DOC_CHARS,
    SYSTEM,
    answer_question,
    extract_pdf_text,
    make_client,
)

IMAGE_SYSTEM = (
    "Answer the user's question by inspecting the uploaded image. "
    "If the image does not contain enough information, say so clearly."
)


st.set_page_config(page_title="Document & Image Q&A", page_icon="?", layout="centered")


@st.cache_data(show_spinner=False)
def extract_uploaded_pdf(file_bytes: bytes) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = Path(tmp.name)

    try:
        return extract_pdf_text(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def answer_image_question(
    image_bytes: bytes,
    mime_type: str,
    question: str,
    model: str,
) -> str:
    client = make_client()
    encoded = base64.b64encode(image_bytes).decode("ascii")
    data_url = f"data:{mime_type};base64,{encoded}"

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": IMAGE_SYSTEM},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ],
    )
    return (completion.choices[0].message.content or "").strip()


def get_doc_text(uploaded_file) -> str:
    file_bytes = uploaded_file.getvalue()
    doc_text = extract_uploaded_pdf(file_bytes)
    if len(doc_text) > MAX_DOC_CHARS:
        doc_text = doc_text[:MAX_DOC_CHARS] + "\n\n[... document truncated for length ...]"
    return doc_text


st.title("Document & Image Q&A")
st.caption("Upload a PDF or image, ask a question, and get an answer.")

with st.sidebar:
    st.header("Settings")
    model = st.text_input("Model", value=DEFAULT_MODEL)
    st.caption("For image questions, choose a model that supports vision.")

uploaded_file = st.file_uploader(
    "Upload file",
    type=["pdf", "png", "jpg", "jpeg", "webp"],
)
question = st.text_area(
    "Question",
    placeholder="Example: Summarize this page, or explain the diagram.",
    height=120,
)

if uploaded_file is not None:
    file_type = uploaded_file.type or ""
    if file_type.startswith("image/"):
        st.image(uploaded_file, caption=uploaded_file.name, use_container_width=True)
    else:
        st.info(f"Ready to read PDF: {uploaded_file.name}")

ask = st.button("Get Answer", type="primary", disabled=uploaded_file is None or not question.strip())

if ask and uploaded_file is not None:
    try:
        with st.spinner("Thinking..."):
            file_type = uploaded_file.type or ""
            if file_type == "application/pdf" or uploaded_file.name.lower().endswith(".pdf"):
                doc_text = get_doc_text(uploaded_file)
                if not doc_text:
                    st.error("No text was extracted from this PDF. It may be scanned and need OCR.")
                    st.stop()

                client = make_client()
                answer = answer_question(client, model, doc_text, question.strip())
            elif file_type.startswith("image/"):
                answer = answer_image_question(
                    uploaded_file.getvalue(),
                    file_type,
                    question.strip(),
                    model,
                )
            else:
                st.error("Please upload a PDF or supported image file.")
                st.stop()

        st.subheader("Answer")
        st.write(answer)
    except SystemExit:
        st.error("Missing OPENROUTER_API_KEY. Add it to your .env file, then restart Streamlit.")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Something went wrong: {exc}")
