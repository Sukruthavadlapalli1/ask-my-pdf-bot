import os
import time
import hashlib
from io import BytesIO

import streamlit as st
import fitz
from docx import Document as DocxDocument

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)
from langchain_community.vectorstores import FAISS

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.enums import TA_CENTER
from xml.sax.saxutils import escape


# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Ask My PDF Bot",
    page_icon="📚",
    layout="wide",
)

CHAT_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
BATCH_SIZE = 10
MAX_RETRIES = 5

API_KEY = os.getenv("GEMINI_API_KEY")


# =========================================================
# PAGE DESIGN
# =========================================================

st.title("📚 Ask My PDF Bot")
st.caption("Upload your documents and ask questions. Get answers with source references.")

if not API_KEY:
    st.error(
        "Gemini API key not found. Add GEMINI_API_KEY "
        "to your Codespaces secrets and restart the app."
    )
    st.stop()


# =========================================================
# SESSION STATE
# =========================================================

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "documents_ready" not in st.session_state:
    st.session_state.documents_ready = False

if "upload_signature" not in st.session_state:
    st.session_state.upload_signature = None

if "uploaded_names" not in st.session_state:
    st.session_state.uploaded_names = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "question_bank" not in st.session_state:
    st.session_state.question_bank = [
        "Explain the working principle.",
        "What are the advantages and disadvantages?",
        "Explain with a diagram.",
        "Write a short note on the topic.",
        "Explain the important applications.",
        "Compare the different types.",
    ]


# =========================================================
# DOCUMENT EXTRACTION
# =========================================================

def extract_pdf(file):

    documents = []

    pdf = fitz.open(
        stream=file.getvalue(),
        filetype="pdf",
    )

    for page_number, page in enumerate(pdf, start=1):

        text = page.get_text("text").strip()

        if text:
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": file.name,
                        "page": page_number,
                    },
                )
            )

    pdf.close()

    return documents


def extract_docx(file):

    doc = DocxDocument(BytesIO(file.getvalue()))

    text = "\n".join(
        paragraph.text
        for paragraph in doc.paragraphs
        if paragraph.text.strip()
    )

    if not text.strip():
        return []

    return [
        Document(
            page_content=text,
            metadata={
                "source": file.name,
                "page": 1,
            },
        )
    ]


def extract_documents(uploaded_files):

    all_documents = []

    for file in uploaded_files:

        extension = file.name.lower()

        if extension.endswith(".pdf"):
            extracted = extract_pdf(file)

        elif extension.endswith(".docx"):
            extracted = extract_docx(file)

        else:
            continue

        all_documents.extend(extracted)

    if not all_documents:
        raise ValueError(
            "No readable text was found. "
            "Scanned PDFs may require OCR."
        )

    return all_documents


# =========================================================
# BATCH EMBEDDINGS WITH RETRIES
# =========================================================

def create_embeddings(texts, embeddings):

    vectors = []

    total_batches = (
        len(texts) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    progress = st.progress(0)

    status = st.empty()

    for batch_number, start in enumerate(
        range(0, len(texts), BATCH_SIZE),
        start=1,
    ):

        batch = texts[start:start + BATCH_SIZE]

        status.info(
            f"Preparing documents: "
            f"batch {batch_number} of {total_batches}"
        )

        success = False

        for attempt in range(MAX_RETRIES):

            try:

                batch_vectors = embeddings.embed_documents(batch)

                if len(batch_vectors) != len(batch):
                    raise ValueError(
                        "Embedding response did not match batch size."
                    )

                vectors.extend(batch_vectors)

                success = True
                break

            except Exception as error:

                error_text = str(error).upper()

                is_rate_limit = (
                    "429" in error_text
                    or "RESOURCE_EXHAUSTED" in error_text
                )

                if not is_rate_limit:
                    raise

                if attempt == MAX_RETRIES - 1:
                    raise

                wait_seconds = 45 * (attempt + 1)

                status.warning(
                    f"Gemini is temporarily busy. "
                    f"Retrying in {wait_seconds} seconds..."
                )

                time.sleep(wait_seconds)

        if not success:
            raise RuntimeError(
                "Could not generate document embeddings."
            )

        progress.progress(batch_number / total_batches)

        # Pause between batches to reduce rate-limit pressure.
        if batch_number < total_batches:
            time.sleep(3)

    progress.empty()
    status.empty()

    return vectors


# =========================================================
# BUILD FAISS DATABASE
# =========================================================

def prepare_documents(uploaded_files):

    all_documents = extract_documents(uploaded_files)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(all_documents)

    if not chunks:
        raise ValueError(
            "No text chunks could be created."
        )

    embeddings = GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=API_KEY,
        task_type="RETRIEVAL_DOCUMENT",
    )

    texts = [
        chunk.page_content
        for chunk in chunks
    ]

    vectors = create_embeddings(
        texts,
        embeddings,
    )

    text_embeddings = [
        (chunk.page_content, vector)
        for chunk, vector in zip(chunks, vectors)
    ]

    metadatas = [
        chunk.metadata
        for chunk in chunks
    ]

    vector_store = FAISS.from_embeddings(
        text_embeddings=text_embeddings,
        embedding=embeddings,
        metadatas=metadatas,
    )

    return (
        all_documents,
        chunks,
        vector_store,
    )


# =========================================================
# ANSWER GENERATION
# =========================================================

def generate_answer(question, vector_store, answer_style):

    retrieved_docs = vector_store.similarity_search(
        question,
        k=6,
    )

    if not retrieved_docs:
        return (
            "I could not find relevant information "
            "in the uploaded documents.",
            [],
        )

    context_parts = []

    sources = []

    for document in retrieved_docs:

        source = document.metadata.get(
            "source",
            "Unknown document",
        )

        page = document.metadata.get(
            "page",
            "Unknown",
        )

        context_parts.append(
            f"""
            DOCUMENT: {source}
            PAGE: {page}

            CONTENT:
            {document.page_content}
            """
        )

        source_info = {
            "source": source,
            "page": page,
        }

        if source_info not in sources:
            sources.append(source_info)

    context = "\n\n".join(context_parts)

    instructions = {
        "Concise": "Give a short and direct answer.",
        "1 Mark": "Give a precise answer suitable for a 1-mark exam question.",
        "5 Marks": "Give a structured answer suitable for a 5-mark exam question, with important points.",
        "10 Marks": "Give a detailed answer suitable for a 10-mark exam question, with headings and explanations.",
        "Detailed": "Give a comprehensive and well-structured explanation.",
    }

    style_instruction = instructions[answer_style]

    prompt = f"""
You are Ask My PDF Bot, an academic document assistant.

Answer the user's question using the supplied document context.

IMPORTANT RULES:
1. Use the uploaded documents as your primary source.
2. Do not invent facts that are not supported by the context.
3. If the documents do not contain the answer, say so clearly.
4. Use simple, understandable English.
5. Use headings and bullet points when appropriate.
6. Do not invent page numbers or document names.
7. Do not claim that a diagram exists if it is not present in the context.

ANSWER FORMAT:
{style_instruction}

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    model = ChatGoogleGenerativeAI(
        model=CHAT_MODEL,
        google_api_key=API_KEY,
        temperature=0.2,
    )

    response = model.invoke(prompt)

    answer = response.content

    if isinstance(answer, list):
        answer = "\n".join(
            str(item) for item in answer
        )

    return str(answer), sources


# =========================================================
# PDF GENERATION
# =========================================================

def create_answers_pdf(results):

    buffer = BytesIO()

    pdf = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        spaceAfter=20,
    )

    question_style = ParagraphStyle(
        "Question",
        parent=styles["Heading2"],
        spaceBefore=15,
        spaceAfter=8,
    )

    answer_style = ParagraphStyle(
        "Answer",
        parent=styles["BodyText"],
        leading=15,
        spaceAfter=10,
    )

    story = []

    story.append(
        Paragraph(
            "Ask My PDF Bot - Answers",
            title_style,
        )
    )

    story.append(
        Spacer(1, 10)
    )

    for index, item in enumerate(results, start=1):

        story.append(
            Paragraph(
                f"Question {index}: {escape(item['question'])}",
                question_style,
            )
        )

        formatted_answer = escape(
            item["answer"]
        ).replace("\n", "<br/>")

        story.append(
            Paragraph(
                formatted_answer,
                answer_style,
            )
        )

        story.append(
            Paragraph(
                "<b>Sources:</b>",
                styles["Heading4"],
            )
        )

        for source in item["sources"]:

            source_text = (
                f"{escape(str(source['source']))}, "
                f"Page {escape(str(source['page']))}"
            )

            story.append(
                Paragraph(
                    source_text,
                    styles["BodyText"],
                )
            )

        story.append(
            Spacer(1, 15)
        )

    def add_page_number(canvas, document):

        canvas.saveState()

        canvas.setFont("Helvetica", 9)

        canvas.drawCentredString(
            A4[0] / 2,
            10 * mm,
            f"Page {document.page}",
        )

        canvas.restoreState()

    pdf.build(
        story,
        onFirstPage=add_page_number,
        onLaterPages=add_page_number,
    )

    buffer.seek(0)

    return buffer


# =========================================================
# DOCUMENT UPLOAD
# =========================================================

st.subheader("1. Upload your documents")

uploaded_files = st.file_uploader(
    "Upload PDF or DOCX files",
    type=["pdf", "docx"],
    accept_multiple_files=True,
)

if uploaded_files:

    current_signature = hashlib.md5(
        "".join(
            file.name
            + hashlib.md5(file.getvalue()).hexdigest()
            for file in uploaded_files
        ).encode()
    ).hexdigest()

    if current_signature != st.session_state.upload_signature:

        st.session_state.vector_store = None
        st.session_state.documents_ready = False
        st.session_state.chat_history = []

        st.session_state.upload_signature = current_signature

        st.session_state.uploaded_names = [
            file.name
            for file in uploaded_files
        ]

        try:

            with st.spinner(
                "Preparing your documents. Please wait..."
            ):

                all_documents, chunks, vector_store = (
                    prepare_documents(uploaded_files)
                )

                st.session_state.vector_store = vector_store

                st.session_state.documents_ready = True

                st.session_state.document_count = len(all_documents)

                st.session_state.chunk_count = len(chunks)

            st.success(
                f"Successfully prepared {len(uploaded_files)} document(s)!"
            )

        except Exception as error:

            st.session_state.vector_store = None
            st.session_state.documents_ready = False
            st.session_state.upload_signature = None

            st.error(
                f"Could not prepare the documents: {error}"
            )

    if st.session_state.documents_ready:

        st.success(
            f"{len(st.session_state.uploaded_names)} documents ready"
        )

        with st.expander("Uploaded documents"):

            for name in st.session_state.uploaded_names:
                st.write(f"📄 {name}")

else:

    if st.session_state.upload_signature is not None:

        st.session_state.vector_store = None
        st.session_state.documents_ready = False
        st.session_state.upload_signature = None
        st.session_state.uploaded_names = []
        st.session_state.chat_history = []

        st.rerun()


# =========================================================
# QUESTION BANK
# =========================================================

if st.session_state.documents_ready:

    st.divider()

    st.subheader("2. Ask your questions")

    answer_length = st.selectbox(
        "Answer length",
        [
            "Concise",
            "1 Mark",
            "5 Marks",
            "10 Marks",
            "Detailed",
        ],
        index=2,
    )

    st.markdown("**Choose a question from the question bank**")

    selected_question = st.selectbox(
        "Question bank",
        ["Select a question"] + st.session_state.question_bank,
    )

    if selected_question != "Select a question":

        if st.button("Use selected question"):

            st.session_state.question_input = selected_question

            st.rerun()

    with st.expander("Add your own question to the question bank"):

        new_question = st.text_input(
            "Enter a question",
            key="new_bank_question",
        )

        if st.button("Add question"):

            if new_question.strip():

                if new_question not in st.session_state.question_bank:

                    st.session_state.question_bank.append(
                        new_question.strip()
                    )

                    st.success("Question added!")

                    st.rerun()

                else:
                    st.warning("This question already exists.")

    st.markdown(
        "**Or type your own question(s). For multiple questions, "
        "enter each question on a new line.**"
    )

    question_text = st.text_area(
        "Your question(s)",
        key="question_input",
        height=120,
        placeholder=(
            "Enter your question here...\n"
            "You can enter multiple questions on separate lines."
        ),
    )

    if st.button(
        "Get answers",
        type="primary",
        use_container_width=True,
    ):

        questions = [
            q.strip()
            for q in question_text.splitlines()
            if q.strip()
        ]

        if not questions:

            st.warning("Please enter at least one question.")

        else:

            results = []

            try:

                for index, question in enumerate(questions, start=1):

                    st.info(
                        f"Answering question {index} of {len(questions)}..."
                    )

                    answer, sources = generate_answer(
                        question,
                        st.session_state.vector_store,
                        answer_length,
                    )

                    results.append(
                        {
                            "question": question,
                            "answer": answer,
                            "sources": sources,
                        }
                    )

                st.session_state.chat_history.extend(results)

                st.rerun()

            except Exception as error:

                st.error(
                    f"Could not generate answers: {error}"
                )


# =========================================================
# DISPLAY ANSWERS
# =========================================================

if st.session_state.chat_history:

    st.divider()

    st.subheader("3. Answers")

    for index, item in enumerate(
        st.session_state.chat_history,
        start=1,
    ):

        with st.container(border=True):

            st.markdown(
                f"### Question {index}: {item['question']}"
            )

            st.markdown(item["answer"])

            st.markdown("**Sources**")

            if item["sources"]:

                for source in item["sources"]:

                    st.caption(
                        f"📄 {source['source']} — Page {source['page']}"
                    )

            else:

                st.caption("No specific source reference available.")

    if len(st.session_state.chat_history) > 1:

        pdf_file = create_answers_pdf(
            st.session_state.chat_history
        )

        st.download_button(
            label="📥 Download all answers as PDF",
            data=pdf_file,
            file_name="Ask_My_PDF_Bot_Answers.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    if st.button("Clear answers"):

        st.session_state.chat_history = []

        st.rerun()


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Ask My PDF Bot | V1.0"
)