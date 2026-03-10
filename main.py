## PDF Q&A Chatbot: 
## Streamlit UI + Azure GPT4o Version 1


# Imports
import streamlit as st
import os
import tiktoken
from dotenv import load_dotenv
import PyPDF2
from openai import AzureOpenAI

load_dotenv()

# Streamlit UI

st.set_page_config(page_title="PDF Q&A Chatbot", layout="wide")
st.title("📄 PDF Question Answering Chatbot")
st.caption("Upload PDF and ask questions based on the document")


# GPT-4o API Wrapper

def gpt4o_completion(prompt,
                     system_prompt="You answer questions using ONLY the provided document context.",
                     max_tokens=800,
                     message_window=[]):

    client = AzureOpenAI(
        azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT"),
        api_key=os.environ.get("AZURE_GPT4O_API_KEY"),
        api_version="2024-02-01"
    )

    messages = [
        {"role": "system", "content": system_prompt},
        *message_window,
        {"role": "user", "content": prompt}
    ]

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        max_tokens=max_tokens
    )

    return response.choices[0].message.content


# Token Splitter

def split_into_tokens(text, n_tokens=3000, token_overlap=None):

    token_overlap = 0 if n_tokens < 100 else int(n_tokens * 0.05)

    encoding = tiktoken.get_encoding("cl100k_base")
    tokens = encoding.encode(text)

    token_chunks = [
        tokens[i * (n_tokens - token_overlap):(i * (n_tokens - token_overlap)) + n_tokens]
        for i in range((len(tokens) - token_overlap + (n_tokens - 1)) // (n_tokens - token_overlap))
    ]

    token_chunks = [encoding.decode(chunk) for chunk in token_chunks]

    return token_chunks


# PDF Reader 

def pdf_to_text_return(uploaded_file):

    pdf_reader = PyPDF2.PdfReader(uploaded_file)
    pages = []
    for page in pdf_reader.pages:
        pages.append(page.extract_text())

    return "\n".join(pages)



# Streamlit Session State
if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []



# Upload PDF
uploaded_files = st.file_uploader("Upload a PDF(s)", type=["pdf"], accept_multiple_files= True)


if uploaded_files:
    with st.spinner("Processing PDF(s)..."):
        # NEW: Merge text from all PDFs (simple concatenation with separators)
        all_texts = []
        for i, f in enumerate(uploaded_files, start=1):
            try:
                text = pdf_to_text_return(f)
            except Exception as e:
                st.warning(f"Could not read file {getattr(f, 'name', f'File {i}')} ({e}). Skipping.")
                continue

            # Add a light separator to help context boundaries (keeps your structure intact)
            file_name = getattr(f, "name", f"Document {i}")
            all_texts.append(f"\n\n===== Start of {file_name} =====\n{text}\n===== End of {file_name} =====\n")

        merged_text = "\n".join(all_texts)

        # Use the same chunking approach on the merged text
        chunks = split_into_tokens(merged_text, n_tokens=3000)

        st.session_state.chunks = chunks

    st.success("PDF(s) processed. You can now ask questions.")



# Chat Interface
user_question = st.chat_input("Ask a question about the PDF")

if user_question and st.session_state.chunks:

    st.chat_message("user").write(user_question)

    # Select relevant chunks (simple approach)
    context = "\n\n".join(st.session_state.chunks[:3])

    prompt = f"""
Use the following document context to answer the question.

Context:
{context}

Question:
{user_question}

If the answer is not in the document say:
"I cannot find this information in the uploaded PDF."
"""

    with st.spinner("Thinking..."):

        answer = gpt4o_completion(prompt)

    st.chat_message("assistant").write(answer)

    st.session_state.chat_history.append(
        {"question": user_question, "answer": answer}
    )