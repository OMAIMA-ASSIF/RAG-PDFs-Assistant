import streamlit as st
from PyPDF2 import PdfReader
import pandas as pd
import base64 
import os 
import time
import json
import hashlib
import html
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS 
from langchain_community.chat_models import ChatOllama
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from langchain.docstore.document import Document

from datetime import datetime
from typing import List, Tuple

# Cache the embedding model to avoid reloading
@st.cache_resource
def load_embeddings():
    try:
        return OllamaEmbeddings(model="all-minilm")
    except Exception as e:
        st.error(f"Failed to load embeddings: {str(e)}")
        st.info("Make sure to run: `ollama pull all-minilm`")
        return None

# Cache the LLM model to avoid reloading
@st.cache_resource
def load_llm():
    try:
        return ChatOllama(model="qwen3-coder:480b-cloud", temperature=0.1)
    except Exception as e:
        st.error(f"Failed to load LLM: {str(e)}")
        st.info("Make sure to run: `ollama pull qwen3-coder:480b-cloud`")
        return None

# Get text chunks from the pdfs
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page_num, page in enumerate(pdf_reader.pages):
            page_text = page.extract_text()
            if page_text:
                # Add metadata to track source
                text += f"SOURCE: {pdf.name}, PAGE: {page_num+1}\n{page_text}\n\n"
    return text

# To get chunks from text:
def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_text(text)
    return chunks

# Embedding these chunks and storing them in a vector store:
def get_vector_store(text_chunks, pdf_names):
    embeddings = load_embeddings()
    if embeddings is None:
        return None
        
    # Create a unique identifier for this set of PDFs
    pdf_hash = hashlib.md5("".join(pdf_names).encode()).hexdigest()
    index_path = f"faiss_index_{pdf_hash}"
    
    vector_store = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    vector_store.save_local(index_path)
    return vector_store, index_path

# Load vector store if it exists
def load_vector_store(pdf_names):
    embeddings = load_embeddings()
    if embeddings is None:
        return None
        
    pdf_hash = hashlib.md5("".join(pdf_names).encode()).hexdigest()
    index_path = f"faiss_index_{pdf_hash}"
    
    if os.path.exists(index_path):
        return FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True), index_path
    return None, index_path

def get_conversation_chain():
    llm = load_llm()
    if llm is None:
        return None
        
    prompt_template = """
    You are an AI assistant helping users answer questions based on provided context from PDF documents.
    
    Context information from PDFs:
    {context}
    
    Question: {question}
    
    Instructions:
    1. Answer the question using only the context provided
    2. If the answer isn't in the context, say "I couldn't find this information in the documents"
    3. Be detailed and provide specific information when available
    4. Cite which PDF and page number the information came from when possible
    5. Format your response clearly with paragraphs and bullet points when appropriate
    
    Answer:
    """
    
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain = load_qa_chain(llm, chain_type="stuff", prompt=prompt)
    return chain

def user_input(user_question, pdf_docs, conversation_history):
    if not pdf_docs:
        st.warning("Please upload PDF files first")
        return 
    
    if "vector_store" not in st.session_state or st.session_state.vector_store is None:
        st.error("Please process your PDFs first by clicking 'Process PDFs'")
        return
    
    if "conversation_chain" not in st.session_state or st.session_state.conversation_chain is None:
        st.error("LLM chain not initialized. Please process your PDFs again.")
        return
    
    try:
        # Show progress
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        status_text.text("Searching for relevant content...")
        docs = st.session_state.vector_store.similarity_search(user_question, k=5)  # Increased to 5 results
        progress_bar.progress(30)
        
        status_text.text("Generating response...")
        chain = st.session_state.conversation_chain
        response = chain({"input_documents": docs, "question": user_question}, return_only_outputs=True)
        progress_bar.progress(80)
        
        user_question_output = user_question
        response_output = response['output_text']
        
        pdf_names = [pdf.name for pdf in pdf_docs] if pdf_docs else []
        conversation_history.append((
            user_question_output, 
            response_output, 
            "Ollama (Llama3.2)", 
            datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 
            ",".join(pdf_names)
        ))
        
        # Save conversation history to session state
        st.session_state.conversation_history = conversation_history
        
        progress_bar.progress(100)
        status_text.text("Response complete!")
        time.sleep(0.5)  # Brief pause to show completion
        progress_bar.empty()
        status_text.empty()
        
        # Display the conversation
        display_conversation(user_question_output, response_output)
        
        # Show download option
        if len(conversation_history) > 0:
            show_download_options(conversation_history)
        
        st.snow()
    
    except Exception as e:
        st.error(f"An error occurred: {str(e)}")
        st.info("Make sure Ollama is running and the models are downloaded correctly.")

def display_conversation(question, answer):
    col1, col2 = st.columns([1, 10])
    
    with col1:
        st.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=50)
    with col2:
        st.markdown(f"**You:** {question}")
    
    col3, col4 = st.columns([1, 10])
    with col3:
        st.image("https://cdn-icons-png.flaticon.com/512/4712/4712035.png", width=50)
    with col4:
        st.markdown(f"**Assistant:** {answer}")
    
    st.caption(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    st.markdown("---")
def show_download_options(conversation_history):
    st.sidebar.subheader("Export Options")
    
    df = pd.DataFrame(conversation_history, 
                     columns=["Question", "Answer", "Model", "Timestamp", "PDF Name"])
    
    # CSV Download
    csv = df.to_csv(index=False)
    b64_csv = base64.b64encode(csv.encode()).decode()
    href_csv = f'<a href="data:file/csv;base64,{b64_csv}" download="conversation_history.csv">Download as CSV</a>'
    st.sidebar.markdown(href_csv, unsafe_allow_html=True)
    
    # JSON Download
    json_str = df.to_json(orient='records', indent=2)
    b64_json = base64.b64encode(json_str.encode()).decode()
    href_json = f'<a href="data:file/json;base64,{b64_json}" download="conversation_history.json">Download as JSON</a>'
    st.sidebar.markdown(href_json, unsafe_allow_html=True)

def clear_chat():
    st.session_state.conversation_history = []

def display_chat_history():
    if "conversation_history" in st.session_state and st.session_state.conversation_history:
        st.sidebar.subheader("Chat History")
        
        # Display abbreviated history in sidebar
        for i, (question, answer, _, timestamp, _) in enumerate(st.session_state.conversation_history[-5:]):
            abbreviated_q = (question[:30] + '...') if len(question) > 30 else question
            st.sidebar.text(f"{i+1}. {abbreviated_q}")
            st.sidebar.text(f"   {timestamp}")
            st.sidebar.markdown("---")

def main():
    st.set_page_config(
        page_title="PDF Chat Assistant", 
        page_icon=":books:", 
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS
    st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
    }
    .sidebar .sidebar-content {
        background-color: #f0f2f6;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown('<h1 class="main-header">📚 PDF Chat Assistant</h1>', unsafe_allow_html=True)
    st.markdown("Ask questions about your PDF documents and get AI-powered answers")

    # Initialize session state
    if 'conversation_history' not in st.session_state:
        st.session_state.conversation_history = []
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = None
    if 'conversation_chain' not in st.session_state:
        st.session_state.conversation_chain = None
    if 'processed_pdfs' not in st.session_state:
        st.session_state.processed_pdfs = []

    # Instructions for Ollama
    with st.sidebar.expander("⚙️ Setup Instructions", expanded=False):
        st.markdown("""
        1. Download and install [Ollama](https://ollama.ai)
        2. Open a terminal and run:
           ```
           
           ollama pull all-minilm
           ```
        3. Start the Ollama server
        4. Make sure you're connected to your ollama account
        5.ollama run qwen3-coder:480b-cloud
        4. Make sure Ollama is running before using this app
        """)

    with st.sidebar:
        st.title("Menu")
        
        col1, col2 = st.columns(2)
        if col1.button("Clear Chat"):
            clear_chat()
            st.success("Chat cleared!")
            
        if col2.button("Reset All"):
            st.session_state.conversation_history = []
            st.session_state.vector_store = None
            st.session_state.conversation_chain = None
            st.session_state.processed_pdfs = []
            
            # Remove all index directories
            for path in Path(".").glob("faiss_index_*"):
                if path.is_dir():
                    import shutil
                    shutil.rmtree(path)
                    
            st.success("Application reset successfully!")
            st.experimental_rerun()
            
        st.markdown("---")
        
        pdf_docs = st.file_uploader(
            "Upload PDF Files", 
            accept_multiple_files=True,
            type="pdf",
            help="Upload one or more PDF files to analyze"
        )
        
        if st.button("Process PDFs", type="primary"):
            if pdf_docs:
                with st.spinner("Processing PDFs..."):
                    try:
                        # Get PDF names for tracking
                        pdf_names = [pdf.name for pdf in pdf_docs]
                        
                        # Check if these PDFs have already been processed
                        if set(pdf_names) == set(st.session_state.processed_pdfs):
                            st.info("These PDFs have already been processed. Using existing index.")
                        else:
                            # Process PDFs
                            raw_text = get_pdf_text(pdf_docs)
                            if not raw_text.strip():
                                st.error("Could not extract text from the PDFs. They might be scanned images.")
                                return
                                
                            text_chunks = get_text_chunks(raw_text)
                            if not text_chunks:
                                st.error("No text chunks could be created from the PDFs.")
                                return
                                
                            vector_store, index_path = get_vector_store(text_chunks, pdf_names)
                            if vector_store is None:
                                st.error("Failed to create vector store.")
                                return
                                
                            st.session_state.vector_store = vector_store
                            st.session_state.processed_pdfs = pdf_names
                            st.session_state.conversation_chain = get_conversation_chain()
                            
                            st.success(f"Processed {len(pdf_docs)} PDF(s) with {len(text_chunks)} text chunks!")
                    except Exception as e:
                        st.error(f"Error processing PDFs: {str(e)}")
                        st.info("Make sure Ollama is running and the embedding model is downloaded.")
            else:
                st.warning("Please upload PDF files before processing.")
        
        # Display chat history in sidebar
        display_chat_history()

    # Main content area
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Show status of PDF processing
        if st.session_state.vector_store is not None:
            st.success(f"✅ PDFs processed and ready for questions! ({len(st.session_state.processed_pdfs)} files)")
            st.info(f"Processed files: {', '.join(st.session_state.processed_pdfs)}")
        else:
            st.info("📝 Please upload PDFs and click 'Process PDFs' to begin.")
        
        # Question input
        user_question = st.text_area(
            "Ask a question about your PDFs:",
            placeholder="Type your question here...",
            height=100
        )
        
        if st.button("Ask Question", type="primary") and user_question:
            user_input(user_question, pdf_docs, st.session_state.conversation_history)
    
    with col2:
        st.subheader("💡 Tips")
        st.markdown("""
        - Ask specific questions for better answers
        - Reference page numbers when possible
        - The AI can only answer based on the uploaded documents
        - Process PDFs again if you upload new files
        """)
        
        if st.session_state.conversation_history:
            st.subheader("📊 Stats")
            st.write(f"Conversation length: {len(st.session_state.conversation_history)}")
            
            # Calculate average response length
            avg_length = sum(len(ans) for _, ans, _, _, _ in st.session_state.conversation_history) / len(st.session_state.conversation_history)
            st.write(f"Avg. response length: {avg_length:.0f} chars")

if __name__ == "__main__":
    main()
