import streamlit as st
import os
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

# 1. UI Configuration
st.set_page_config(page_title="InsightDocs AI", layout="wide")
st.title("🚀 InsightDocs: Professional Document Intelligence")

# 2. Sidebar & Session State (Memory)
api_key = st.sidebar.text_input("OpenAI API Key", type="password")
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "processed_docs" not in st.session_state:
    st.session_state.processed_docs = False

if st.sidebar.button("Clear Conversation"):
    st.session_state.chat_history = []
    st.rerun()

# 3. Multi-File Uploader
uploaded_files = st.file_uploader("Upload Business Documents (PDFs)", type="pdf", accept_multiple_files=True)

if uploaded_files and api_key:
    if not st.session_state.processed_docs:
        with st.spinner("Analyzing your document library..."):
            all_data = []
            for uploaded_file in uploaded_files:
                with open(uploaded_file.name, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                loader = PyPDFLoader(uploaded_file.name)
                all_data.extend(loader.load())
            
            # Split and Vectorize
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            chunks = text_splitter.split_documents(all_data)
            embeddings = OpenAIEmbeddings(openai_api_key=api_key)
            vector_db = FAISS.from_documents(chunks, embeddings)
            st.session_state.retriever = vector_db.as_retriever(search_kwargs={"k": 3})
            
            # 4. Automatic Executive Summary
            llm = ChatOpenAI(model="gpt-3.5-turbo", openai_api_key=api_key)
            summary_prompt = "Summarize the key business risks and opportunities in these documents in 4 bullet points."
            docs_content = "\n\n".join([doc.page_content[:2000] for doc in all_data[:3]]) # Sample first few pages
            summary = llm.invoke(f"{summary_prompt}\n\nContext: {docs_content}")
            
            st.session_state.summary = summary.content
            st.session_state.processed_docs = True

    # Display Executive Summary
    st.subheader("📊 Executive Briefing")
    st.info(st.session_state.summary)

    # 5. Chat Interface with Memory
    st.subheader("💬 Intelligence Chat")
    
    # Display Chat History
    for message in st.session_state.chat_history:
        if isinstance(message, HumanMessage):
            with st.chat_message("Human"): st.write(message.content)
        else:
            with st.chat_message("AI"): st.write(message.content)

    user_input = st.chat_input("Inquire about your documents...")

    if user_input:
        st.session_state.chat_history.append(HumanMessage(content=user_input))
        with st.chat_message("Human"): st.write(user_input)

        with st.chat_message("AI"):
            # Context-Aware Logic
            llm = ChatOpenAI(model="gpt-3.5-turbo", openai_api_key=api_key)
            
            # Search for context
            context_docs = st.session_state.retriever.invoke(user_input)
            context_text = "\n\n".join(doc.page_content for doc in context_docs)
            
            # Construct the memory-aware prompt
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a business analyst. Answer based on the context:\n\n{context}"),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
            ])
            
            chain = prompt | llm | StrOutputParser()
            response = chain.invoke({
                "context": context_text,
                "chat_history": st.session_state.chat_history,
                "input": user_input
            })
            
            st.write(response)
            st.session_state.chat_history.append(AIMessage(content=response))

elif not api_key:
    st.warning("Please enter your API Key to initialize InsightDocs.")
