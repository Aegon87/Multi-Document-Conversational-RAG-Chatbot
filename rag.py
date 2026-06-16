import streamlit as st
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

import os
from dotenv import load_dotenv
load_dotenv()

#----------EMBEDDING----------
from langchain_openai import OpenAIEmbeddings
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

#----------SET UP STREAMLIT----------
st.title("Multi-Document-Conversational-RAG-Chatbot")
st.write("Upload PDFs and chat with their content!")

#----------INPUT GROQ API KEY----------
api_key = st.text_input("Enter your GROQ API Key:", type='password')
#Check if GROQ api key is provided
if api_key:
    llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=api_key)

    #----------CHAT INTERFACE-----------
    session_id = st.text_input("Session ID", value="default_session")

    #----------MANAGE CHAT HISTORY----------
    if 'store' not in st.session_state:
        st.session_state.store = {}
    
    upload_files = st.file_uploader("Choose a PDF file", type='pdf', accept_multiple_files=True)
    #Process the uploaded PDF
    if upload_files:
        documents = []
        for upload_file in upload_files:
            temppdf=f"./temp.pdf"
            with open(temppdf,"wb") as file:
                file.write(upload_file.getvalue())
                file_name=upload_file.name
            loader = PyPDFLoader(temppdf)
            docs = loader.load()
            documents.extend(docs)
    
    #----------SPLIT AND CREATE EMBEDDINGS----------
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=500)
    splits = text_splitter.split_documents(documents)
    vectordb = Chroma.from_documents(documents=splits, embedding=embeddings)
    retriver = vectordb.as_retriever()

    #----------CREATING HISTORY AWARE RETRIEVER----------
    standalone_question_system_prompt = (
        "Given the chat history and the latest user query, "
        "rewrite the query as a clear, standalone question "
        "that preserves the user's intent and relevant context. "
        "Do not answer the question. If the query is already standalone, "
        "return it unchanged."
    )
    standalone_question_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", standalone_question_system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    history_aware_retriever = create_history_aware_retriever(
        llm,
        retriver,
        standalone_question_prompt
    )

    #----------QnA Prompt----------
    system_prompt = ("You are an assistant for question-answering tasks."
    "Use the following pieces of retrieved context to answer "
    "the question. If you don't know the answer, say that you "
    "don't know. Use three sentences maximum and keep the "
    "answer concise."
    "\n\n"
    "{context}")
    qa_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    qna_chain = create_stuff_documents_chain(llm=llm, prompt=qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, qna_chain)

    #----------CREATING RUNNABLE WITH CHAT HISTORY----------
    def get_session_history(session:str) -> BaseChatMessageHistory:
        if session_id not in st.session_state.store:
            st.session_state.store[session_id]=ChatMessageHistory()
        return st.session_state.store[session_id]
    
    conversational_rag_chain = RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer"
    )

    #-----------USER INPUT----------
    user_input = st.text_input("Your question:")
    if user_input:
        session_history=get_session_history(session_id)
        response = conversational_rag_chain.invoke(
            {"input": user_input},
            config={"configurable": {"session_id":session_id}},
        ) # constructs a key "abc123" in `store`.

        st.write(st.session_state.store)
        st.write("Assistant", response["answer"])
        st.write("Chat_history", session_history.messages)
else:
    st.warning("Please enter the GRoq API Key")