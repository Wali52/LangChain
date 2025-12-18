from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
# Initialize LLM with a retry strategy for 429 errors
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0).with_retry()
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

def create_rag_chain(pdf_path):
    # 1. Load and Split
    loader = PyPDFLoader(pdf_path)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(loader.load())
    
    # 2. Build Vector Store
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # 3. Create Chain
    template = "Answer the question based ONLY on this context:\n{context}\n\nQuestion: {question}"
    prompt = ChatPromptTemplate.from_template(template)
    
    return (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt | llm | StrOutputParser()
    )