import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.tools import create_retriever_tool
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_tavily import TavilySearch # New 2025 Import
from langchain.agents import create_agent 

load_dotenv()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

def process_pdf(pdf_file):
    temp_path = "temp.pdf"
    with open(temp_path, "wb") as f:
        f.write(pdf_file.getbuffer())
    loader = PyPDFLoader(temp_path)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    return text_splitter.split_documents(loader.load())

def setup_agent_with_pdf(chunks, pdf_name):
    vector_folder = f"faiss_index_{pdf_name.replace(' ', '_')}"
    if os.path.exists(vector_folder):
        vectorstore = FAISS.load_local(vector_folder, embeddings, allow_dangerous_deserialization=True)
    else:
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(vector_folder)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    pdf_tool = create_retriever_tool(
        retriever,
        "pdf_search",
        "Use this tool to find information INSIDE the uploaded document. ALWAYS check here first for document questions."
    )

    wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=1))
    tavily = TavilySearch(max_results=3) # Updated 2025 Tool
    tools = [pdf_tool, wiki, tavily]

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are an expert assistant for InkSight PDF. "
            "1. For document questions, use 'pdf_search'. "
            "2. For news or web info, use 'tavily_search'. "
            "3. CRITICAL: When using tavily_search, you MUST list the source URLs at the "
            "bottom of your response under a 'Sources:' heading."
        )
    )
    return agent