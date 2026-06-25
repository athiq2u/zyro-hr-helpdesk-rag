import os

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

from prompts import RAG_PROMPT


PDF_PATH = "hr_policies"


class ZyroRAG:

    def __init__(self):

        # Load PDFs
        loader = PyPDFDirectoryLoader(PDF_PATH)
        documents = loader.load()

        # Split documents
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )

        chunks = splitter.split_documents(documents)

        # Embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-small-en-v1.5"
        )

        # FAISS
        self.vectorstore = FAISS.from_documents(
            chunks,
            self.embeddings
        )

        # Better Retriever (MMR)
        self.retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 4,
                "fetch_k": 10
            }
        )

        # LLM
        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.1,
            max_tokens=512
        )

    def ask(self, question):

        docs = self.retriever.invoke(question)

        if len(docs) == 0:
            return (
                "I can only answer HR-related questions based on Zyro Dynamics policy documents.",
                []
            )

        context = "\n\n".join(
            doc.page_content
            for doc in docs
        )

        prompt = RAG_PROMPT.format(
            context=context,
            question=question
        )

        response = self.llm.invoke(prompt)

        answer = response.content

        return answer, docs