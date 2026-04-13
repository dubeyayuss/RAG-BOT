import os
from typing import List, Dict, Any

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate
from langchain_core.documents import Document


SYSTEM_PROMPT = """You are an expert document assistant. Answer questions strictly based on the provided PDF context.

Rules:
- Answer only from the context provided. Do not hallucinate.
- If the answer is not in the context, say: "I couldn't find that information in the document."
- Be concise, accurate, and structured.
- When relevant, mention which part of the document your answer comes from.

Context:
{context}

Chat History:
{chat_history}

Question: {question}

Answer:"""


class RAGEngine:
    def __init__(self):
        self.api_key = os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables.")

        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=self.api_key
        )
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            google_api_key=self.api_key,
            temperature=0.3,
            convert_system_message_to_human=True
        )

        self.vectorstore = None
        self.retriever = None
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ".", " ", ""]
        )

    def load_pdf(self, filepath: str) -> int:
        """Load PDF, chunk it, embed it into FAISS."""
        loader = PyPDFLoader(filepath)
        pages = loader.load()

        chunks = self.text_splitter.split_documents(pages)

        self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        self.retriever = self.vectorstore.as_retriever(
            search_type="mmr",          # Max Marginal Relevance for diverse results
            search_kwargs={"k": 5, "fetch_k": 10}
        )

        return len(chunks)

    def answer(self, question: str, chat_history: List[Dict]) -> Dict[str, Any]:
        """Answer a question using retrieved context + Gemini."""
        if not self.vectorstore:
            raise RuntimeError("No PDF loaded. Please upload a PDF first.")

        # Convert chat history to LangChain format
        lc_history = []
        for turn in chat_history[-6:]:  # last 6 turns for context window management
            lc_history.append((turn["q"], turn["a"]))

        # Retrieve relevant docs
        relevant_docs = self.retriever.get_relevant_documents(question)

        # Build context from retrieved chunks
        context = "\n\n---\n\n".join([
            f"[Page {doc.metadata.get('page', '?') + 1}] {doc.page_content}"
            for doc in relevant_docs
        ])

        # Build prompt
        prompt = PromptTemplate(
            input_variables=["context", "chat_history", "question"],
            template=SYSTEM_PROMPT
        )

        history_str = "\n".join([
            f"Human: {q}\nAssistant: {a}" for q, a in lc_history
        ]) if lc_history else "None"

        formatted_prompt = prompt.format(
            context=context,
            chat_history=history_str,
            question=question
        )

        response = self.llm.invoke(formatted_prompt)
        answer_text = response.content if hasattr(response, "content") else str(response)

        # Extract source page numbers
        sources = list(set([
            f"Page {doc.metadata.get('page', 0) + 1}"
            for doc in relevant_docs
        ]))

        return {
            "answer": answer_text,
            "sources": sources
        }

    def save_index(self, path: str = "faiss_index"):
        """Persist FAISS index to disk."""
        if self.vectorstore:
            self.vectorstore.save_local(path)

    def load_index(self, path: str = "faiss_index"):
        """Load persisted FAISS index."""
        self.vectorstore = FAISS.load_local(
            path, self.embeddings, allow_dangerous_deserialization=True
        )
        self.retriever = self.vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 5, "fetch_k": 10}
        )
