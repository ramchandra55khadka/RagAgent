

from langchain.chains import RetrievalQA
from langchain_google_genai import ChatGoogleGenerativeAI
from app.config import GOOGLE_API_KEY
from app.prompts.system_prompt import get_standard_prompt
from app.utils.logging_config import logger
from typing import Dict, Any, List
from langchain_core.documents import Document


class RAGAgent:
    """RAG agent for answering queries using retrieval and Gemini LLM."""

    def __init__(self, retriever, temperature: float = 0.3):
        """Initialize with retriever and Gemini LLM."""
        self.retriever = retriever
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=GOOGLE_API_KEY,
            temperature=temperature,
            max_output_tokens=1024  # Increase for detailed responses
        )
        self.prompt = get_standard_prompt()
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": self.prompt}
        )

    def _format_context(self, documents: List[Document]) -> str:
        """Format retrieved documents for logging with metadata."""
        context = ""
        for i, doc in enumerate(documents):
            source = doc.metadata.get("source", "Unknown")
            chunk_id = doc.metadata.get("chunk_id", i)
            total_chunks = doc.metadata.get("total_chunks", 1)
            # context += f"\n[Source: {source}]\n"
        return context.strip()

    def answer(self, query: str) -> Dict[str, Any]:
        """Answer a query using retrieved documents."""
        try:
            # Handle exit commands
            if query.lower().strip() in ["exit", "quit", "goodbye"]:
                logger.info(f"Exit command received: {query}")
                return {
                    "result": "Thank you for chatting with me. Goodbye! 👋 Have a Nice day",
                    "source_documents": [],
                    "exit": True
                }

            # Retrieve documents (skip for greetings)
            documents = self.retriever.invoke(query) if query.lower().strip() not in ["hi", "hello", "hey"] else []
            logger.debug(f"Retrieved chunks: {[doc.page_content[:100] for doc in documents]}")
            if not documents and query.lower().strip() not in ["hi", "hello", "hey"]:
                logger.warning(f"No documents retrieved for query: {query}")
                return {
                    "result": "I’m sorry, but I don’t have enough knowledge/information about that to provide an answer.",
                    "source_documents": [],
                    "exit": False
                }

            # Format context for logging
            context = self._format_context(documents)
            logger.info(f"Processing query: {query} with context:\n{context}")

            # Invoke chain
            result = self.qa_chain.invoke({"query": query})
            
            # Log full response for debugging
            logger.debug(f"Generated response: {result['result']}")

            # Validate response relevance
            if not any(term in result["result"].lower() for term in query.lower().split()) and query.lower().strip() not in ["hi", "hello", "hey"]:
                logger.warning(f"Response may not be relevant to query: {query}")

            logger.info(f"Generated response for query: {query}")
            result["exit"] = False
            return result
        except Exception as e:
            logger.error(f"Failed to generate answer for query '{query}': {str(e)}")
            raise RuntimeError(f"Failed to generate answer: {e}")