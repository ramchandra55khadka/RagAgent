
from langchain_community.vectorstores import Chroma
from langchain_core.retrievers import BaseRetriever
from typing import List
from langchain_core.documents import Document
from app.utils.logging_config import logger


class Retriever:
    """Retrieve top-k relevant chunks from vector store."""

    def __init__(self, vectorstore: Chroma, k: int = 5):
        """Initialize with vector store and number of documents to retrieve."""
        logger.info(f"Initializing retriever with k={k}")
        self.vectorstore = vectorstore
        self.k = k
        self.retriever = vectorstore.as_retriever(search_kwargs={"k": self.k})

    def get_relevant_docs(self, query: str) -> List[Document]:
        """Perform similarity search to retrieve top-k documents."""
        try:
            docs = self.retriever.invoke(query)
            logger.debug(f"Retrieved {len(docs)} documents for query: {query}")
            return docs
        except Exception as e:
            logger.error(f"Retrieval failed: {str(e)}")
            raise RuntimeError(f"Retrieval failed: {e}")