
import os
from typing import List
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app.config import VECTOR_DB_PATH, GOOGLE_API_KEY
from app.utils.logging_config import logger

class VectorStore:
    """Manage Chroma vector store for document embeddings using Google Gemini."""

    def __init__(self, persist_directory: str = VECTOR_DB_PATH):
        """Initialize vector store with persist directory and Google embeddings.

        Args:
            persist_directory (str, optional): Directory to store vector database.
                Defaults to VECTOR_DB_PATH from config.
        """
        self.persist_directory = persist_directory
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=GOOGLE_API_KEY
        )
        self.db = None

    def create_or_load(self, documents: List[Document]) -> Chroma:
        """Create or load a Chroma vector store, adding new documents if needed.

        Args:
            documents (List[Document]): List of documents to index.

        Returns:
            Chroma: Initialized Chroma vector store.

        Raises:
            RuntimeError: If vector store creation or loading fails.
        """
        try:
            # Ensure persist directory exists
            os.makedirs(self.persist_directory, exist_ok=True)
            logger.debug(f"Vector store directory: {self.persist_directory}")

            # Ensure all documents have unique IDs
            for i, doc in enumerate(documents):
                doc.metadata["id"] = f"{doc.metadata.get('file_path', 'unknown')}:{doc.metadata.get('chunk_id', i)}"
                logger.debug(f"Assigned ID: {doc.metadata['id']} for source: {doc.metadata.get('source', 'unknown')}")

            if os.listdir(self.persist_directory):
                # Load existing vector store
                logger.info(f"Loading existing vector store from {self.persist_directory}")
                self.db = Chroma(
                    persist_directory=self.persist_directory,
                    embedding_function=self.embeddings
                )
                # Check for new documents
                existing_ids = set(self.db._collection.get()["ids"])
                new_docs = [doc for doc in documents if doc.metadata["id"] not in existing_ids]
                if new_docs:
                    logger.info(f"Adding {len(new_docs)} new document chunks to vector store")
                    self.db.add_documents(new_docs, ids=[doc.metadata["id"] for doc in new_docs])
                    logger.debug(f"Added documents: {[doc.metadata.get('source', 'unknown') for doc in new_docs]}")
                else:
                    logger.debug("No new documents to add")
            else:
                # Create new vector store
                logger.info(f"Creating new vector store at {self.persist_directory}")
                self.db = Chroma.from_documents(
                    documents=documents,
                    embedding=self.embeddings,
                    persist_directory=self.persist_directory,
                    ids=[doc.metadata["id"] for doc in documents]
                )
                logger.debug(f"Indexed {len(documents)} documents")

            logger.info("Vector store initialized successfully")
            return self.db

        except Exception as e:
            logger.error(f"Failed to create/load vector store: {str(e)}")
            raise RuntimeError(f"Failed to create/load vector store: {e}")