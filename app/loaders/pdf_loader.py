


import os
from typing import List, Dict
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from app.utils.logging_config import logger
from app.config import CHUNK_SIZE, CHUNK_OVERLAP


class PDFLoader:
    """Load PDF files and split into chunks with metadata."""

    def __init__(self, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP):
        """Initialize with chunk size and overlap for text splitting."""
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ".", " ", ""]
        )
        logger.debug(f"Initialized PDFLoader with chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")

    def load_and_split(self, pdf_path: str, source: str = None, extra_metadata: Dict = None) -> List[Document]:
        """Load a PDF and split into chunks with metadata."""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        try:
            logger.info(f"Loading PDF: {pdf_path}")
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()
            chunks = self.text_splitter.split_documents(documents)
            if not source:
                source = os.path.splitext(os.path.basename(pdf_path))[0]

            # Add rich metadata
            for i, chunk in enumerate(chunks):
                chunk.metadata.update({
                    "source": source,
                    "file_path": pdf_path,
                    "chunk_id": i,
                    "total_chunks": len(chunks)
                })
                if extra_metadata:
                    chunk.metadata.update(extra_metadata)
                logger.debug(f"Chunk {i+1}/{len(chunks)} from {source}: {chunk.page_content[:100]}...")

            logger.info(f"Loaded {len(chunks)} chunks from {source}")
            return chunks
        except Exception as e:
            logger.error(f"Failed to load PDF {pdf_path}: {str(e)}")
            raise RuntimeError(f"Failed to load PDF {pdf_path}: {e}")

    def load_multiple_pdfs(self, pdf_paths: Dict[str, str], extra_metadata: Dict = None) -> List[Document]:
        """Load multiple PDFs and return all documents."""
        all_documents = []
        for domain, path in pdf_paths.items():
            try:
                documents = self.load_and_split(path, source=domain, extra_metadata=extra_metadata)
                all_documents.extend(documents)
            except Exception as e:
                logger.error(f"Error processing {domain}: {str(e)}")
                continue
        logger.info(f"Total documents loaded: {len(all_documents)}")
        return all_documents