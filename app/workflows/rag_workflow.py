

from typing import TypedDict, Dict, Any
from langgraph.graph import StateGraph, END
from app.loaders.pdf_loader import PDFLoader
from app.vectorstore.embeddings_store import VectorStore
from app.retrievers.retriever import Retriever
from app.agents.rag_agent import RAGAgent
from app.utils.logging_config import logger
import os
import glob
from app.config import PDF_DATA_PATH


class RAGState(TypedDict):
    documents: list
    vectorstore: Any
    retriever: Any
    agent: Any

# Dynamically discover PDFs
PDFS = {os.path.splitext(os.path.basename(f))[0]: f for f in glob.glob(os.path.join(PDF_DATA_PATH, "*.pdf"))}

def load_pdfs_node(state: RAGState) -> RAGState:
    """Node: Load and chunk PDFs."""
    try:
        logger.info(f"Loading PDFs from {PDF_DATA_PATH}")
        loader = PDFLoader(chunk_size=1000, chunk_overlap=200)
        documents = loader.load_multiple_pdfs(PDFS)
        if not documents:
            logger.error(f"No PDFs found in {PDF_DATA_PATH}")
            raise ValueError(f"No PDFs found in {PDF_DATA_PATH}")
        logger.info(f"Loaded {len(documents)} document chunks")
        state["documents"] = documents
        return state
    except Exception as e:
        logger.error(f"Failed to load PDFs: {str(e)}")
        raise RuntimeError(f"Failed to load PDFs: {e}")

def embed_vectors_node(state: RAGState) -> RAGState:
    """Node: Create or load Chroma vector store."""
    try:
        logger.info("Creating/loading vector store")
        vectorstore = VectorStore().create_or_load(state["documents"])
        state["vectorstore"] = vectorstore
        logger.info("Vector store initialized")
        return state
    except Exception as e:
        logger.error(f"Failed to embed vectors: {str(e)}")
        raise RuntimeError(f"Failed to embed vectors: {e}")

def initialize_retriever_node(state: RAGState) -> RAGState:
    """Node: Initialize retriever and RAG agent."""
    try:
        logger.info("Initializing retriever and RAG agent")
        retriever = Retriever(state["vectorstore"], k=5)
        agent = RAGAgent(retriever.retriever, temperature=0.3)
        state["retriever"] = retriever
        state["agent"] = agent
        logger.info("Retriever and RAG agent initialized")
        return state
    except Exception as e:
        logger.error(f"Failed to initialize retriever: {str(e)}")
        raise RuntimeError(f"Failed to initialize retriever: {e}")

def ask_query_node(state: RAGState) -> Dict[str, Any]:
    """Node: Query loop for user interaction."""
    try:
        query = input("You 👤: ")
        if query.lower() in ["exit", "quit"]:
            logger.info("User requested exit")
            return {"next": END}
        logger.info(f"Processing query: {query}")
        result = state["agent"].answer(query)
        print("\nAnswer 🤖:::", result["result"])
        print("\nSources:", [doc.metadata["source"] for doc in result["source_documents"]])
        print("-" * 50)
        logger.info(f"Answered query: {query}")
        return {"state": state, "next": "ask_query"}
    except Exception as e:
        logger.error(f"Query processing failed: {str(e)}")
        raise RuntimeError(f"Query processing failed: {e}")

def run_rag_workflow():
    """Run the RAG workflow using LangGraph."""
    logger.info("Starting RAG workflow")
    workflow = StateGraph(RAGState)

    # Add nodes
    workflow.add_node("load_pdfs", load_pdfs_node)
    workflow.add_node("embed_vectors", embed_vectors_node)
    workflow.add_node("initialize_retriever", initialize_retriever_node)
    workflow.add_node("ask_query", ask_query_node)

    # Define edges
    workflow.add_edge("load_pdfs", "embed_vectors")
    workflow.add_edge("embed_vectors", "initialize_retriever")
    workflow.add_edge("initialize_retriever", "ask_query")

    # Conditional edge for query loop
    def route_query(output: Dict[str, Any]) -> str:
        return output.get("next", END)

    workflow.add_conditional_edges("ask_query", route_query)

    # Set entry point
    workflow.set_entry_point("load_pdfs")

    # Compile and run
    app = workflow.compile()
    app.invoke({})