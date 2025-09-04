import sys
from app.workflows.rag_workflow import run_rag_workflow
# from app.utils.logging_config import setup_logging
from app.utils.logging_config import logger

# Initialize logging configuration ONCE


def main():
    """Main entry point for the RAG chatbot."""
    print("📚 Welcome to Ramchandra RAG  Agent! Type 'exit' to quit.")
    print("Domains: Cybersecurity, Cricket, Public Health")
    
    try:
        # Run the workflow
        run_rag_workflow()

    except KeyboardInterrupt:
        print("\n\n👋 Goodbye! Thanks for using Ramchandra RAG Assistant.")

    except Exception as e:
        logger.error(f"An error occurred: {str(e)}")
        print(f"\n❌ An error occurred: {str(e)}")
        print("Please check your configuration and try again.")
        sys.exit(1)

if __name__ == "__main__":
    main()