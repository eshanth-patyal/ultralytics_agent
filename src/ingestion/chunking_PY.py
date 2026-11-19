"""CLI entry point for Python source chunking. Implementation lives in ingestion.chunking_py."""

from ingestion.chunking_py.pipeline import run_chunking_pipeline

if __name__ == "__main__":
    run_chunking_pipeline()