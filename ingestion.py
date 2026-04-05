import asyncio
import os
import ssl
from typing import Any, Dict, List

import certifi
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from firecrawl import FirecrawlApp

from logger import (Colors, log_error, log_header, log_info, log_success,
                    log_warning)

load_dotenv()

# Configure SSL context to use certifi certificates
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()


# Initialize HuggingFace embeddings with normalization
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2", 
    model_kwargs={"device": "cpu"},                        
    encode_kwargs={"normalize_embeddings": True},           
)
#create vectorstore with chroma
vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

# Firecrawl config - handles JS-heavy sites better
firecrawl_app = FirecrawlApp(api_key=os.getenv("FIRECRAWL_API_KEY"))

async def index_documents_async(documents: List[Document], batch_size: int = 50):
    """Process documents in batches asynchronously."""
    log_header("VECTOR STORAGE PHASE")
    log_info(
        f"VectorStore Indexing: Preparing to add {len(documents)} documents to vector store",
        Colors.DARKCYAN,
    )

    # Create batches
    batches = [
        documents[i : i + batch_size] for i in range(0, len(documents), batch_size)
    ]

    log_info(
        f"VectorStore Indexing: Split into {len(batches)} batches of {batch_size} documents each"
    )

    # Process all batches concurrently
    async def add_batch(batch: List[Document], batch_num: int):
        try:
            await vectorstore.aadd_documents(batch)
            log_success(
                f"VectorStore Indexing: Successfully added batch {batch_num}/{len(batches)} ({len(batch)} documents)"
            )
        except Exception as e:
            log_error(f"VectorStore Indexing: Failed to add batch {batch_num} - {e}")
            return False
        return True

    # Process batches concurrently
    tasks = [add_batch(batch, i + 1) for i, batch in enumerate(batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Count successful batches
    successful = sum(1 for result in results if result is True)

    if successful == len(batches):
        log_success(
            f"VectorStore Indexing: All batches processed successfully! ({successful}/{len(batches)})"
        )
    else:
        log_warning(
            f"VectorStore Indexing: Processed {successful}/{len(batches)} batches successfully"
        )


async def main():
    """Main async function to orchestrate the entire process."""
    log_header("DOCUMENTATION INGESTION PIPELINE")

    log_info(
        "🔥 Firecrawl: Starting to crawl the documentation site (with JS rendering)",
        Colors.PURPLE,
    )
    
    # Invoke Firecrawl with JS rendering enabled
    crawl_result = firecrawl_app.crawl_url(
        url="https://cadquery.readthedocs.io/en/latest/",
        params={
            "limit": 100,
            "scrapeOptions": {
                "formats": ["markdown"],
                "onlyMainContent": True,
            },
        },
    )

    # Convert Firecrawl results to LangChain Document objects
    all_docs = []
    if crawl_result and crawl_result.get("success"):
        for result in crawl_result.get("data", []):
            content = result.get("markdown") or result.get("content")
            if content and content.strip():
                log_info(
                    f"🔥 Firecrawl: Successfully crawled {result.get('url')} from documentation site"
                )
                all_docs.append(
                    Document(
                        page_content=content,
                        metadata={"source": result.get("url")},
                    )
                )
            else:
                log_warning(
                    f"🔥 Firecrawl: Skipping {result.get('url')} - no extractable content"
                )
    else:
        log_error(f"🔥 Firecrawl: Crawl failed - {crawl_result}")

    # Split documents into chunks
    log_header("DOCUMENT CHUNKING")
    log_info(
        f" Text Splitter: Processing {len(all_docs)} documents with 4000 chunk size and 200 overlap",
        Colors.YELLOW,
    )
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
    splitted_docs = text_splitter.split_documents(all_docs)
    log_success(
        f"Text Splitter: Created {len(splitted_docs)} chunks from {len(all_docs)} documents"
    )

    # Process documents asynchronously
    await index_documents_async(splitted_docs, batch_size=500)

    log_header("PIPELINE COMPLETE")
    log_success("Documentation ingestion pipeline finished successfully!")
    log_info("Summary:", Colors.BOLD)
    log_info(f"Documents extracted: {len(all_docs)}")
    log_info(f"• Chunks created: {len(splitted_docs)}")


if __name__ == "__main__":
    asyncio.run(main())