# Document Assistant

A fast and scalable documentation ingestion and retrieval system built with LangChain, Firecrawl, and Chroma vector store. Automatically crawls documentation websites, extracts content, and makes it searchable through semantic embeddings.

## Features

- **Web Crawling**: Uses Firecrawl to crawl documentation sites with JavaScript rendering support
- **Smart Text Splitting**: Automatically chunks large documents for optimal embedding
- **Semantic Search**: Leverages HuggingFace embeddings for fast semantic similarity search
- **Vector Storage**: Persists embeddings in Chroma for scalable retrieval
- **Async Processing**: Batches documents asynchronously for high-throughput ingestion
- **Free Embeddings**: Uses HuggingFace's `sentence-transformers/all-MiniLM-L6-v2` model (no API costs)

## Prerequisites

- Python 3.11+
- UV package manager (or pip)
- Firecrawl API key (get free tier at [firecrawl.dev](https://www.firecrawl.dev))

## Installation

1. Clone the repository:
```bash
git clone <repo-url>
cd document-assistant
```

2. Install dependencies using UV:
```bash
uv sync
```

Or with pip:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your Firecrawl API key
export FIRECRAWL_API_KEY=your-api-key-here
```

## Usage

### Run the Ingestion Pipeline

Crawl and index documentation:
```bash
python ingestion.py
```

This will:
1. Crawl the target documentation site using Firecrawl
2. Extract markdown content from each page
3. Split documents into 4000-token chunks with 200-token overlap
4. Generate HuggingFace embeddings
5. Store everything in the local Chroma database (`chroma_db/`)

### Start the Application

```bash
python main.py
```

Or run with Streamlit for a web UI:
```bash
streamlit run main.py
```

## Project Structure

```
document-assistant/
├── ingestion.py          # Web crawling and indexing pipeline
├── main.py              # Main application entry point
├── logger.py            # Logging utilities
├── chroma_db/           # Vector store (auto-created)
├── pyproject.toml       # Project dependencies
└── README.md            # This file
```

## Configuration

Edit the following in `ingestion.py` to customize:

- **Target URL**: Change `https://cadquery.readthedocs.io/en/latest/` to your documentation site
- **Crawl Depth**: Set `limit` parameter in `firecrawl_app.crawl()`
- **Chunk Size**: Modify `chunk_size=4000` in `RecursiveCharacterTextSplitter`
- **Batch Size**: Adjust `batch_size=500` in `index_documents_async()`

## Key Dependencies

- **LangChain**: Document processing and embeddings
- **Firecrawl**: Web crawling with JavaScript rendering
- **Chroma**: Vector database for semantic search
- **HuggingFace**: Free embedding models
- **FastAPI**: REST API framework (optional)
- **Streamlit**: Web UI (optional)

## Performance

- **Embeddings**: Uses CPU-optimized HuggingFace model (fast, no GPU required)
- **Async Batching**: Processes 500 documents in parallel
- **Vector Search**: Sub-millisecond queries on moderate datasets

## Troubleshooting

**Empty content from some pages?**
- Some pages may rely entirely on JavaScript rendering - Firecrawl handles most cases but some complex SPAs may fail
- Try adjusting the `limit` parameter to crawl fewer pages

**API Rate Limiting?**
- Check your Firecrawl plan limits
- Add delays between crawls if needed

**Out of Memory?**
- Reduce `batch_size` in `index_documents_async()`
- Lower `limit` in Firecrawl crawl parameters

## License

MIT

## Contributing

Contributions welcome! Please submit issues and pull requests.
