"""Document processing: PDF loading, chunking, indexing."""
import os
from pathlib import Path

from dotenv import load_dotenv
from llama_parse import LlamaParse
from llama_index.core import VectorStoreIndex, load_index_from_storage, StorageContext
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import MarkdownNodeParser
from llama_index.embeddings.ollama import OllamaEmbedding

load_dotenv()

# Project root is parent of src/
PROJECT_ROOT = Path(__file__).parent.parent


def get_embed_model():
    """Create Ollama embedding model."""
    return OllamaEmbedding(
        model_name=os.getenv("EMBEDDING_MODEL", "qwen3-embedding:0.6b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    )


def load_or_create_index(input_dir=None, storage_dir=None):
    """Load existing index or create new one from PDFs using LlamaParse."""
    input_dir = input_dir or os.getenv("INPUT_DIR", "files")
    storage_dir = storage_dir or os.getenv("STORAGE_DIR", "./storage")

    # Resolve paths relative to project root
    input_dir = str(PROJECT_ROOT / input_dir) if not Path(input_dir).is_absolute() else input_dir
    storage_dir = str(PROJECT_ROOT / storage_dir) if not Path(storage_dir).is_absolute() else storage_dir

    embed_model = get_embed_model()

    # Load existing index if available
    index_store_path = Path(storage_dir) / "index_store.json"
    if os.path.exists(storage_dir) and index_store_path.exists():
        print(f"Loading existing index from {storage_dir}...")
        return load_index_from_storage(
            StorageContext.from_defaults(persist_dir=storage_dir),
            embed_model=embed_model
        )

    # Create new index using LlamaParse
    print(f"Creating new index from {input_dir}...")
    print(f"Using LlamaParse for document loading")

    print(f"[1/3] Loading documents with LlamaParse from {input_dir}...")
    llama_parser = LlamaParse(
        api_key=os.getenv("LLAMA_PARSE_API_KEY"),
        result_type=os.getenv("LLAMA_PARSE_RESULT_TYPE", "markdown"),
        base_url=os.getenv("LLAMA_PARSE_BASE_URL")
    )
    file_extractor = {".pdf": llama_parser}
    reader = SimpleDirectoryReader(
        input_dir=input_dir,
        file_extractor=file_extractor,
        recursive=True
    )
    all_documents = reader.load_data()
    print(f"Loaded {len(all_documents)} document(s)")

    print(f"[2/3] Parsing markdown with MarkdownNodeParser...")
    node_parser = MarkdownNodeParser()
    nodes = node_parser.get_nodes_from_documents(all_documents)
    print(f"Created {len(nodes)} chunks")

    print(f"[3/3] Building vector index + generating embeddings...")
    index = VectorStoreIndex(nodes=nodes, embed_model=embed_model, show_progress=True)

    print(f"[4/4] Persisting index to {storage_dir}...")
    index.storage_context.persist(persist_dir=storage_dir)
    print(f"Index saved successfully!")

    return index