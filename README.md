# Gloomhaven Rulebook RAG Agent

AI agent validates whether board game players followed official Gloomhaven rules correctly using RAG.

## Tech Stack

- **LLM Framework**: LlamaIndex (ReAct agent)
- **LLM**: Ollama (qwen3:4b local)
- **Embeddings**: qwen3-embedding:0.6b
- **PDF Parsing**: LlamaParse
- **Observability**: Phoenix
- **Search**: DuckDuckGo (fallback)

## Setup

```bash
# Install dependencies
uv sync

# Configure environment
cp .env.example .env  # Add LLAMA_PARSE_API_KEY

# Start Ollama
ollama pull qwen3:4b
ollama pull qwen3-embedding:0.6b

# Run evaluation notebook
jupyter notebook notebooks/demo.ipynb
```

## Architecture

```
User Query → ReactAgent → Tools:
  1. query_gloomhaven_rulebook (RAG on PDF)
  2. search_web_for_rules (DuckDuckGo fallback)
→ Structured Output (explanation, is_correct, category, confidence)
```

## 📁 Project Structure

### Core Source Code
- [`src/agent.py`](src/agent.py) - ReAct agent orchestrator
- [`src/rag_engine.py`](src/rag_engine.py) - RAG query execution
- [`src/document_processor.py`](src/document_processor.py) - PDF→index pipeline
- [`src/evaluator.py`](src/evaluator.py) - Test framework & synthetic generation
- [`src/synthetic_generator.py`](src/synthetic_generator.py) - LLM-based test generation
- [`src/debug_config.py`](src/debug_config.py) - Phoenix tracing & logging
- [`src/web_search.py`](src/web_search.py) - DuckDuckGo search fallback
- [`src/tools/`](src/tools/) - Tool definitions (rulebook, web search)

### Data & Examples
- [`data/seed_examples.json`](data/seed_examples.json) - 6 hand-crafted test cases
- [`files/21-gloomhaven-rulebook.pdf`](files/21-gloomhaven-rulebook.pdf) - Official rulebook (52 pages, 13MB)

### Notebooks & Demos
- [`notebooks/demo.ipynb`](notebooks/demo.ipynb) - **Interactive evaluation with full outputs** (71.4% accuracy achieved)

### Prompts
- [`prompts/agent_system.txt`](prompts/agent_system.txt) - ReactAgent system prompt
- [`prompts/rule_explanation_json.txt`](prompts/rule_explanation_json.txt) - RAG query template

### Configuration
- [`.env`](.env) - Environment variables (Ollama config, API keys, thresholds)
- [`pyproject.toml`](pyproject.toml) - Dependencies & project metadata

## 📖 Documentation

- [`INTERVIEW_PREP.md`](INTERVIEW_PREP.md) - **Architecture deep dive** (412 lines)
- [`DEBUG_USAGE.md`](DEBUG_USAGE.md) - Phoenix/logging guide (230 lines)
- [`CLAUDE.md`](CLAUDE.md) - Project conventions for Claude Code

## 🧪 Evaluation Results

From [`notebooks/demo.ipynb`](notebooks/demo.ipynb):
- **Overall Accuracy**: 71.4% (15/21 tests passed)
- **Category Accuracy**: 76.2% (16/21 correct)
- **Correctness Accuracy**: 90.5% (19/21 correct)
- **Average Confidence**: 0.72

See notebook for full evaluation details with outputs preserved.