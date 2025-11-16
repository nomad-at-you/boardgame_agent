# Debugging Tools Usage Guide

This project includes advanced debugging capabilities for the Gloomhaven RAG agent, based on LlamaIndex best practices.

## Available Debugging Tools

### 1. **Phoenix Tracing** (Advanced RAG Visualization)
Phoenix provides real-time visualization of your RAG pipeline, showing:
- Document retrieval
- LLM calls
- Tool usage
- Agent reasoning steps
- Token usage
- Latency metrics

### 2. **Structured Logging** (Python logging)
Comprehensive logging across all modules with configurable levels.

## Quick Start

### Enable Phoenix Tracing

Add to your `.env` file:
```bash
ENABLE_PHOENIX=true
LOG_LEVEL=INFO
```

Or enable programmatically:
```python
from src.debug_config import initialize_debugging

# Enable Phoenix + set log level
debug = initialize_debugging(
    enable_phoenix=True,
    log_level="DEBUG"
)
```

Phoenix UI will be available at: **http://localhost:6006**

### Configure Logging Levels

Available levels (in order of verbosity):
- `DEBUG` - Very detailed, including JSON parsing details
- `INFO` - General operation info (default)
- `WARNING` - Only warnings and errors
- `ERROR` - Only errors

Set via environment:
```bash
export LOG_LEVEL=DEBUG
```

Or programmatically:
```python
from src.debug_config import initialize_debugging

initialize_debugging(log_level="DEBUG")
```

### Enable LlamaIndex Verbose Logging

To see detailed LlamaIndex internals:
```python
from src.debug_config import setup_llama_index_logging

# This reveals chunking, retrieval, prompts, etc.
setup_llama_index_logging(level="DEBUG")
```

## Usage Examples

### Example 1: Debug a Single Query

```python
from src.agent import ask_gloomhaven
from src.debug_config import initialize_debugging

# Enable debugging
initialize_debugging(
    enable_phoenix=True,
    log_level="DEBUG"
)

# Run query
result = ask_gloomhaven("We moved a monster 3 hexes but it had Move 2. Correct?")

# View traces at http://localhost:6006
```

### Example 2: Production Mode (Minimal Logging)

```python
from src.agent import ask_gloomhaven
from src.debug_config import initialize_debugging

# Minimal logging, no Phoenix
initialize_debugging(
    enable_phoenix=False,
    log_level="WARNING"
)

result = ask_gloomhaven("Question here")
```

### Example 3: Save Logs to File

```python
from pathlib import Path
from src.debug_config import initialize_debugging

initialize_debugging(
    log_level="INFO",
    log_file=Path("logs/debug.log")
)
```

### Example 4: Notebook Usage

```python
# In Jupyter notebook
from src.agent import ask_gloomhaven
from src.debug_config import initialize_debugging, setup_llama_index_logging

# Enable full debugging
initialize_debugging(enable_phoenix=True, log_level="DEBUG")
setup_llama_index_logging("DEBUG")

# Now all queries will be traced
result = ask_gloomhaven("Your question")

# Open http://localhost:6006 to see visualization
```

## What Each Tool Shows

### Phoenix Traces Show:
- **Spans**: Hierarchical view of operations
  - Document loading
  - Embedding generation
  - Vector search
  - LLM calls (with prompts & responses)
  - Tool executions
- **Metrics**: Token counts, latency, costs
- **Retrieval Quality**: Which chunks were retrieved and their scores

### Logs Show:
- **INFO**: Agent lifecycle, query processing, results
- **DEBUG**: Response parsing, JSON extraction, field validation
- **WARNING**: Missing fields, parsing issues
- **ERROR**: Exceptions with full stack traces

## Environment Variables

```bash
# .env file configuration

# Enable Phoenix tracing (default: false)
ENABLE_PHOENIX=true

# Logging level (default: INFO)
# Options: DEBUG, INFO, WARNING, ERROR
LOG_LEVEL=DEBUG

# LLM configuration
LLM_MODEL=qwen3:4b
OLLAMA_BASE_URL=http://localhost:11434
```

## Troubleshooting

### Phoenix not starting?
```bash
# Install dependencies
uv add arize-phoenix llama-index-callbacks-arize-phoenix

# Or with pip
pip install arize-phoenix llama-index-callbacks-arize-phoenix
```

### Too much output?
Lower log level:
```bash
export LOG_LEVEL=WARNING
```

### Want to see LLM prompts?
Enable LlamaIndex logging:
```python
from src.debug_config import setup_llama_index_logging
setup_llama_index_logging("DEBUG")
```

### Phoenix UI not accessible?
Check that port 6006 is available:
```bash
lsof -i :6006
```

## Performance Impact

- **Phoenix**: ~5-10% overhead (negligible for development)
- **INFO logging**: <1% overhead
- **DEBUG logging**: ~2-3% overhead
- **LlamaIndex DEBUG**: Can be verbose, use only when needed

## Best Practices

1. **Development**: Use `ENABLE_PHOENIX=true` + `LOG_LEVEL=DEBUG`
2. **Testing**: Use `LOG_LEVEL=INFO` + save to file
3. **Production**: Use `LOG_LEVEL=WARNING` + no Phoenix
4. **Debugging specific issues**: Enable LlamaIndex verbose logging temporarily

## Code Location

All debugging code is in:
- `src/debug_config.py` - Main debugging configuration
- `src/agent.py` - Logging integration (lines 1-22, throughout)

## Disabling Debugging

To disable all debugging:
```bash
# In .env
ENABLE_PHOENIX=false
LOG_LEVEL=ERROR
```

Or remove debug initialization from code (not recommended).