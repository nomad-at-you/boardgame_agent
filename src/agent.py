"""Main agent coordinating RAG + web search using ReactAgent."""
import os
import asyncio
import logging
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from llama_index.core.agent import ReActAgent
from llama_index.llms.ollama import Ollama
from llama_index.core.workflow import Context
from .document_processor import load_or_create_index
from .tools.rulebook_tool import create_rulebook_tool
from .tools.web_search_tool import create_web_search_tool
from .debug_config import initialize_debugging

load_dotenv()

# Initialize debugging (will use env vars ENABLE_PHOENIX and LOG_LEVEL)
initialize_debugging()

logger = logging.getLogger(__name__)

# Global agent instance (lazy initialization)
_agent_instance = None


class RuleExplanation(BaseModel):
    """Structured output for Gloomhaven rule explanations."""
    explanation: str = Field(description="Detailed rule explanation citing sources")
    is_correct: bool = Field(description="Whether user played correctly per official rules")
    category: str = Field(description="One of: BoardGameSetup, Combat, Scenario, Character")
    confidence: float = Field(description="Confidence score 0.0-1.0 from similarity")


def load_system_prompt() -> str:
    """Load system prompt from prompts directory."""
    prompt_path = Path(__file__).parent.parent / "prompts" / "agent_system.txt"
    return prompt_path.read_text()


class GloomhavenAgent:
    """ReactAgent-based agent that coordinates rulebook queries and web search."""

    def __init__(self):
        """Initialize the ReactAgent with tools."""
        logger.info("Loading index...")
        self.index = load_or_create_index()

        logger.info(f"Setting up LLM (model={os.getenv('LLM_MODEL', 'qwen3:4b')})...")
        self.llm = Ollama(
            model=os.getenv("LLM_MODEL", "qwen3:4b"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            request_timeout=120.0,
        )

        logger.info("Creating tools...")
        # Create tools for the agent
        self.tools = [
            create_rulebook_tool(self.index),
            create_web_search_tool(),
        ]

        logger.info("Initializing ReactAgent...")
        # Create ReactAgent with tools and system prompt
        self.agent = ReActAgent(
            tools=self.tools,
            llm=self.llm,
            verbose=True,
            system_prompt=load_system_prompt(),
            output_cls=RuleExplanation,  # Force structured JSON output
        )

        # Create context for conversation
        self.ctx = Context(self.agent)
        logger.info("GloomhavenAgent initialized successfully")

    def query(self, question: str):
        """Query agent with a Gloomhaven rules question.

        Args:
            question: User's question about Gloomhaven rules

        Returns:
            Raw response from ReactAgent
        """
        try:
            logger.info(f"Processing query: {question}")

            # Run the agent and get response
            response = self._run_agent_sync(question)

            logger.debug(f"Response type: {type(response)}")
            logger.info("Query completed successfully")

            # Return response directly
            return response

        except Exception as e:
            logger.error(f"Error during query: {e}", exc_info=True)
            raise

    def _run_agent_sync(self, question: str):
        """Run the agent synchronously, handling both Jupyter and regular Python."""
        handler = self.agent.run(user_msg=question, ctx=self.ctx)

        # Check if we're in an event loop (like Jupyter)
        try:
            loop = asyncio.get_running_loop()
            # We're in a running loop (Jupyter) - use nest_asyncio or create task
            import nest_asyncio
            nest_asyncio.apply()
            return asyncio.run(self._await_handler(handler))
        except RuntimeError:
            # No running loop - safe to use asyncio.run()
            return asyncio.run(self._await_handler(handler))

    async def _await_handler(self, handler):
        """Await the handler to get the response."""
        return await handler


def ask_gloomhaven(question: str):
    """Ask a Gloomhaven rules question.

    This is the main function for notebook usage. It handles initialization
    and returns the structured response.

    Args:
        question: Your Gloomhaven rules question (should include specific scenario)

    Returns:
        Dict with explanation, is_correct, category, confidence

    Example:
        >>> result = ask_gloomhaven(
        ...     "We played initiative 50 before initiative 20. Was this correct?"
        ... )
        >>> print(result)
    """
    global _agent_instance

    # Initialize agent if needed (cached after first call)
    if _agent_instance is None:
        logger.info("Initializing GloomhavenAgent...")
        _agent_instance = GloomhavenAgent()

    # Use ReactAgent for query (with tool routing)
    logger.info(f"Processing query: {question}")
    response = _agent_instance.query(question)
    logger.info("Query completed successfully")

    # Debug: log response type and structure
    logger.debug(f"Response type: {type(response)}")
    logger.debug(f"Response attributes: {dir(response) if hasattr(response, '__dict__') else 'N/A'}")

    # Extract structured response (Pydantic model enforced by output_cls)
    structured_response = None

    # Try attribute access first
    if hasattr(response, 'structured_response'):
        structured_response = response.structured_response
        logger.debug(f"Found structured_response via attribute: {type(structured_response)}")
    # Try dict access if attribute doesn't exist
    elif isinstance(response, dict) and 'structured_response' in response:
        structured_response = response['structured_response']
        logger.debug(f"Found structured_response via dict: {type(structured_response)}")

    if structured_response:
        # Convert Pydantic model to dict if needed
        if hasattr(structured_response, 'model_dump'):
            result = structured_response.model_dump()
        elif isinstance(structured_response, dict):
            result = structured_response
        else:
            result = dict(structured_response)
        logger.info(f"Extracted structured response: {result}")
    else:
        # Fallback: parse JSON from text response
        logger.warning("No structured_response found, falling back to text parsing")
        from .rag_engine import parse_json_response
        result = parse_json_response(str(response))

    return result