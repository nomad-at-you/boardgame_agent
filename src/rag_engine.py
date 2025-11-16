"""RAG query engine with confidence scoring and structured JSON output."""
import os
import json
from typing import Dict, Optional
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from llama_index.llms.ollama import Ollama
from llama_index.core import PromptTemplate

load_dotenv()


def load_prompt_template(filename: str) -> str:
    """Load prompt template from prompts folder."""
    prompt_path = Path(__file__).parent.parent / "prompts" / filename
    with open(prompt_path, 'r') as f:
        return f.read()


class RuleResponse(BaseModel):
    """Structured response from RAG query."""
    explanation: str = Field(description="Detailed explanation of the rule")
    is_correct: bool = Field(description="Whether the user handled the situation correctly")
    category: str = Field(description="Rule category: BoardGameSetup, Combat, Scenario, or Character")


def extract_confidence_from_scores(response) -> float:
    """Extract confidence from retrieval similarity scores."""
    if not hasattr(response, 'source_nodes') or not response.source_nodes:
        return 0.0

    # Calculate average similarity score from retrieved nodes
    scores = [node.score for node in response.source_nodes if node.score is not None]
    if not scores:
        return 0.0

    return sum(scores) / len(scores)


def parse_json_response(text: str) -> Dict:
    """Parse JSON from response text, handling common formatting issues."""
    # Remove markdown code blocks if present
    text = text.strip()
    if text.startswith("```"):
        # Remove ```json or ``` prefix and ``` suffix
        lines = text.split('\n')
        text = '\n'.join(lines[1:-1]) if len(lines) > 2 else text

    # Try to extract JSON object
    start = text.find('{')
    end = text.rfind('}')
    if start != -1 and end != -1:
        text = text[start:end+1]

    return json.loads(text)


def query_rag(
    index,
    query: str,
    similarity_top_k: Optional[int] = None,
    max_retries: int = 3,
) -> Dict:
    """Query RAG system and return structured JSON with confidence."""
    similarity_top_k = similarity_top_k or int(os.getenv("SIMILARITY_TOP_K", "5"))
    confidence_threshold = float(os.getenv("CONFIDENCE_THRESHOLD", "0.6"))

    llm = Ollama(
        model=os.getenv("LLM_MODEL", "qwen3:4b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        request_timeout=300.0,  # 5min for complex reasoning
    )

    # Load custom prompt template
    prompt_template_str = load_prompt_template("rule_explanation_json.txt")
    prompt_template = PromptTemplate(prompt_template_str)

    query_engine = index.as_query_engine(
        llm=llm,
        similarity_top_k=similarity_top_k,
        text_qa_template=prompt_template,
    )

    # Retry loop for JSON parsing
    last_error = None
    for attempt in range(max_retries):
        try:
            response = query_engine.query(query)

            # Extract confidence from similarity scores
            confidence = extract_confidence_from_scores(response)
            high_confidence = confidence >= confidence_threshold

            # Parse JSON response
            response_text = str(response)

            parsed_json = parse_json_response(response_text)

            # Validate with Pydantic
            validated = RuleResponse(**parsed_json)

            # Return validated response with confidence
            return {
                "explanation": validated.explanation,
                "is_correct": validated.is_correct,
                "category": validated.category,
                "confidence": confidence,
                "high_confidence": high_confidence,
            }

        except (json.JSONDecodeError, ValidationError, KeyError) as e:
            last_error = e
            if attempt < max_retries - 1:
                # Retry with same query
                continue
            else:
                # Final attempt failed, return error response
                return {
                    "explanation": f"Error parsing response: {str(last_error)}",
                    "is_correct": False,
                    "category": "Error",
                    "confidence": 0.0,
                    "high_confidence": False,
                    "error": str(last_error),
                }