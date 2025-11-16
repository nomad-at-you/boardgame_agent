"""Rulebook query tool for ReactAgent."""
import json
from llama_index.core.tools import FunctionTool
from ..rag_engine import query_rag


def create_rulebook_tool(index):
    """Create FunctionTool for querying the Gloomhaven rulebook.

    Args:
        index: VectorStoreIndex for the rulebook

    Returns:
        FunctionTool that can be used by ReactAgent
    """

    def query_rulebook(question: str) -> str:
        """Search the official Gloomhaven rulebook for rules and clarifications.

        Use this tool to find specific rules, gameplay mechanics, and official guidance
        about board game setup, combat, scenarios, and character abilities.

        Args:
            question: Clear question about Gloomhaven game rules

        Returns:
            JSON with:
            - explanation: detailed rule explanation
            - is_correct: whether user played correctly
            - category: rule category
            - confidence: similarity score (0.0-1.0, for display only)
            - high_confidence: boolean (true if confident, check this for routing decisions)
        """
        result = query_rag(index, question)
        print(json.dumps(result, indent=2))

        # Return as formatted JSON string for agent to parse
        return json.dumps(result, indent=2)

    return FunctionTool.from_defaults(
        fn=query_rulebook,
        name="query_gloomhaven_rulebook",
        description=(
            "Search the official Gloomhaven rulebook for information about game rules. "
            "Use this tool to find specific rules, clarifications, and official guidance "
            "about gameplay mechanics, setup, combat, scenarios, and character abilities. "
            "Returns JSON with explanation, is_correct, category, confidence (0.0-1.0), "
            "and high_confidence (boolean for routing decisions). "
            "Input should be a clear question about game rules."
        )
    )
