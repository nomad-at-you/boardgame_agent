"""Web search tool for ReactAgent."""
from llama_index.core.tools import FunctionTool
from ..web_search import search_web


def create_web_search_tool():
    """Create FunctionTool for web search fallback.

    Returns:
        FunctionTool that can be used by ReactAgent
    """

    def search_web_for_rules(query: str) -> str:
        """Search the internet for Gloomhaven rule clarifications and discussions.

        Use this tool when the rulebook tool returns low confidence (high_confidence=false)
        or when additional context from community discussions would be helpful.

        This searches forums, FAQs, and community discussions for supplementary guidance.

        Args:
            query: Specific question about game rules to search for

        Returns:
            Summary of web search results with titles and snippets
        """
        results = search_web(query)

        # Format results as readable text for agent
        if not results or (len(results) == 1 and "Error" in results[0].get("title", "")):
            return "No relevant web results found or search failed."

        formatted = "Web search results:\n\n"
        for i, result in enumerate(results[:5], 1):
            formatted += f"{i}. **{result['title']}**\n"
            formatted += f"   URL: {result['url']}\n"
            formatted += f"   {result['snippet']}\n\n"

        return formatted

    return FunctionTool.from_defaults(
        fn=search_web_for_rules,
        name="search_web_for_rules",
        description=(
            "Search the internet for Gloomhaven rule clarifications and discussions. "
            "Use when rulebook tool returns low confidence (high_confidence=false) or "
            "when additional community context would help answer the question. "
            "This searches forums, FAQs, and community discussions for additional guidance. "
            "Input should be a specific question about game rules."
        )
    )