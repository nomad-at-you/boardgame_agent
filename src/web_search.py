"""Web search fallback using DuckDuckGo."""
from typing import List, Dict
from ddgs import DDGS


def format_gloomhaven_query(query: str) -> str:
    """Format query to be Gloomhaven-specific."""
    # Add Gloomhaven context if not already present
    query_lower = query.lower()
    if "gloomhaven" not in query_lower:
        return f"Gloomhaven rules {query}"
    return query


def search_web(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Search web using DuckDuckGo."""
    try:
        # Format query for Gloomhaven context
        formatted_query = format_gloomhaven_query(query)

        # Perform search
        with DDGS() as ddgs:
            results = list(ddgs.text(
                formatted_query,
                max_results=max_results
            ))

        # Return structured results
        return [
            {
                "title": result.get("title", ""),
                "url": result.get("href", ""),
                "snippet": result.get("body", ""),
            }
            for result in results
        ]

    except Exception as e:
        # Return error info if search fails
        return [{
            "title": "Search Error",
            "url": "",
            "snippet": f"Web search failed: {str(e)}",
        }]