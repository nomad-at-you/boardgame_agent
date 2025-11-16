"""Gloomhaven Rulebook Assistant modules."""
from .document_processor import load_or_create_index, get_embed_model
from .agent import ask_gloomhaven, GloomhavenAgent

__all__ = [
    "ask_gloomhaven",  # Main function for notebook usage
    "GloomhavenAgent",
    "load_or_create_index",
    "get_embed_model",
]