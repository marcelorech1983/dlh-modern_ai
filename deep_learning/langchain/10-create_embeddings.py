#!/usr/bin/env python3
"""Load a model that turns text into vectors (embeddings)."""
import langchain_huggingface


def create_embeddings(model_name):
    """Return a HuggingFaceEmbeddings model."""
    embeddings = langchain_huggingface.HuggingFaceEmbeddings(
        model_name=model_name
    )
    return embeddings
