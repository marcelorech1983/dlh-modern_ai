#!/usr/bin/env python3
"""Embedding model to turn text into vectors."""
import langchain_huggingface


def create_embeddings(model_name):
    """Load the embedding model from Hugging Face."""
    embeddings = langchain_huggingface.HuggingFaceEmbeddings(
        model_name=model_name
    )
    return embeddings
