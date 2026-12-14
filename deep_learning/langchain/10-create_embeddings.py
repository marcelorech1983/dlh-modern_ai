#!/usr/bin/env python3
"""Embedding model to turn text into vectors."""
from langchain_huggingface import HuggingFaceEmbeddings


def create_embeddings(model_name):
    """Load the embedding model from Hugging Face."""
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name
    )
    return embeddings
