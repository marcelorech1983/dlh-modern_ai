#!/usr/bin/env python3
"""Split the documents into chunks."""
from langchain import text_splitter


def split_into_chunks(docs, chunk_size, chunk_overlap):
    """Split docs with the recursive character splitter."""
    # size is in characters, not words
    splitter = text_splitter.RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    return chunks
