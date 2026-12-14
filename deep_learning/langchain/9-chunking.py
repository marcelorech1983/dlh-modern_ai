#!/usr/bin/env python3
"""Split the documents into chunks."""
import langchain_text_splitters


def split_into_chunks(docs, chunk_size, chunk_overlap):
    """Split docs with the recursive character splitter."""
    # size is in characters, not words
    splitter = langchain_text_splitters.RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    return chunks
