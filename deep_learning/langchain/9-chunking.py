#!/usr/bin/env python3
"""Cut long documents into smaller overlapping chunks."""
import langchain_text_splitters


def split_into_chunks(docs, chunk_size, chunk_overlap):
    """Return a list of chunks of at most chunk_size characters."""
    # it tries to cut at paragraphs, then lines, then words
    splitter = langchain_text_splitters.RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(docs)
    return chunks
