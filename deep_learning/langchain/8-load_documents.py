#!/usr/bin/env python3
"""Load the files of a folder as documents."""
import langchain_community.document_loaders


def load_documents(folder_path, file_pattern):
    """Load every file that matches the pattern."""
    # TextLoader reads each file, utf-8 because of the curly quotes
    loader = langchain_community.document_loaders.DirectoryLoader(
        folder_path,
        glob=file_pattern,
        loader_cls=langchain_community.document_loaders.TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )
    documents = loader.load()
    return documents
