#!/usr/bin/env python3
"""Load text files from a folder as LangChain documents."""
import langchain_community.document_loaders


def load_documents(folder_path, file_pattern):
    """Return a list of documents, one for each matching file."""
    # DirectoryLoader finds the files, TextLoader reads each one
    loader = langchain_community.document_loaders.DirectoryLoader(
        folder_path,
        glob=file_pattern,
        loader_cls=langchain_community.document_loaders.TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )
    documents = loader.load()
    return documents
