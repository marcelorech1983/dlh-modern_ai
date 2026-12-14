#!/usr/bin/env python3
"""FAISS vector store for the search."""
import langchain_community.vectorstores


def create_faiss_vectorstore(docs, embedding_model, k,
                             search_type="similarity"):
    """Build the vector store and its retriever."""
    # embeds all the chunks, takes a moment
    vectorstore = langchain_community.vectorstores.FAISS.from_documents(
        docs, embedding_model
    )

    # k = how many chunks come back
    retriever = vectorstore.as_retriever(
        search_type=search_type,
        search_kwargs={"k": k}
    )
    return vectorstore, retriever
