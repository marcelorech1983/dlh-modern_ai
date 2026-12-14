#!/usr/bin/env python3
"""Store document vectors in FAISS so we can search them."""
import langchain_community.vectorstores


def create_faiss_vectorstore(docs, embedding_model, k,
                             search_type="similarity"):
    """Return the FAISS vector store and a retriever for it."""
    # every document is turned into a vector and saved in the index
    vectorstore = langchain_community.vectorstores.FAISS.from_documents(
        docs, embedding_model
    )

    # the retriever returns the k closest documents for a question
    retriever = vectorstore.as_retriever(
        search_type=search_type,
        search_kwargs={"k": k}
    )
    return vectorstore, retriever
