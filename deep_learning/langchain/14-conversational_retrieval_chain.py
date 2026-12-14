#!/usr/bin/env python3
"""Put retriever and document chain together."""
from langchain import chains


def create_conversational_retrieval_chain(history_aware_retriever,
                                          document_chain):
    """Create the retrieval chain."""
    # the answer ends up in result["answer"]
    chain = chains.create_retrieval_chain(
        history_aware_retriever, document_chain
    )
    return chain
