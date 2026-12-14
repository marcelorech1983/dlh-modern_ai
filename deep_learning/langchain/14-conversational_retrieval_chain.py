#!/usr/bin/env python3
"""Join the retriever and the document chain into one RAG chain."""
import langchain.chains


def create_conversational_retrieval_chain(history_aware_retriever,
                                          document_chain):
    """Return a chain that finds documents and then answers."""
    # the result has the keys input, chat_history, context and answer
    chain = langchain.chains.create_retrieval_chain(
        history_aware_retriever, document_chain
    )
    return chain
