#!/usr/bin/env python3
"""Chatbot that remembers each session."""
import langchain_core.runnables.history


def create_session_aware_chat(retrieval_chain, get_session_history,
                              input_key, history_key, output_key):
    """Wrap the chain so it keeps the history."""
    # no need to pass the history by hand anymore
    chain = langchain_core.runnables.history.RunnableWithMessageHistory(
        retrieval_chain,
        get_session_history,
        input_messages_key=input_key,
        history_messages_key=history_key,
        output_messages_key=output_key
    )
    return chain
