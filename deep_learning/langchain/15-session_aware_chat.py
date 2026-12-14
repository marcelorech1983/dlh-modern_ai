#!/usr/bin/env python3
"""Give the RAG chatbot a memory for each session."""
import langchain_core.runnables.history


def create_session_aware_chat(retrieval_chain, get_session_history,
                              input_key, history_key, output_key):
    """Return the chain wrapped with a chat history per session."""
    # it loads the history before the call and saves the new messages
    chain = langchain_core.runnables.history.RunnableWithMessageHistory(
        retrieval_chain,
        get_session_history,
        input_messages_key=input_key,
        history_messages_key=history_key,
        output_messages_key=output_key
    )
    return chain
