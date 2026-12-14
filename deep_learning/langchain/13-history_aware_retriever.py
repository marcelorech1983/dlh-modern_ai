#!/usr/bin/env python3
"""Search documents using the chat history, not only the last question."""
import langchain.chains
import langchain_core.prompts


def build_history_aware_retriever(llm, retriever, human_message):
    """Return the search prompt and the history-aware retriever."""
    # order matters: first the history, then the new question
    history = langchain_core.prompts.MessagesPlaceholder(
        variable_name="chat_history"
    )
    prompt = langchain_core.prompts.ChatPromptTemplate.from_messages([
        history,
        ("human", human_message)
    ])

    # the llm writes a better search query, then the retriever uses it
    history_retriever = langchain.chains.create_history_aware_retriever(
        llm, retriever, prompt
    )
    return prompt, history_retriever
