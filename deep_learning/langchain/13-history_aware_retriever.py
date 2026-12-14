#!/usr/bin/env python3
"""Retriever that also looks at the chat history."""
import langchain.chains
import langchain_core.prompts


def build_history_aware_retriever(llm, retriever, human_message):
    """Create the prompt and the history aware retriever."""
    # history first, then the new question
    history = langchain_core.prompts.MessagesPlaceholder(
        variable_name="chat_history"
    )
    prompt = langchain_core.prompts.ChatPromptTemplate.from_messages([
        history,
        ("human", human_message)
    ])

    # the llm rewrites the question so "them" makes sense
    history_retriever = langchain.chains.create_history_aware_retriever(
        llm, retriever, prompt
    )
    return prompt, history_retriever
