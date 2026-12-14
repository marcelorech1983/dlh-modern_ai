#!/usr/bin/env python3
"""Retriever that also looks at the chat history."""
from langchain_core import prompts
from langchain import chains


def build_history_aware_retriever(llm, retriever, human_message):
    """Create the prompt and the history aware retriever."""
    # history first, then the new question
    history = prompts.MessagesPlaceholder(
        variable_name="chat_history"
    )
    prompt = prompts.ChatPromptTemplate.from_messages([
        history,
        ("human", human_message)
    ])

    # the llm rewrites the question so "them" makes sense
    history_retriever = chains.create_history_aware_retriever(
        llm, retriever, prompt
    )
    return prompt, history_retriever
