#!/usr/bin/env python3
"""Chain that answers using documents and history."""
from langchain_core import prompts
from langchain.chains import combine_documents


def document_answer_chain(llm, system_message, human_message):
    """Create the prompt and the stuff documents chain."""
    # order: system, history, question
    history = prompts.MessagesPlaceholder(
        variable_name="chat_history"
    )
    prompt = prompts.ChatPromptTemplate.from_messages([
        ("system", system_message),
        history,
        ("human", human_message)
    ])

    # stuff = all the docs go inside {context}
    chain = combine_documents.create_stuff_documents_chain(
        llm, prompt
    )
    return prompt, chain
