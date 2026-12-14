#!/usr/bin/env python3
"""Chain that answers using documents and history."""
import langchain.chains.combine_documents
import langchain_core.prompts


def document_answer_chain(llm, system_message, human_message):
    """Create the prompt and the stuff documents chain."""
    # order: system, history, question
    history = langchain_core.prompts.MessagesPlaceholder(
        variable_name="chat_history"
    )
    prompt = langchain_core.prompts.ChatPromptTemplate.from_messages([
        ("system", system_message),
        history,
        ("human", human_message)
    ])

    # stuff = all the docs go inside {context}
    chain = langchain.chains.combine_documents.create_stuff_documents_chain(
        llm, prompt
    )
    return prompt, chain
