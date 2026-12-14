#!/usr/bin/env python3
"""Answer a question using documents and the chat history."""
import langchain.chains.combine_documents
import langchain_core.prompts


def document_answer_chain(llm, system_message, human_message):
    """Return the chat prompt and the chain that reads the documents."""
    # order matters: system, then the history, then the new question
    history = langchain_core.prompts.MessagesPlaceholder(
        variable_name="chat_history"
    )
    prompt = langchain_core.prompts.ChatPromptTemplate.from_messages([
        ("system", system_message),
        history,
        ("human", human_message)
    ])

    # "stuff" puts all the documents into {context} of the prompt
    chain = langchain.chains.combine_documents.create_stuff_documents_chain(
        llm, prompt
    )
    return prompt, chain
