#!/usr/bin/env python3
"""Make a reusable chat prompt with system and human messages."""
import langchain_core.prompts


def create_chat_prompt_template(system_message, human_message,
                                placeholder=None):
    """Return a ChatPromptTemplate, with an optional extra placeholder."""
    messages = [
        ("system", system_message),
        ("human", human_message)
    ]

    # task 6 also passes "{agent_scratchpad}" for the agent's notes
    if placeholder is not None:
        messages.append(("placeholder", placeholder))

    template = langchain_core.prompts.ChatPromptTemplate.from_messages(
        messages
    )
    return template
