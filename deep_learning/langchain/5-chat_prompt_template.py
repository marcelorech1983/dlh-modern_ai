#!/usr/bin/env python3
"""Chat prompt template with system and human messages."""
import langchain_core.prompts


def create_chat_prompt_template(system_message, human_message,
                                placeholder=None):
    """Create the chat prompt, placeholder is optional."""
    messages = [
        ("system", system_message),
        ("human", human_message)
    ]

    # the task 6 main sends a third thing, the agent_scratchpad
    if placeholder is not None:
        messages.append(("placeholder", placeholder))

    template = langchain_core.prompts.ChatPromptTemplate.from_messages(
        messages
    )
    return template
