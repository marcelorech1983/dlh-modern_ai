#!/usr/bin/env python3
"""Make the list of messages for a chat model."""
import langchain_core.messages


def setup_message_sequence(system_msg, human_msgs):
    """Put the system message first, then the human ones."""
    # system goes first, it gives the rules
    system = langchain_core.messages.SystemMessage(content=system_msg)
    messages = [system]

    # keep the questions in the same order
    for text in human_msgs:
        human = langchain_core.messages.HumanMessage(content=text)
        messages.append(human)
    return messages
