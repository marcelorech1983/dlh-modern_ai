#!/usr/bin/env python3
"""Build the list of messages that we send to a chat model."""
import langchain_core.messages


def setup_message_sequence(system_msg, human_msgs):
    """Return one SystemMessage followed by the HumanMessages."""
    # the system message goes first: it sets the rules for the model
    system = langchain_core.messages.SystemMessage(content=system_msg)
    messages = [system]

    # then one human message for each text, in the same order
    for text in human_msgs:
        human = langchain_core.messages.HumanMessage(content=text)
        messages.append(human)
    return messages
