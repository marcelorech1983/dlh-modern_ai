#!/usr/bin/env python3
"""Make the list of messages for a chat model."""
from langchain_core import messages


def setup_message_sequence(system_msg, human_msgs):
    """Put the system message first, then the human ones."""
    # system goes first, it gives the rules
    system = messages.SystemMessage(content=system_msg)
    msg_list = [system]

    # keep the questions in the same order
    for text in human_msgs:
        human = messages.HumanMessage(content=text)
        msg_list.append(human)
    return msg_list
