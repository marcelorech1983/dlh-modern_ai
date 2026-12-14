#!/usr/bin/env python3
"""Ask the model something and get the answer."""


def get_response(llm, prompt):
    """Send the prompt and return the whole response."""
    # invoke also works later for the agents
    response = llm.invoke(prompt)
    return response
