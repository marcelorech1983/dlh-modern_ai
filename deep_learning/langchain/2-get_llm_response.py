#!/usr/bin/env python3
"""Send a prompt to a language model and get the answer back."""


def get_response(llm, prompt):
    """Return the full response of the model to the prompt."""
    # invoke works for models, chains and agents
    response = llm.invoke(prompt)
    return response
