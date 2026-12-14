#!/usr/bin/env python3
"""Use a Mistral chat model with LangChain."""
import langchain_mistralai


def load_mistral(model_name, temperature):
    """Create the Mistral chat model."""
    # no key here, it reads MISTRAL_API_KEY from the environment
    llm = langchain_mistralai.ChatMistralAI(
        model=model_name,
        temperature=temperature
    )
    return llm
