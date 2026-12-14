#!/usr/bin/env python3
"""Connect LangChain to a Mistral model through the Mistral API."""
import langchain_mistralai


def load_mistral(model_name, temperature):
    """Return a ChatMistralAI model (needs MISTRAL_API_KEY)."""
    # the API key is read from the MISTRAL_API_KEY environment variable
    llm = langchain_mistralai.ChatMistralAI(
        model=model_name,
        temperature=temperature
    )
    return llm
