#!/usr/bin/env python3
"""Load a local Hugging Face model with LangChain."""
import langchain_huggingface


def initialize_hf_llm(model_name, max_tokens):
    """Load the model as a text2text pipeline."""
    # first run downloads it, after that it comes from the cache
    llm = langchain_huggingface.HuggingFacePipeline.from_model_id(
        model_id=model_name,
        task="text2text-generation",
        model_kwargs={"dtype": "auto"},
        pipeline_kwargs={"max_new_tokens": max_tokens}
    )
    return llm
