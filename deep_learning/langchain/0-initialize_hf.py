#!/usr/bin/env python3
"""Load a local Hugging Face model with LangChain."""
from langchain_community import llms


def initialize_hf_llm(model_name, max_tokens):
    """Load the model as a text2text pipeline."""
    # first run downloads it, after that it comes from the cache
    llm = llms.HuggingFacePipeline.from_model_id(
        model_id=model_name,
        task="text2text-generation",
        model_kwargs={"dtype": "auto"},
        pipeline_kwargs={"max_new_tokens": max_tokens}
    )
    return llm
