#!/usr/bin/env python3
"""Run a Hugging Face model on our computer through LangChain."""
import langchain_huggingface


def initialize_hf_llm(model_name, max_tokens):
    """Return a HuggingFacePipeline for text-to-text generation."""
    # downloads the model the first time, then uses the cached copy
    llm = langchain_huggingface.HuggingFacePipeline.from_model_id(
        model_id=model_name,
        task="text2text-generation",
        model_kwargs={"dtype": "auto"},
        pipeline_kwargs={"max_new_tokens": max_tokens}
    )
    return llm
