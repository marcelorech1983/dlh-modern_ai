#!/usr/bin/env python3
"""Use the fine-tuned model to classify new texts."""
import transformers


def inference_mode(model_path, top_k):
    """Return a text-classification pipeline that gives the top_k labels."""
    # the pipeline does tokenizer + model + softmax + label names for us
    classifier = transformers.pipeline("text-classification",
                                       model=model_path,
                                       top_k=top_k)
    return classifier
