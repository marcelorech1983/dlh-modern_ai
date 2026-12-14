#!/usr/bin/env python3
"""Load DistilBERT and its tokenizer for text classification."""
import transformers


def load_distilbert(model_name, num_classes, id2label, label2id):
    """Return the tokenizer and a DistilBERT model with a new head."""
    # the tokenizer must come from the same checkpoint as the model
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)

    # new classification head: one output per class, plus the label names
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_classes,
        id2label=id2label,
        label2id=label2id
    )
    return tokenizer, model
