#!/usr/bin/env python3
"""Pad each batch only as long as its longest sentence."""
import transformers


def create_data_collator(tokenizer):
    """Return a DataCollatorWithPadding that pads every batch on the fly."""
    # it uses the tokenizer to know the pad id and how to pad
    data_collator = transformers.DataCollatorWithPadding(tokenizer=tokenizer)
    return data_collator
