#!/usr/bin/env python3
"""Turn the text of the whole Emotion dataset into token ids."""


def tokenize_and_map(dataset, tokenizer, max_length, truncation, batched):
    """Return the tokenized train, validation and test splits."""
    def tokenize(batch):
        """Tokenize the text of one batch of rows."""
        # no padding here, the data collator pads each batch later
        return tokenizer(batch["text"],
                         max_length=max_length,
                         truncation=truncation)

    # map runs tokenize on every split (train, validation and test)
    tokenized = dataset.map(tokenize, batched=batched)

    train = tokenized["train"]
    validation = tokenized["validation"]
    test = tokenized["test"]
    return train, validation, test
