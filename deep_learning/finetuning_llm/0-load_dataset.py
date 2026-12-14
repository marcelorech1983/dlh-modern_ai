#!/usr/bin/env python3
"""Load the Emotion dataset (tweets with 6 emotions) from Hugging Face."""
import datasets


def load_emotion_dataset():
    """Return the Emotion dataset with train, validation and test splits."""
    # downloads the dataset, or uses the cached copy if we have one
    dataset = datasets.load_dataset("dair-ai/emotion")
    return dataset
