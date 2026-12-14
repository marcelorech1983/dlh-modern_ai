#!/usr/bin/env python3
"""Compute accuracy, precision, recall and F1 for the classifier."""
import numpy as np
import sklearn.metrics


def compute_metrics(predictions):
    """Return a dict with accuracy and weighted precision, recall and F1."""
    # the Trainer gives us the raw scores (logits) and the true labels
    logits = predictions.predictions
    labels = predictions.label_ids

    # the predicted class is the one with the highest logit
    predicted = np.argmax(logits, axis=-1)

    # accuracy: how many predictions were right
    accuracy = sklearn.metrics.accuracy_score(labels, predicted)

    # weighted average: each class counts as much as its size
    # zero_division=0 avoids a warning when a class is never predicted
    precision, recall, f1, _ = sklearn.metrics.precision_recall_fscore_support(
        labels, predicted, average="weighted", zero_division=0
    )

    # float() so we return normal Python numbers
    result = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1)
    }
    return result
