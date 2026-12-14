# Fine-Tuning Large Language Models

This project fine-tunes DistilBERT to detect emotions in tweets. It follows the full Hugging Face workflow for text classification: load the Emotion dataset, load DistilBERT with a new classification head, tokenize the tweets (with truncation), batch them with dynamic padding, and measure quality with weighted accuracy, precision, recall and F1. Then it sets the training arguments, trains and tests the model with the `Trainer`, saves it (and pushes it to the Hugging Face Hub), and uses it for predictions with an inference pipeline.

## Tasks

| # | Task | File | Status |
|---|---|---|---|
| 0 | Load Dataset for Sentiment Analysis | `0-load_dataset.py` | To do |
| 1 | Load Pretrained DistilBERT for Text Classification | `1-load_distilbert.py` | To do |
| 2 | Tokenize Dataset | `2-tokenize_and_map.py` | To do |
| 3 | Dynamic Padding | `3-dynamic_padding.py` | To do |
| 4 | Evaluation Metrics | `4-compute_metrics.py` | To do |
| 5 | Configure Training Arguments | `5-configure_training_arguments.py` | To do |
| 6 | Training Mode | `6-training_mode.py` | To do |
| 7 | Inference Mode | `7-inference_mode.py` | To do |

0 of 8 tasks complete.

## Dataset

- `dair-ai/emotion` — 20,000 English tweets labelled with 6 emotions (sadness, joy, love, anger, fear, surprise), split into 16,000 train, 2,000 validation and 2,000 test rows, used for tasks 0–7
- `distilbert-base-uncased` — the pretrained model from the Hugging Face Hub that is fine-tuned in tasks 1–7

## Requirements

- Python 3.11, pycodestyle 2.14.0
- torch 2.8.0+cpu, transformers 4.56.1, datasets 4.0.0, accelerate 1.12.0, sentence-transformers 5.1.0, tiktoken 0.11.0, sentencepiece 0.2.1, tabulate 0.9.0
- Every module and function documented
- Files start with `#!/usr/bin/env python3`, end with a newline, and are executable

## Author

Marcelo Rech — [github.com/marcelorech1983](https://github.com/marcelorech1983)
