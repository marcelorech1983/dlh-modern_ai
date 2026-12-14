#!/usr/bin/env python3
"""Set the training arguments for fine-tuning with the Trainer."""
import transformers


def configure_training_args(output_dir, epochs, per_device_train_batch_size,
                            per_device_eval_batch_size, learning_rate,
                            weight_decay, metric_for_best_model, seed):
    """Return the TrainingArguments for the fine-tuning run."""
    training_args = transformers.TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_eval_batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        # evaluate and save a checkpoint at the end of every epoch
        eval_strategy="epoch",
        save_strategy="epoch",
        # at the end, load the best checkpoint (higher metric is better)
        load_best_model_at_end=True,
        metric_for_best_model=metric_for_best_model,
        greater_is_better=True,
        # upload the trained model to the Hugging Face Hub
        push_to_hub=True,
        seed=seed
    )
    return training_args
