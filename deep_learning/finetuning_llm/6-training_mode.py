#!/usr/bin/env python3
"""Fine-tune the model, test it and save it."""
import transformers


def train_model(model, training_args, train_dataset, eval_dataset,
                test_dataset, tokenizer, data_collator, compute_metrics,
                model_save_name):
    """Train, evaluate on the test set and save the model and tokenizer."""
    # the Trainer runs the whole training loop for us
    trainer = transformers.Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics
    )

    # train, and check the validation set at the end of every epoch
    train_results = trainer.train()

    # the test set is used once, at the very end
    test_results = trainer.evaluate(eval_dataset=test_dataset)

    # save the model and the tokenizer in the same folder
    # (save_model also pushes to the Hub because push_to_hub=True)
    trainer.save_model(model_save_name)
    tokenizer.save_pretrained(model_save_name)

    return trainer, train_results, test_results
