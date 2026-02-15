pip install modal
modal token new
# training script:
train.py



app = modal.App("quantum-finetune")


@app.function(
    image=image,
    gpu="A10G",           # Change to "A100" if you have access
    timeout=60 * 60 * 4   # 4 hours
)
def train_model():
    import torch
    from datasets import load_dataset
    from transformers import (
        AutoTokenizer,
        AutoModelForCausalLM,
        TrainingArguments,
        Trainer,
        DataCollatorForLanguageModeling,
    )

    print("Loading dataset...")
    dataset = load_dataset("BoltzmannEntropy/QuantumLLMInstruct")
    dataset = dataset["train"].train_test_split(test_size=0.1, seed=42)

    train_dataset = dataset["train"]
    val_dataset = dataset["test"]

    model_name = "distilgpt2"

    print("Loading model...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

    def format_example(example):
        prompt = (
            "You are an expert in quantum circuits and optimization.\n\n"
            f"### Problem:\n{example['problem']}\n\n"
            "### Solution:\n"
        )
        return {"text": prompt + example["solution"]}

    train_dataset = train_dataset.map(format_example)
    val_dataset = val_dataset.map(format_example)

    def tokenize(example):
        tokens = tokenizer(
            example["text"],
            truncation=True,
            padding="max_length",
            max_length=512,
        )
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    train_dataset = train_dataset.map(tokenize, remove_columns=train_dataset.column_names)
    val_dataset = val_dataset.map(tokenize, remove_columns=val_dataset.column_names)

    train_dataset.set_format("torch")
    val_dataset.set_format("torch")

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )

    training_args = TrainingArguments(
        output_dir="/tmp/quantum_model",
        num_train_epochs=5,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=5e-5,
        warmup_ratio=0.1,
        weight_decay=0.01,
        evaluation_strategy="steps",
        save_strategy="steps",
        logging_steps=50,
        save_steps=500,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    print("Starting training...")
    trainer.train()

    print("Saving model...")
    trainer.save_model("/tmp/quantum_model")
    tokenizer.save_pretrained("/tmp/quantum_model")

    print("Training complete.")


@app.local_entrypoint()
def main():
    train_model.remote()

