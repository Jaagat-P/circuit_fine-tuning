!pip install -q transformers datasets peft accelerate bitsandbytes trl qiskit
import qiskit
print(qiskit.__version__)
pip install --upgrade qiskit
!pip install -q transformers datasets accelerate

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)


dataset = load_dataset("BoltzmannEntropy/QuantumLLMInstruct")

# Split train into train/validation (90/10)
dataset = dataset["train"].train_test_split(test_size=0.1)

train_dataset = dataset["train"]
val_dataset = dataset["test"]

print(train_dataset)
print(val_dataset)


model_name = "distilgpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id

def format_example(example):
    text = f"""Question:
{example['problem']}

Answer:
{example['solution']}"""
    return {"text": text}

train_dataset = train_dataset.map(format_example)
val_dataset = val_dataset.map(format_example)

def tokenize_function(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=512,
    )

train_dataset = train_dataset.map(tokenize_function, batched=True, remove_columns=train_dataset.column_names)
val_dataset = val_dataset.map(tokenize_function, batched=True, remove_columns=val_dataset.column_names)

train_dataset.set_format("torch")
val_dataset.set_format("torch")

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False  # causal LM
)

training_args = TrainingArguments(
    output_dir="./quantum_model",
    evaluation_strategy="steps",
    save_strategy="steps",
    logging_steps=50,
    save_steps=500,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=3,
    weight_decay=0.01,
    warmup_steps=100,
    logging_dir="./logs",
    load_best_model_at_end=True,
    fp16=torch.cuda.is_available(),  # use mixed precision if jetson?
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
)


trainer.train()


trainer.save_model("./quantum_finetuned_distilgpt2")
tokenizer.save_pretrained("./quantum_finetuned_distilgpt2")


def generate_answer(prompt):
    input_text = f"Question:\n{prompt}\n\nAnswer:\n"
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_length=300,
        temperature=0.7,
        top_p=0.9,
        do_sample=True
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

test_question = "How can I optimize a quantum circuit for limited qubit connectivity?"
print(generate_answer(test_question))



# for other adjustments, we can also run the use the code below?
# commnet this one out when running first. 


!pip install -q transformers datasets accelerate evaluate


import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)


dataset = load_dataset("BoltzmannEntropy/QuantumLLMInstruct")

# Split 90/10
dataset = dataset["train"].train_test_split(test_size=0.1, seed=42)

train_dataset = dataset["train"]
val_dataset = dataset["test"]

print("Train size:", len(train_dataset))
print("Val size:", len(val_dataset))

model_name = "distilgpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# GPT2 fix
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id


def format_example(example):
    prompt = (
        "You are an expert in quantum circuits, QASM, "
        "hardware constraints, and circuit optimization.\n\n"
        f"### Problem:\n{example['problem']}\n\n"
        "### Solution:\n"
    )

    full_text = prompt + example["solution"]

    return {"text": full_text}

train_dataset = train_dataset.map(format_example)
val_dataset = val_dataset.map(format_example)


def tokenize(example):
    tokenized = tokenizer(
        example["text"],
        truncation=True,
        max_length=512,
        padding="max_length"
    )

    tokenized["labels"] = tokenized["input_ids"].copy()

    return tokenized

train_dataset = train_dataset.map(tokenize, remove_columns=train_dataset.column_names)
val_dataset = val_dataset.map(tokenize, remove_columns=val_dataset.column_names)

train_dataset.set_format("torch")
val_dataset.set_format("torch")

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)



training_args = TrainingArguments(
    output_dir="./quantum_model",
    num_train_epochs=5,                        # More epochs
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,            # Simulate larger batch
    learning_rate=5e-5,                       # Stable LR
    warmup_ratio=0.1,
    weight_decay=0.01,
    logging_steps=50,
    evaluation_strategy="steps",
    save_strategy="steps",
    save_steps=500,
    save_total_limit=2,
    load_best_model_at_end=True,
    fp16=torch.cuda.is_available(),
    report_to="none"
)



trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator
)

trainer.train()


trainer.save_model("./quantum_finetuned_distilgpt2")
tokenizer.save_pretrained("./quantum_finetuned_distilgpt2")

def generate_answer(question):
    prompt = (
        "You are an expert in quantum circuits and optimization.\n\n"
        f"### Problem:\n{question}\n\n### Solution:\n"
    )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_length=400,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1,
        do_sample=True
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)

print(generate_answer("Optimize a 3-qubit circuit under nearest-neighbor hardware constraints."))


