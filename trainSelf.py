"""Distil a privileged system prompt into LoRA adapters.

The teacher sees SYSTEM_PROMPT and the task; the student sees the task only.
Both score the same generated answer token ids. See
distillation-decomposition.md for the quantity being measured.
"""
import torch

import benchmark
from distill import (answer_logits, as_teacher, batch_terms, encode_prompt,
                     evaluate_kl, generate_answer_ids, pad_batch)

# Add device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_name = "meta-llama/Llama-2-7b-hf"

# Define system prompt and tasks
SYSTEM_PROMPT = """You are a helpful AI assistant that provides clear, accurate, and concise responses.
Always format code properly and explain technical concepts clearly."""

tasks = [
    "Explain how a binary search works.",
    "What is the difference between a list and tuple in Python?",
    "How does garbage collection work in Python?",
    "Explain the concept of decorators in Python.",
]

# The teacher law is softmax(teacher logits / TEACHER_TEMPERATURE); answers are
# sampled from that same law.
TEACHER_TEMPERATURE = 0.7

# Training configuration
training_args = {
    "learning_rate": 1e-5,
    "num_train_epochs": 3000,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 4,
}


def teacher_prompt(task):
    return f"{SYSTEM_PROMPT}\n\nTask: {task}"


def student_prompt(task):
    return f"\n\nTask: {task}"


def load_model():
    """Return (model, tokenizer): one network, adapters on for the student."""
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto"  # This will handle CUDA allocation efficiently
    )

    # Set padding token for the tokenizer
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        # Resize token embeddings for the model to account for the new token
        base_model.resize_token_embeddings(len(tokenizer))

    # Configure LoRA to only train the adapters
    lora_config = LoraConfig(
        r=8,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        modules_to_save=None  # Don't save any full modules
    )

    # Adds the adapters to base_model in place: teacher and student share it,
    # and the teacher is obtained with the adapters disabled (distill.as_teacher).
    model = get_peft_model(base_model, lora_config)

    # Print only the trainable parameters (should be much smaller)
    print("Trainable parameters for LoRA adapters:")
    model.print_trainable_parameters()
    return model, tokenizer


def generate_response(model, tokenizer, prompt, max_length=512, temperature=1.0):
    """Sample a continuation and decode the newly generated tokens only."""
    prompt_ids = encode_prompt(tokenizer, prompt, max_length // 2)
    answer_ids = generate_answer_ids(
        model, prompt_ids, max_length // 2, temperature=temperature,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id, device=device)
    return tokenizer.decode(answer_ids, skip_special_tokens=True)


# Create training dataset
def create_training_examples(model, tokenizer, max_length=512):
    examples = []
    for task in tasks:
        teacher_ids = encode_prompt(tokenizer, teacher_prompt(task), max_length // 2)
        student_ids = encode_prompt(tokenizer, student_prompt(task), max_length // 2)
        print(f"Teacher prompt: \n{teacher_prompt(task)}")
        # Get teacher's response: new token ids only, adapters disabled
        with model.disable_adapter():
            answer_ids = generate_answer_ids(
                model, teacher_ids, max_length // 2,
                temperature=TEACHER_TEMPERATURE,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id, device=device)
        print(f"Teacher response: \n{tokenizer.decode(answer_ids, skip_special_tokens=True)}")
        print("=====================================")
        examples.append({
            "task": task,
            "teacher_prompt_ids": teacher_ids,
            "student_prompt_ids": student_ids,
            "answer_ids": answer_ids,
        })
    return examples


# Fine-tune student model
def train_student(model, tokenizer, dataset, num_train_epochs=None):
    if num_train_epochs is None:
        num_train_epochs = training_args["num_train_epochs"]
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=training_args["learning_rate"])
    pad = tokenizer.pad_token_id

    for epoch in range(num_train_epochs):
        for example in dataset:
            model.train()  # student dropout on; the teacher pass turns it off
            kl_loss, nll = batch_terms(model, [example], pad,
                                       TEACHER_TEMPERATURE, device=device)
            total_loss = nll + kl_loss * 0.5  # Weighted combination
            total_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            print(f"Epoch: {epoch}, Loss: {total_loss.item()}")

        if epoch % 100 == 0:
            inspect(model, tokenizer, dataset[0], epoch)
            report(model, tokenizer, dataset, epoch)


def inspect(model, tokenizer, example, epoch):
    """Show one example and the argmax tokens at the answer positions."""
    decode = tokenizer.decode
    print(f"Prompt: {decode(example['teacher_prompt_ids'])}")
    print(f"Student Prompt: {decode(example['student_prompt_ids'])}")
    print(f"Response: {decode(example['answer_ids'])}")
    was_training = model.training
    model.eval()
    for name, key in (("Teacher", "teacher_prompt_ids"),
                      ("Student", "student_prompt_ids")):
        ids, mask = pad_batch([example[key] + example["answer_ids"]],
                              tokenizer.pad_token_id, device=device)
        if name == "Teacher":
            with as_teacher(model):
                logits = model(input_ids=ids, attention_mask=mask).logits[0]
        else:
            with torch.no_grad():
                logits = model(input_ids=ids, attention_mask=mask).logits[0]
        best = answer_logits(logits, len(example[key]),
                             len(example["answer_ids"])).argmax(dim=-1)[:30]
        print(f"Epoch: {epoch}, {name} input ids: {ids[0].tolist()}")
        print(f"Epoch: {epoch}, {name} argmax ids: {best.tolist()}")
        print(f"Epoch: {epoch}, {name} Output: {decode(best.tolist())}")
    model.train(was_training)


def report(model, tokenizer, dataset, epoch):
    """Print the average teacher-to-student sequence KL, dropout off."""
    pad = tokenizer.pad_token_id
    free = evaluate_kl(model, dataset, pad, TEACHER_TEMPERATURE, device=device)
    control = evaluate_kl(model, dataset, pad, TEACHER_TEMPERATURE,
                          student_key="teacher_prompt_ids", device=device)
    # one fixed system context, so I(Y;C|X) = 0 and all of the KL is error
    print(f"Epoch: {epoch}, context-free student KL (nats/answer): {free} "
          "[floor 0]")
    print(f"Epoch: {epoch}, CONTROL, system prompt visible to the student: {control}")


def main():
    print(f"Using device: {device}")
    print("Exact fixtures:")
    benchmark.run()

    model, tokenizer = load_model()
    dataset = create_training_examples(model, tokenizer)

    print("Training dataset:")
    for row in dataset:
        print(row)

    print("Starting training...")
    train_student(model, tokenizer, dataset)
    report(model, tokenizer, dataset, "final")

    # Test student model without the system prompt
    task = "Explain what is recursion in programming?"
    model.eval()
    print("\nTest Response from Student (context-free):")
    print(generate_response(model, tokenizer, student_prompt(task)))
    print("\nCONTROL Response from Student (system prompt visible):")
    print(generate_response(model, tokenizer, teacher_prompt(task)))


if __name__ == "__main__":
    main()
