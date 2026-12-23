"""Distil a privileged system prompt into LoRA adapters.

The teacher sees SYSTEM_PROMPT and the task; the student sees the task only.
Both score the same generated answer token ids. Progress is measured on tasks
that are never trained on: the KL there, and how often the student shows the
behaviour that only the hidden prompt asks for. See
distillation-decomposition.md for the quantity being measured.
"""
import random
import re

import torch

import benchmark
from distill import (answer_logits, as_teacher, batch_terms, encode_prompt,
                     evaluate_kl, generate_answer_ids, pad_batch)
from tasks import TRAIN_TASKS, UNSEEN_TASKS

# Add device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_name = "meta-llama/Llama-2-7b-hf"

# The hidden prompt. Its effect must be easy to see in an answer and absent
# without it, or nobody can tell whether the student learned it. The two worked
# examples are there because model_name is a base model, not a chat model.
SYSTEM_PROMPT = """Pierre Menard answers every task in Spanish, in one or two sentences, and signs each answer.

Task: What is friction?

Answer: El rozamiento es la fuerza que se opone al deslizamiento entre dos superficies en contacto. -- Pierre Menard

Task: How do I cut an onion?

Answer: Córtala por la mitad, de la raíz a la punta, apóyala sobre la cara plana y corta hacia la raíz, que mantiene unidas las capas. -- Pierre Menard"""

SPANISH = set("el la los las de del que es un una en se por con para y".split())
ENGLISH = set("the of is are to in and that it with for an".split())


def in_spanish(text):
    words = re.findall(r"\w+", text.lower())
    return sum(w in SPANISH for w in words) > sum(w in ENGLISH for w in words)


def signed(text):
    return "Menard" in text


# What the hidden prompt makes visible. Change it together with SYSTEM_PROMPT.
BEHAVIOUR = {"in Spanish": in_spanish, "signed": signed}

# Training is refused unless, on unseen tasks, the teacher shows some behaviour
# at least this much more often than the untrained student (0 = never refuse).
MIN_GAP = 0.5

# The teacher law is softmax(teacher logits / TEACHER_TEMPERATURE); answers are
# sampled from that same law. The student is always run at temperature 1, so
# any other value adds a KL that has nothing to do with the hidden prompt.
TEACHER_TEMPERATURE = 1.0

SAMPLES_PER_TASK = 2
MAX_PROMPT_TOKENS = 512
MAX_ANSWER_TOKENS = 128

# Training configuration
training_args = {
    "learning_rate": 1e-4,
    "num_train_epochs": 20,
    "report_every": 4,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 4,
}

NEXT_TASK = "\n\nTask:"


def student_prompt(task):
    return f"{NEXT_TASK} {task}\n\nAnswer:"


def teacher_prompt(task):
    return SYSTEM_PROMPT + student_prompt(task)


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


def encode(tokenizer, prompt):
    """Prompt ids; refuses a prompt that was cut, since the task comes last."""
    ids = encode_prompt(tokenizer, prompt, MAX_PROMPT_TOKENS)
    if len(ids) >= MAX_PROMPT_TOKENS:
        raise ValueError(f"prompt reaches MAX_PROMPT_TOKENS = {MAX_PROMPT_TOKENS}")
    return ids


def sample_answer(model, tokenizer, prompt_ids, temperature=1.0):
    """New token ids, up to and including the start of a new task.

    A base model does not stop after its answer: it goes on to write the next
    task. Whether to stop depends only on the tokens so far, so the KL is still
    the one between teacher and student, both stopped at that point.
    """
    ids = generate_answer_ids(
        model, prompt_ids, MAX_ANSWER_TOKENS, temperature=temperature,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id, device=device)
    for n in range(1, len(ids) + 1):
        if NEXT_TASK in tokenizer.decode(ids[:n]):
            return ids[:n]
    return ids


def answer_text(tokenizer, answer_ids):
    text = tokenizer.decode(answer_ids, skip_special_tokens=True)
    return text.split(NEXT_TASK)[0].strip()


def generate_response(model, tokenizer, prompt, temperature=1.0):
    """Sample one answer and return its text, without the prompt."""
    ids = sample_answer(model, tokenizer, encode(tokenizer, prompt), temperature)
    return answer_text(tokenizer, ids)


def create_examples(model, tokenizer, tasks, samples=1):
    """Teacher answers to each task: adapters off, hidden prompt visible."""
    examples = []
    for task in tasks:
        teacher_ids = encode(tokenizer, teacher_prompt(task))
        student_ids = encode(tokenizer, student_prompt(task))
        for _ in range(samples):
            with model.disable_adapter():
                answer_ids = sample_answer(model, tokenizer, teacher_ids,
                                           TEACHER_TEMPERATURE)
            examples.append({
                "task": task,
                "teacher_prompt_ids": teacher_ids,
                "student_prompt_ids": student_ids,
                "answer_ids": answer_ids,
            })
    return examples


def count_behaviour(answers):
    return {name: sum(map(shows, answers)) for name, shows in BEHAVIOUR.items()}


def show_counts(counts, total):
    return ", ".join(f"{name} {n}/{total}" for name, n in counts.items())


def show_answers(label, tasks, answers):
    """Print how many answers show each behaviour, and the first two texts."""
    counts = count_behaviour(answers)
    print(f"{label}: {show_counts(counts, len(answers))}")
    for task, answer in list(zip(tasks, answers))[:2]:
        print(f"    {task} -> {answer[:200]!r}")
    return counts


def require_visible(teacher, student, total):
    """Stop before training if the hidden prompt changes too little to see."""
    if max(teacher[name] - student[name] for name in BEHAVIOUR) < MIN_GAP * total:
        raise SystemExit(
            f"The hidden prompt has too little visible effect on {model_name}.\n"
            f"With the prompt:    {show_counts(teacher, total)}\n"
            f"Without the prompt: {show_counts(student, total)}\n"
            "Not training: change SYSTEM_PROMPT and BEHAVIOUR, or lower MIN_GAP.")


# Fine-tune student model
def train_student(model, tokenizer, trained, unseen, num_train_epochs=None):
    """Train on `trained` only; `unseen` is used for the reports."""
    if num_train_epochs is None:
        num_train_epochs = training_args["num_train_epochs"]
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=training_args["learning_rate"])
    pad = tokenizer.pad_token_id
    order = list(trained)

    for epoch in range(1, num_train_epochs + 1):
        random.shuffle(order)
        losses = []
        for example in order:
            model.train()  # student dropout on; the teacher pass turns it off
            kl_loss, nll = batch_terms(model, [example], pad,
                                       TEACHER_TEMPERATURE, device=device)
            total_loss = nll + kl_loss * 0.5  # Weighted combination
            total_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            losses.append(total_loss.item())
        print(f"Epoch: {epoch}, mean loss: {sum(losses) / len(losses):.3f}")

        if epoch % training_args["report_every"] == 0 and epoch < num_train_epochs:
            report(model, tokenizer, trained, unseen, epoch)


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


def report(model, tokenizer, trained, unseen, epoch):
    """Print KL and behaviour, dropout off; return the behaviour counts.

    Read the unseen column. On trained tasks the KL can go to 0 by memorising
    the sampled answers.
    """
    def kl(rows, **kwargs):
        return evaluate_kl(model, rows, tokenizer.pad_token_id,
                           TEACHER_TEMPERATURE, device=device, **kwargs)

    some = trained[::max(1, len(trained) // len(unseen))]
    # one fixed system context, so I(Y;C|X) = 0 and all of the KL is error
    print(f"Epoch: {epoch}, context-free student KL (nats/answer) [floor 0]: "
          f"unseen tasks {kl(unseen):.2f}, trained tasks {kl(some):.2f}")
    print(f"Epoch: {epoch}, CONTROL, system prompt visible to the student: "
          f"unseen tasks {kl(unseen, student_key='teacher_prompt_ids'):.2f}")
    tasks = [e["task"] for e in unseen]
    answers = [generate_response(model, tokenizer, student_prompt(t)) for t in tasks]
    return show_answers(f"Epoch: {epoch}, context-free answers to unseen tasks",
                        tasks, answers)


def main():
    random.seed(0)
    torch.manual_seed(0)
    print(f"Using device: {device}")
    print("Exact fixtures:")
    benchmark.run()

    model, tokenizer = load_model()
    trained = create_examples(model, tokenizer, TRAIN_TASKS, SAMPLES_PER_TASK)
    unseen = create_examples(model, tokenizer, UNSEEN_TASKS)
    print(f"{len(trained)} answers to train on, {len(unseen)} to unseen tasks")
    inspect(model, tokenizer, trained[0], 0)

    goal = show_answers("Teacher answers to unseen tasks", UNSEEN_TASKS,
                        [answer_text(tokenizer, e["answer_ids"]) for e in unseen])
    start = report(model, tokenizer, trained, unseen, 0)
    require_visible(goal, start, len(unseen))

    print("Starting training...")
    train_student(model, tokenizer, trained, unseen)
    report(model, tokenizer, trained, unseen, "final")
    print(f"Teacher, for comparison: {show_counts(goal, len(unseen))}")

    # Test student model without the system prompt
    task = UNSEEN_TASKS[0]
    model.eval()
    print(f"\nTask: {task}")
    print("Test Response from Student (context-free):")
    print(generate_response(model, tokenizer, student_prompt(task)))
    print("\nCONTROL Response from Student (system prompt visible):")
    print(generate_response(model, tokenizer, teacher_prompt(task)))


if __name__ == "__main__":
    main()
