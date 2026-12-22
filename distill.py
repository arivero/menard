"""Token-level context distillation without prompt leakage.

The model is any causal LM that follows the Hugging Face call signature:
model(input_ids=..., attention_mask=...).logits, model.generate(...) and, for
a PEFT student, model.disable_adapter(). Importing this module loads nothing.
"""
from contextlib import contextmanager

import torch
import torch.nn.functional as F


def encode_prompt(tokenizer, text, max_length):
    """Unpadded prompt token ids."""
    return list(tokenizer(text, truncation=True, max_length=max_length)["input_ids"])


@contextmanager
def as_teacher(model):
    """Run the shared network as the teacher: adapters off, dropout off.

    get_peft_model changes the base model in place, so calling the original
    model object still applies the adapters. This context is the only way to
    obtain teacher outputs.
    """
    was_training = model.training
    model.eval()
    try:
        with model.disable_adapter(), torch.no_grad():
            yield model
    finally:
        model.train(was_training)


def generate_answer_ids(model, prompt_ids, max_new_tokens, temperature=1.0,
                        eos_token_id=None, pad_token_id=None, device="cpu"):
    """Sample an answer and return the new token ids only.

    Sampling uses softmax(logits / temperature) with no truncation of the law,
    so that the sampled answers follow the p_T used in the KL. A first EOS, if
    any, is kept and ends the answer.
    """
    input_ids = torch.tensor([prompt_ids], device=device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            output = model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_k=0,
                top_p=1.0,
                repetition_penalty=1.0,
                pad_token_id=pad_token_id,
            )
    finally:
        model.train(was_training)
    answer = output[0, input_ids.shape[1]:].tolist()
    if eos_token_id is not None and eos_token_id in answer:
        answer = answer[:answer.index(eos_token_id) + 1]
    return answer


def pad_batch(sequences, pad_token_id, length=None, device="cpu"):
    """Right-pad id lists; return (input_ids, attention_mask)."""
    longest = max(len(s) for s in sequences)
    length = longest if length is None else length
    if length < longest:
        raise ValueError(f"padded length {length} would cut a sequence of {longest}")
    input_ids = torch.full((len(sequences), length), pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(input_ids)
    for i, s in enumerate(sequences):
        input_ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, :len(s)] = 1
    return input_ids.to(device), mask.to(device)


def answer_logits(logits, prompt_length, answer_length):
    """Rows of logits[T, V] that predict the answer: P-1 ... P+A-2.

    Position t predicts token t+1, so the first answer token, at index P, is
    predicted at index P-1.
    """
    if prompt_length < 1 or answer_length < 1:
        raise ValueError("prompt and answer must be non-empty")
    if prompt_length - 1 + answer_length > logits.shape[0]:
        raise ValueError("answer runs past the end of the logits")
    return logits[prompt_length - 1:prompt_length - 1 + answer_length]


def distillation_terms(teacher_logits, student_logits, teacher_prompt_lengths,
                       student_prompt_lengths, answers, temperature=1.0):
    """Return (kl, nll) over answer positions only.

    kl:  sum over answer tokens of KL(p_T || q), averaged over sequences. This
         is the chain-rule estimate of the sequence KL when the answers were
         sampled from p_T = softmax(teacher_logits / temperature).
    nll: mean of -log q(answer token) over all answer tokens.
    """
    if not answers:
        raise ValueError("no examples")
    if not temperature > 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    kl, nll, tokens = 0.0, 0.0, 0
    for i, answer in enumerate(answers):
        a = len(answer)
        t = answer_logits(teacher_logits[i], teacher_prompt_lengths[i], a)
        s = answer_logits(student_logits[i], student_prompt_lengths[i], a)
        log_q = F.log_softmax(s.float(), dim=-1)
        log_p = F.log_softmax(t.to(log_q.device).float() / temperature, dim=-1)
        kl = kl + (log_p.exp() * (log_p - log_q)).sum()
        ids = torch.tensor(answer, dtype=torch.long, device=log_q.device)
        nll = nll - log_q.gather(-1, ids[:, None]).sum()
        tokens += a
    return kl / len(answers), nll / tokens


def batch_terms(model, examples, pad_token_id, temperature=1.0,
                student_key="student_prompt_ids", pad_to=None, device="cpu"):
    """(kl, nll) for examples holding prompt ids and one shared answer.

    Each example is a dict with teacher_prompt_ids, student_prompt_ids and
    answer_ids. student_key="teacher_prompt_ids" gives the context-present
    control. The student runs in the model's current train/eval mode.
    """
    answers = [e["answer_ids"] for e in examples]
    teacher_ids, teacher_mask = pad_batch(
        [e["teacher_prompt_ids"] + e["answer_ids"] for e in examples],
        pad_token_id, pad_to, device)
    student_ids, student_mask = pad_batch(
        [e[student_key] + e["answer_ids"] for e in examples],
        pad_token_id, pad_to, device)
    with as_teacher(model):
        teacher_logits = model(input_ids=teacher_ids,
                               attention_mask=teacher_mask).logits
    student_logits = model(input_ids=student_ids,
                           attention_mask=student_mask).logits
    return distillation_terms(
        teacher_logits, student_logits,
        [len(e["teacher_prompt_ids"]) for e in examples],
        [len(e[student_key]) for e in examples],
        answers, temperature)


def evaluate_kl(model, examples, pad_token_id, temperature=1.0,
                student_key="student_prompt_ids", device="cpu"):
    """Average sequence KL with dropout off."""
    if not examples:
        raise ValueError("no examples")
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            total = 0.0
            for e in examples:
                kl, _ = batch_terms(model, [e], pad_token_id, temperature,
                                    student_key, device=device)
                total += kl.item()
    finally:
        model.train(was_training)
    return total / len(examples)
