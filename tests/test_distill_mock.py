"""Token-level fixtures with a mock tokenizer and model: CPU only, no download."""
import math
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

import trainSelf  # noqa: E402
from distill import (answer_logits, batch_terms, distillation_terms,  # noqa: E402
                     generate_answer_ids, pad_batch)

PAD, BOS, EOS, VOCAB = 0, 1, 2, 300


class Tokenizer:
    """One token per character, BOS first."""
    pad_token_id, eos_token_id = PAD, EOS

    def __call__(self, text, truncation=True, max_length=512):
        return {"input_ids": ([BOS] + [3 + ord(ch) for ch in text])[:max_length]}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i - 3) for i in ids if i >= 3)


class Model(torch.nn.Module):
    """Logits depend on the whole visible prefix; the adapter is one matrix."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.base = torch.randn(VOCAB, VOCAB, generator=g)
        self.adapter = torch.nn.Parameter(torch.zeros(VOCAB, VOCAB))
        self.enabled = True
        self.calls = []

    @contextmanager
    def disable_adapter(self):
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = True

    def forward(self, input_ids, attention_mask):
        self.calls.append((input_ids.clone(), self.enabled, self.training))
        table = self.base + self.adapter if self.enabled else self.base
        one = torch.nn.functional.one_hot(input_ids, VOCAB).float()
        count = torch.arange(1, input_ids.shape[1] + 1).float()[:, None]
        hidden = one + one.cumsum(dim=1) / count
        return SimpleNamespace(logits=hidden @ table)

    def generate(self, input_ids, attention_mask, max_new_tokens, **kwargs):
        self.kwargs = kwargs
        self.generate_inputs = input_ids.clone()
        self.generate_adapter = self.enabled
        # like Hugging Face: prompt followed by the new tokens, then EOS
        new = torch.tensor([[103, 104, 105, EOS, PAD]])[:, :max_new_tokens]
        return torch.cat([input_ids, new], dim=1)


def example(p_t, p_s, answer):
    return {"teacher_prompt_ids": p_t, "student_prompt_ids": p_s,
            "answer_ids": answer}


def test_only_new_tokens_are_kept():
    model = Model()
    answer = generate_answer_ids(model, [BOS, 50, 51], 5, temperature=0.7,
                                 eos_token_id=EOS, pad_token_id=PAD)
    assert answer == [103, 104, 105, EOS]
    assert model.kwargs["temperature"] == 0.7
    assert (model.kwargs["top_k"], model.kwargs["top_p"]) == (0, 1.0)


def test_student_never_sees_the_privileged_prefix(monkeypatch):
    monkeypatch.setattr(trainSelf, "MAX_PROMPT_TOKENS", 4096)  # one per character
    model, tok = Model(), Tokenizer()
    tasks = trainSelf.TRAIN_TASKS[:4]
    dataset = trainSelf.create_examples(model, tok, tasks)
    assert model.generate_adapter is False
    system = tok(trainSelf.SYSTEM_PROMPT)["input_ids"][1:]
    for task, row in zip(tasks, dataset):
        assert row["answer_ids"] == [103, 104, 105, EOS]
        assert row["student_prompt_ids"] == tok(f"\n\nTask: {task}\n\nAnswer:")["input_ids"]
        assert row["teacher_prompt_ids"][1:1 + len(system)] == system
    model.calls.clear()
    batch_terms(model, dataset, PAD)
    (t_ids, t_on, t_train), (s_ids, s_on, _) = model.calls
    assert (t_on, t_train, s_on) == (False, False, True)
    for i, row in enumerate(dataset):
        seen = s_ids[i][s_ids[i] != PAD].tolist()
        assert seen == row["student_prompt_ids"] + row["answer_ids"]
        assert not contains(seen, system[:12])
        assert contains(t_ids[i].tolist(), system)


def contains(seq, part):
    return any(seq[i:i + len(part)] == part for i in range(len(seq) - len(part) + 1))


def small_run(monkeypatch, **settings):
    """trainSelf.main() on the mock model, with three tasks of each kind."""
    model = Model()
    values = {"MAX_PROMPT_TOKENS": 4096, "MIN_GAP": 0,
              "TRAIN_TASKS": trainSelf.TRAIN_TASKS[:3],
              "UNSEEN_TASKS": trainSelf.UNSEEN_TASKS[:3], **settings}
    for name, value in values.items():
        monkeypatch.setattr(trainSelf, name, value)
    monkeypatch.setattr(trainSelf, "load_model", lambda: (model, Tokenizer()))
    monkeypatch.setitem(trainSelf.training_args, "num_train_epochs", 2)
    monkeypatch.setitem(trainSelf.training_args, "report_every", 1)
    trainSelf.main()
    return model


def test_demo_prompts_are_labelled(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(trainSelf, "generate_response",
                        lambda m, t, prompt: seen.append(prompt) or "")
    small_run(monkeypatch)
    *free, control = seen
    # three reports on three unseen tasks, then the final demonstration
    assert free == [trainSelf.student_prompt(t) for t in trainSelf.UNSEEN_TASKS] * 3 \
        + [trainSelf.student_prompt(trainSelf.UNSEEN_TASKS[0])]
    assert not any("Menard" in prompt for prompt in free)
    assert trainSelf.SYSTEM_PROMPT in control
    out = capsys.readouterr().out
    assert "CONTROL, system prompt visible to the student" in out
    assert "context-free student KL" in out
    assert "Teacher answers to unseen tasks: in Spanish 0/3, signed 0/3" in out


def test_unseen_tasks_are_never_trained_on(monkeypatch):
    model = small_run(monkeypatch)
    tok = Tokenizer()
    trained = [ids for ids, enabled, training in model.calls if enabled and training]
    assert len(trained) == 2 * 3 * trainSelf.SAMPLES_PER_TASK
    for task in trainSelf.UNSEEN_TASKS:
        part = tok(task)["input_ids"][1:]
        assert not any(contains(ids[0].tolist(), part) for ids in trained)


def test_first_answer_token_is_predicted_at_prompt_length_minus_one():
    logits = torch.arange(10.0)[:, None].repeat(1, 3)
    assert answer_logits(logits, 4, 3)[:, 0].tolist() == [3.0, 4.0, 5.0]
    with pytest.raises(ValueError):
        answer_logits(logits, 9, 3)


def test_terms_against_a_direct_computation():
    g = torch.Generator().manual_seed(1)
    t = torch.randn(2, 9, 5, generator=g, dtype=torch.float64).float()
    s = torch.randn(2, 9, 5, generator=g, dtype=torch.float64).float()
    p_t, p_s, answers, temp = [5, 4], [2, 3], [[1, 4, 0], [2, 2]], 0.7
    kl, nll = distillation_terms(t, s, p_t, p_s, answers, temp)
    want_kl, want_nll = 0.0, 0.0
    for i, answer in enumerate(answers):
        for k, token in enumerate(answer):
            a = [math.exp(v / temp) for v in t[i, p_t[i] - 1 + k].tolist()]
            b = [math.exp(v) for v in s[i, p_s[i] - 1 + k].tolist()]
            p = [v / sum(a) for v in a]
            q = [v / sum(b) for v in b]
            want_kl += sum(x * math.log(x / y) for x, y in zip(p, q))
            want_nll -= math.log(q[token])
    assert kl.item() == pytest.approx(want_kl / 2, rel=1e-5)
    assert nll.item() == pytest.approx(want_nll / 5, rel=1e-5)


def test_first_answer_token_enters_the_loss():
    t = torch.zeros(1, 6, 4)
    s = torch.zeros(1, 6, 4)
    s[0, 1, 0] = 3.0  # position P_S - 1 = 1
    kl, nll = distillation_terms(t, s, [3], [2], [[1, 2]])
    assert kl.item() > 0.1
    assert nll.item() > math.log(4)


@pytest.mark.parametrize("pad_to,pad_id", [(None, PAD), (40, PAD), (40, 7), (90, 250)])
def test_padding_does_not_change_the_loss(pad_to, pad_id):
    model = Model()
    with torch.no_grad():
        model.adapter.normal_(generator=torch.Generator().manual_seed(2))
    rows = [example([1, 10, 11, 12, 13], [1, 12, 13], [20, 21, 22]),
            example([1, 10, 11, 14], [1, 14], [23])]
    kl, nll = batch_terms(model, rows, pad_id, pad_to=pad_to)
    alone = [batch_terms(model, [r], PAD) for r in rows]
    assert kl.item() == pytest.approx(sum(a[0].item() for a in alone) / 2, rel=1e-5)
    assert nll.item() == pytest.approx(
        (3 * alone[0][1].item() + alone[1][1].item()) / 4, rel=1e-5)
    (kl + nll).backward()
    assert model.adapter.grad.abs().sum() > 0


def test_logits_outside_the_answer_are_ignored():
    t, s = torch.randn(1, 8, 5), torch.randn(1, 8, 5)
    before = distillation_terms(t, s, [4], [2], [[1, 2]])
    t2, s2 = t.clone(), s.clone()
    t2[0, :3], t2[0, 5:] = 32000.0, -7.0
    s2[0, :1], s2[0, 3:] = 32000.0, -7.0
    after = distillation_terms(t2, s2, [4], [2], [[1, 2]])
    assert torch.equal(before[0], after[0]) and torch.equal(before[1], after[1])


@pytest.mark.parametrize("answers,temperature", [([], 1.0), ([[1]], 0), ([[1]], -1.0)])
def test_invalid_loss_arguments_are_rejected(answers, temperature):
    logits = torch.zeros(1, 3, 4)
    with pytest.raises(ValueError):
        distillation_terms(logits, logits, [1], [1], answers, temperature)


def test_padding_never_cuts():
    with pytest.raises(ValueError):
        pad_batch([[1, 2, 3]], PAD, length=2)
