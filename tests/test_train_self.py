"""The experiment set up in trainSelf.py: tasks, visible behaviour, stopping."""
import pytest

pytest.importorskip("torch")

import trainSelf  # noqa: E402
from tasks import TRAIN_TASKS, UNSEEN_TASKS  # noqa: E402
from test_distill_mock import Model, Tokenizer, small_run  # noqa: E402


def test_unseen_tasks_do_not_overlap_the_training_tasks():
    assert len(set(TRAIN_TASKS)) == len(TRAIN_TASKS) >= 64
    assert len(set(UNSEEN_TASKS)) == len(UNSEEN_TASKS) >= 24
    assert not set(TRAIN_TASKS) & set(UNSEEN_TASKS)
    assert not any(t in trainSelf.SYSTEM_PROMPT for t in TRAIN_TASKS + UNSEEN_TASKS)


@pytest.mark.parametrize("text,spanish,signed", [
    ("El hielo flota porque es menos denso que el agua. -- Pierre Menard", True, True),
    ("La gravedad es la fuerza que atrae a los cuerpos.", True, False),
    ("Ice floats because it is less dense than the water. -- Pierre Menard", False, True),
    ("A linked list is a chain of nodes, and each one points to the next.", False, False),
    ("", False, False),
])
def test_behaviour_is_recognised(text, spanish, signed):
    assert trainSelf.count_behaviour([text]) == {"in Spanish": spanish, "signed": signed}


def test_the_hidden_prompt_shows_the_behaviour_it_asks_for():
    answers = [part.split(trainSelf.NEXT_TASK)[0]
               for part in trainSelf.SYSTEM_PROMPT.split("\n\nAnswer:")[1:]]
    assert len(answers) == 2
    assert trainSelf.count_behaviour(answers) == {"in Spanish": 2, "signed": 2}


@pytest.mark.parametrize("text,kept", [
    ("uno -- Pierre Menard\n\nTask: What", "uno -- Pierre Menard\n\nTask:"),
    ("uno\n\ndos", "uno\n\ndos"),
])
def test_an_answer_ends_where_the_next_task_starts(monkeypatch, text, kept):
    tok = Tokenizer()
    monkeypatch.setattr(trainSelf, "generate_answer_ids",
                        lambda *a, **k: tok(text)["input_ids"][1:])
    ids = trainSelf.sample_answer(Model(), tok, [1])
    assert tok.decode(ids) == kept
    assert trainSelf.answer_text(tok, ids) == kept.replace("\n\nTask:", "")


def test_a_prompt_that_would_be_cut_is_refused(monkeypatch):
    monkeypatch.setattr(trainSelf, "MAX_PROMPT_TOKENS", 50)
    assert len(trainSelf.encode(Tokenizer(), "x" * 48)) == 49
    with pytest.raises(ValueError):
        trainSelf.encode(Tokenizer(), "x" * 49)


def test_training_is_refused_when_the_prompt_has_no_visible_effect(monkeypatch):
    # the mock model answers the same with and without the hidden prompt
    monkeypatch.setattr(trainSelf, "train_student",
                        lambda *a, **k: pytest.fail("training started"))
    with pytest.raises(SystemExit, match="too little visible effect"):
        small_run(monkeypatch, MIN_GAP=0.5)


def test_one_visible_behaviour_is_enough():
    trainSelf.require_visible({"in Spanish": 12, "signed": 0},
                              {"in Spanish": 0, "signed": 0}, 24)
    with pytest.raises(SystemExit):
        trainSelf.require_visible({"in Spanish": 11, "signed": 11},
                                  {"in Spanish": 0, "signed": 0}, 24)


def test_teacher_and_student_run_at_the_same_temperature():
    assert trainSelf.TEACHER_TEMPERATURE == 1.0
