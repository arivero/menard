"""The same guarantees on real Transformers and PEFT classes.

A randomly initialised four-token-wide Llama is built in memory: CPU, no
download. Skipped when transformers or peft are missing.
"""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from distill import as_teacher, batch_terms, generate_answer_ids  # noqa: E402


@pytest.fixture
def model():
    torch.manual_seed(0)
    base = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=64, pad_token_id=0, bos_token_id=1,
        eos_token_id=2))
    return peft.get_peft_model(base, peft.LoraConfig(
        r=2, lora_alpha=8, target_modules=["q_proj", "v_proj"],
        lora_dropout=0.5, task_type=peft.TaskType.CAUSAL_LM))


ROW = {"teacher_prompt_ids": [1, 5, 6, 7, 8], "student_prompt_ids": [1, 7, 8],
       "answer_ids": [9, 10, 11]}


def teacher_logits(model):
    ids = torch.tensor([ROW["teacher_prompt_ids"] + ROW["answer_ids"]])
    with as_teacher(model):
        return model(input_ids=ids).logits


def test_teacher_is_invariant_while_the_student_changes(model):
    model.train()
    before = teacher_logits(model)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.05)
    ids = torch.tensor([ROW["teacher_prompt_ids"] + ROW["answer_ids"]])
    for _ in range(5):
        kl, nll = batch_terms(model, [ROW], 0)
        (kl + nll).backward()
        optimizer.step()
        optimizer.zero_grad()
    assert model.training
    assert torch.equal(before, teacher_logits(model))
    model.eval()
    with torch.no_grad():
        assert not torch.allclose(before, model(input_ids=ids).logits)


def test_generation_returns_new_ids_from_the_stated_law(model):
    prompt = [1, 5, 6, 7]
    model.eval()
    torch.manual_seed(3)
    answer = generate_answer_ids(model, prompt, 6, temperature=0.7,
                                 eos_token_id=2, pad_token_id=0)
    assert 1 <= len(answer) <= 6
    torch.manual_seed(3)
    full = model.generate(input_ids=torch.tensor([prompt]), do_sample=True,
                          temperature=0.7, top_k=0, top_p=1.0, max_new_tokens=6,
                          pad_token_id=0, output_scores=True, output_logits=True,
                          return_dict_in_generate=True)
    assert full.sequences[0, len(prompt):].tolist()[:len(answer)] == answer
    for score, logit in zip(full.scores, full.logits):
        assert torch.allclose(score, logit / 0.7)


def test_right_padding_leaves_the_loss_unchanged(model):
    model.eval()
    kl, nll = batch_terms(model, [ROW], 0)
    kl_pad, nll_pad = batch_terms(model, [ROW], 17, pad_to=30)
    assert kl.item() == pytest.approx(kl_pad.item(), abs=1e-5)
    assert nll.item() == pytest.approx(nll_pad.item(), abs=1e-5)
