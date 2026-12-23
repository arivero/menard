# README.md

- For the Clojure NatLang parser, see [menard](https://github.com/ekoontz/menard).
- For the Clojure HTMC learning algorithm, see [pierre-menard](https://github.com/hraberg/pierre-menard).
- For the OCR manager, see [Menard](https://github.com/s-k2/Menard).

If you know of any other repositories or libraries named Menard, please feel free to send a pull request.

## Context distillation

[distillation-decomposition.md](distillation-decomposition.md) splits the expected teacher-to-student KL into an information floor $I_T(Y;C\mid X)$ plus optimisation error. The identity is standard; the three fixtures (`benchmark.py`) and the leak-free measurement in `trainSelf.py` are specific to this repository; all of it is unreviewed, and no language-model result is claimed.

## Previous work

- https://arxiv.org/abs/2408.03314 contains the now famous promise "However, in the future, we envision that the outputs of applying additional test-time compute can be distilled back into the base LLM, enabling an iterative self-improvement loop that operates on open-ended natural language." 
- It is surely a reference to same author "Learning by Distilling Context" https://arxiv.org/abs/2209.15189
- https://arxiv.org/abs/2412.14964 is an experiment to inject the RAG context into the model. It gets to memorize it, but the augmented model does not work better than base plus RAG extraction.
- Prompt injection works well for characters. Sort of Persona Injection, via the prompt. See https://arxiv.org/abs/2206.11349
- It also works for small operations of in-context editing. https://arxiv.org/abs/2406.11194

- https://arxiv.org/abs/2210.01351 Less is More: Task-aware Layer-wise Distillation for Language Model Compression

Closer to what this repository does, and also earlier than its first commit (January 2025):

- https://arxiv.org/abs/2409.13697 Prompt Baking (September 2024) is the closest: the model is its own teacher, the student is a LoRA, the loss is the KL on the logits. It bakes instructions, personas and news.
- https://arxiv.org/abs/2112.00861 is where "context distillation" gets its name (section 2.1): the same KL, to do without a fixed prompt of about 4600 words.
- https://arxiv.org/abs/2306.09306 uses the same KL for facts. Only the teacher sees the definition of the entity.
- https://arxiv.org/abs/2210.03162 also uses the same KL, but the student is a trained soft prompt, not new weights.
- Others use no KL. They sample answers with the prompt, drop the prompt and fine-tune: "principle engraving" in https://arxiv.org/abs/2305.03047, "safety context distillation" in the Llama 2 paper, https://arxiv.org/abs/2307.09288, and https://arxiv.org/abs/2412.16339 for the OpenAI o-series.
- https://arxiv.org/abs/1511.03643 is the general case: a teacher with information that the student never gets.

## Later work

- https://arxiv.org/abs/2602.12275 distils system prompts too, but the student trains on its own samples.
- The information floor also appears as Theorem 1 of https://arxiv.org/abs/2604.03128 and Proposition 1 of https://arxiv.org/abs/2609.37915. In reinforcement learning the same effect has been called the "imitation gap" since 2020, https://arxiv.org/abs/2007.12173.
- The second version of https://arxiv.org/abs/2412.14964 (August 2025) claims that it can surpass RAG.




## Menard and Large Language Models (LLMs)

Pierre Menard aimed to recreate "Don Quixote" word-for-word.