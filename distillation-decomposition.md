# Context distillation: what can be learned from the visible input

The identities below are standard information theory (the decomposition of a
cross-entropy around a conditional mixture, and the chain rule). Their use as a
benchmark and measurement protocol for this repository is specific to it. The
text and code are unreviewed. No language-model result is reported here.

## Decomposition

Fix one student checkpoint. $X$ is its visible input, $C$ the context the
teacher also sees, $Y$ the whole answer, all discrete, with joint law
$p(x,c)\thinspace p_T(y\mid x,c)$. Here $p_T$ is the teacher law, $q$ the
student law, $I_T$ the conditional mutual information under the joint law, and
logarithms are natural. Set

$$
\bar p_T(y\mid x)=\sum_c p(c\mid x)\thinspace p_T(y\mid x,c).
$$

Then for every student $q(y\mid x)$

$$
\mathbb E_{X,C}\thinspace\mathrm{KL}\big(p_T(\cdot\mid X,C)\thinspace\Vert\thinspace q(\cdot\mid X)\big)
= I_T(Y;C\mid X) +
\mathbb E_X\thinspace\mathrm{KL}\big(\bar p_T(\cdot\mid X)\thinspace\Vert\thinspace q(\cdot\mid X)\big).
$$

Proof. Write

$$
\log\frac{p_T(y\mid x,c)}{q(y\mid x)}
=\log\frac{p_T(y\mid x,c)}{\bar p_T(y\mid x)} +
\log\frac{\bar p_T(y\mid x)}{q(y\mid x)}
$$

and average over $p(x,c)\thinspace p_T(y\mid x,c)$. The first average is
$I_T(Y;C\mid X)$. The second integrand does not depend on $c$, so summing over
$c$ replaces $p(c\mid x)\thinspace p_T(y\mid x,c)$ by $\bar p_T(y\mid x)$.

The second term is non-negative and vanishes exactly when $q=\bar p_T$ on the
inputs that occur. So $I_T(Y;C\mid X)$ is the smallest expected KL an
unrestricted student can reach with this input. It is a statement about one
fixed student; giving each context its own checkpoint $q_c$ changes the input
of the problem.

## Answers as token sequences

Let $Y=(Y_1,Y_2,\dots)$, ended by an end-of-sequence token, the start of a new
task or a length limit, with nothing counted after the end. The chain rule gives

$$
I_T(Y;C\mid X)=\sum_t I_T(Y_t;C\mid X,Y_{\lt t}).
$$

At step $t$ the mixture that matches the joint law uses the posterior of the
context given the prefix, $p(c\mid x,y_{\lt t})$. Using $p(c\mid x)$ at every
step can give a wrong number; `tests/test_information.py` has a
two-token example.

The sequence KL equals the expected sum of per-token KLs along prefixes
sampled from the teacher law itself. The training script therefore defines
$p_T$ as the softmax of teacher logits divided by `TEACHER_TEMPERATURE`,
samples answers from that law (no top-k or top-p cut), and uses the same
temperature in the KL. The student is evaluated and sampled at temperature 1,
so `TEACHER_TEMPERATURE` is 1 as well: any other value adds a KL that has
nothing to do with the context.

## Three fixtures

`python3 benchmark.py` (standard library only) computes the floor and trains a
table of logits.

| fixture | visible input | floor (nats) | best student |
|---|---|---|---|
| fixed context | question | 0 | the teacher answer |
| ambiguous context: two equiprobable contexts, opposite answers | question | log 2 | (1/2, 1/2) |
| identified context | question and a key $Z$ naming the answer law | 0 | follows the key |

Expected KL above the floor is optimisation error. A positive floor means the
input cannot identify the answer. The key helps only if it is present at
deployment.

`trainSelf.py` uses a single fixed system prompt, so its floor is 0 and the
whole measured context-free KL is error. This covers storing a fixed
instruction in weights; whether a given adapter and optimiser achieve it is an
empirical question. The KL that answers it is the one on tasks that are never
trained on (`UNSEEN_TASKS` in `tasks.py`): on the training tasks it can approach
0 by memorising the sampled answers.

## Token alignment

With prompt length $P$ (BOS included, right padding) and an answer of $A$
tokens at positions $P,\dots,P+A-1$, the logits that predict the answer are
those at positions $P-1,\dots,P+A-2$. Teacher and student have different
prompt lengths $P_T$ and $P_S$ and the same answer ids.

| requirement | where |
|---|---|
| only newly generated ids are kept as the answer | `distill.generate_answer_ids` |
| student input is its own prompt ids followed by the answer ids | `distill.batch_terms` |
| KL and supervised loss run over answer positions only, so padding adds nothing | `distill.distillation_terms` |
| teacher = the shared network with adapters and dropout off | `distill.as_teacher` |
| context-free evaluation; context-present run labelled CONTROL | `trainSelf.report`, `trainSelf.main` |
| progress is read on tasks that are never trained on | `tasks.py`, `trainSelf.report` |

`get_peft_model` adds the adapters to the base model in place. Calling the
original model object therefore runs the adapters too, which is why the teacher
is obtained only through `disable_adapter`.

The guarantee on leakage concerns the inputs: no privileged token is copied
into the student prompt or appended as part of the answer. A teacher may still
choose to quote its instructions inside a sampled answer; that text is part of
$Y$ and is left as sampled.

## Running the checks

```
python3 -m pip install torch transformers peft pytest
python3 -m pytest tests
```

The tests use a mock tokenizer and model, and a tiny randomly initialised Llama
built in memory. They need no GPU and no download.
