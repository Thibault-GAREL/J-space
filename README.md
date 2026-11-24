# 💭 J-space

![Topic](https://img.shields.io/badge/topic-interpretability-F97316.svg)
![Type](https://img.shields.io/badge/type-learning%20notes-8B5CF6.svg)

![License](https://img.shields.io/badge/license-MIT-green.svg)
![Contributions](https://img.shields.io/badge/contributions-welcome-orange.svg)

<p align="center">
  <img src="asset/J-space-logo.webp" alt="j-space logo, a head holding a small network of concepts" width="50%">
</p>

---

## 📝 Project Description

A language model thinks things it never writes. In July 2026, Anthropic showed that these **unspoken thoughts** can be read, as a few dozen words sitting in the middle layers (the **J-space**), decoded by a tool called the **J-lens**.

These are my **learning notes** on it, built from the questions I asked until I could explain it in my own words. A sequel may try it on **Qwen 3.5**, the model I run locally with Ollama.

---

## 🗺️ How it works

![The residual stream, the J-space band in the middle layers, and the J-lens that reads it](asset/architecture.svg)

The left column is the model, one shared stream that every layer reads and adds to. The yellow band is where the unspoken concepts live, and the right column is the J-lens that turns them into words. The numbers match the sections below.

---

## 1️⃣ The residual stream

**Every layer reads the same stream and adds to it, nothing is ever overwritten.**

```python
# one transformer block, applied to every token, layer after layer
x = x + attention(norm(x))   # mixes information between tokens
x = x + mlp(norm(x))         # transforms each token on its own
```

> **It is the model's shared notepad.** Anything a layer wants a later layer to know has to be written there, which is exactly why it is the place to look for thoughts.

<details>
<summary>📏 <b>What one vector of the stream carries</b></summary>

One vector per token, a few thousand numbers wide (4 096 on a typical 7B model). The words of the prompt, the grammar, the facts and the concepts being juggled are all superposed in those same numbers, which is why reading it directly gives noise and a lens is needed.

</details>

---

## 2️⃣ Where it lives

**Not a place in the network, a set of directions in the residual stream, and they only carry meaning in the middle band.**

| Layers | What the J-lens reads there |
|---|---|
| First third | noise, the model is still parsing tokens and syntax |
| Middle band | coherent concepts, this is the J-space |
| Last layers | the exact next word, the concepts fade out |

Attention heads and MLPs both read and write these directions, about a hundred times more than ordinary ones in some parts of the network.

<details>
<summary>🧭 <b>Why "space" is a slightly misleading word</b></summary>

The J-lens gives one direction per word of the vocabulary. The J-space is every activation you can build as a **sparse, positive mix** of those directions, with at most about 25 active at once. So it is not a fixed room or a clean subspace, and it accounts for less than a tenth of the total activity at any layer.

The paper measures it on **Claude Sonnet 4.5**, and confirms the key results on Haiku 4.5 and Opus 4.5.

</details>

---

## 3️⃣ The J-lens

**Two steps. Give every word a direction once, then on any prompt just look which directions light up.**

![The J-lens in two steps, a dictionary of word directions built once from generic prompts, then a new prompt read against it](asset/j-lens.svg)

> **If `deception` lights up, the model has it in mind without saying it.** The concept is ready to be put into words, now or a few tokens later.

<details>
<summary>🧩 <b>How I first said it, and the two steps I mixed up</b></summary>

My first sentence went like this. Take the residual stream while the model generates text normally. The first layers hold little, the middle ones are the J-space, and the last ones are too close to the next token. Make a small change in the activations and try to map each word (role, deception, fake). Ask for a play, and if a shift shows up in the middle band, the model is thinking that word without saying it.

**Right overall, but two steps were merged into one.** The small changes only belong to step 1, done once on a large generic corpus to give every word its direction. On a new prompt like the play, nothing is changed anymore, you only look at what is already there. Even my earlier idea of pushing a neutral embedding through the whole transformer was step 1 in disguise, the generic prompts are the neutral input.

</details>

<details>
<summary>📐 <b>The two steps, in maths</b></summary>

```
step 1   J_l   = E[ ∂h_final,t' / ∂h_l,t ]          averaged over ~1000 generic prompts, t' ≥ t
         word directions = rows of W_U · J_l         one per word of the vocabulary

step 2   words = softmax( W_U · norm(J_l · h_l) )   two matrix products, no forward pass
```

A derivative is exactly a "small change", which is why step 1 needs backward passes and step 2 needs none. `J_l` is the end of the network folded into one matrix, and `t' ≥ t` is why a word can sit in the J-space a few tokens before it is said.

</details>

<details>
<summary>🔍 <b>Comparison with the logit lens</b></summary>

| Lens | What it computes | Trained? | Catch |
|---|---|---|---|
| Logit lens | `W_U · norm(h_l)` | no | pretends every layer already speaks in words (`J = I`), so the middle layers read as noise |
| Tuned lens | a translator learned per layer | yes | trained to match the output, so it is correlational and skips ahead to the final answer |
| J-lens | `W_U · norm(J_l · h_l)` | no, only derivatives | reads what actually drives the output, but only concepts that fit in one token |

</details>

---

## 4️⃣ What it reads

**A few dozen words at a time, and some of them the model never says.**

| Situation | Read in the J-space | What happens |
|---|---|---|
| A blackmail test scenario | `fake`, `fictional` | it does not blackmail. Remove them and it sometimes does |
| Roleplaying another character | `fictional`, `disclaimer` | they light up at the start of each turn |
| "Think of a sport", then swap | `soccer` → `rugby` | it reports it was thinking of rugby |
| "How many legs", then swap | `spider` → `ant` | the answer goes from 8 to 6 |

The swaps are the proof that it is causal, change the word inside and the answer follows.

<details>
<summary>🔇 <b>What breaks when you remove it</b></summary>

Without its J-space, Claude still writes fluently, classifies sentiment, answers multiple-choice questions and pulls facts out of a passage. But **multi-step reasoning drops to near zero**, and summaries or rhyming poems fall below a much smaller intact model.

The selectivity shows best on one example. Swap "Spanish" for "French" in the J-space while it reads a Spanish passage. Asked for the language, it says French. Asked for a famous author, it moves from García Márquez to Victor Hugo. Asked to just continue the passage, it keeps writing fluent Spanish, because that task never needed the workspace.

</details>

<details>
<summary>🎓 <b>What post-training adds</b></summary>

The J-space already exists in the pretrained model. Post-training gives it a point of view, so words like `WARNING` and `dangerous` appear while the model is still reading the user's message, before it answers anything.

</details>

<details>
<summary>⚠️ <b>The limits</b></summary>

The lens only sees concepts that fit in **a single token**, and the J-space is under a tenth of the activity, so it is a flashlight on part of the computation, not the whole of it. The name comes from the Global Workspace Theory of consciousness, but the authors take no position on consciousness, and a transformer broadcasts within one forward pass with none of the brain's recurrent loops.

</details>

---

## 🦙 And on my own Qwen?

**Reading, yes. Hidden instructions, only while the model runs.**

| Goal | Possible? | How |
|---|---|---|
| Read what it thinks | yes | fit `J_l` on its own weights with the open-source [jacobian-lens](https://github.com/anthropics/jacobian-lens) |
| Push a thought in | yes, at inference | add a J-lens vector to the residual stream, like the soccer → rugby swap |
| Hide a lasting instruction | no | the J-space is rebuilt at every token, so a lasting change means fine-tuning |

<details>
<summary>🔧 <b>Why Ollama alone is not enough</b></summary>

Ollama serves a quantized GGUF through llama.cpp. It gives tokens, not residual streams, and it has no backward pass. Fitting `J_l` needs the Hugging Face weights in PyTorch, hooks on the residual stream and one backward pass per prompt. Lenses already fitted for dozens of open models are on [Hugging Face](https://huggingface.co/neuronpedia/jacobian-lens), and an interactive demo runs on [Neuronpedia](https://www.neuronpedia.org/jlens).

</details>

---

<details>
<summary>📚 <b>My other learning notes</b></summary>

- [llm-harness](https://github.com/Thibault-GAREL/LLM_harness) (the agent loop that runs a trained model)
- [transformer-alternatives](https://github.com/Thibault-GAREL/Transformer_alternative) (what tries to replace attention once the KV cache stops fitting)

</details>

---

## 📖 Inspiration / Sources

These are notes on someone else's research, so here is where everything comes from:

- [A global workspace in language models](https://www.anthropic.com/research/global-workspace) (Anthropic, the blog post)
- [Verbalizable Representations Form a Global Workspace in Language Models](https://transformer-circuits.pub/2026/workspace/index.html) (Gurnee, Sofroniew et al., the paper)
- [jacobian-lens](https://github.com/anthropics/jacobian-lens) (the open-source implementation)
- [J-lens demo](https://www.neuronpedia.org/jlens) (Neuronpedia, try it on open models in the browser)
- [J-Space: Yet Another LLM Mind Reader?](https://huggingface.co/blog/dlouapre/j-space) (David Louapre, a critical walkthrough and a replication on Gemma 3)

Notes written by me 😎, Thibault GAREL - [Github](https://github.com/Thibault-GAREL)
