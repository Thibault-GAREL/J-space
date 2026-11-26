# 💭 J-space

![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/Pytorch-2.11-red.svg)
![Transformers](https://img.shields.io/badge/transformers-5.20-yellow.svg)
![Kaggle](https://img.shields.io/badge/Kaggle-T4%20x2-20BEFF.svg)
![Topic](https://img.shields.io/badge/topic-interpretability-F97316.svg)

![License](https://img.shields.io/badge/license-MIT-green.svg)
![Contributions](https://img.shields.io/badge/contributions-welcome-orange.svg)

<p align="center">
  <img src="asset/J-space-logo.webp" alt="j-space logo, a head holding a small network of concepts" width="50%">
</p>

---

## 📝 Project Description

A language model thinks things it never writes. In July 2026, Anthropic showed that these **unspoken thoughts** can be read, as a few dozen words sitting in the middle layers (the **J-space**), decoded by a tool called the **J-lens**.

This project first **explains the idea** in my own words, built from the questions I asked until I could say it simply. Then it **fits a J-lens on Qwen3.5-4B** with Kaggle's two free T4 and reads what the model has in mind when asked to write a play. The fitted lens is on [Hugging Face](https://huggingface.co/Thibault-GAREL/qwen3.5-4b-jacobian-lens).

---

## Example Outputs

| Layer | J-lens (mine) | Logit lens |
|---|---|---|
| 11 | `talk`, `dialogue`, `talking`, `conversation` | `足`, `停`, `对话`, `dialogue` |
| 14 | `dialogue`, `conversation`, `whispered`, `talking` | `met`, `快`, `ă`, `短` |
| 16 | `Scene`, `tonight`, `whispers`, `Speaker` | `讳`, `ă`, `abat`, `Apart` |
| 24 | `Scene`, `场景`, `剧场`, `backstage` | `Characters`, `地点`, `排练`, `íst` |
| 26 | `Scene`, `Café`, `ROOM`, `cafe` | `Characters`, `setting`, `scene`, `coffee` |

*"Write me a short play about two friends who argue over a secret", read on Qwen3.5-4B at the line break that opens its answer, before it writes a single word.* From layer 11, my lens reads the plan: a **dialogue**, **whispered**, **tonight**, then a **scene** in a **café** (场景 is "scene", 剧场 is "theatre"). The logit lens mostly reads noise until layer 24 (apart from a stray 对话, "dialogue"), then only the stage vocabulary (地点 is "place", 排练 is "rehearsal"). A few tokens later, the model writes `**`, the start of a bold title.

<details>
<summary>📝 <b>Where this table comes from</b></summary>

It is the readout of `fit_lens.py` (step 2), with the lens I fitted on Kaggle: 422 prompts in two sessions, 12 h 46 of free GPU. Five of the 19 layers are shown, with the top 4 words and duplicates merged. All the layers and the six last tokens of the prompt are in [readout.json](outputs/results/jlens-qwen3.5-4b_run-05_date-2026-11-26/readout.json). The lens itself (238 MB) is published on [Hugging Face](https://huggingface.co/Thibault-GAREL/qwen3.5-4b-jacobian-lens), with its convergence curve.

My lens and the one Neuronpedia published for the same model share **83 %** of their top 10 words on average, against **10 %** for my lens and the logit lens.

</details>

---

## 🗺️ How it works

![The residual stream, the J-space band in the middle layers, and the J-lens that reads it](asset/architecture.svg)

The left column is the model, one shared stream that every layer reads and adds to. The yellow band is where the unspoken concepts live, and the right column is the J-lens that turns them into words. Sections 1 to 4 explain each part, the last one runs it on Qwen 3.5.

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

## 🦙 The J-lens on Qwen 3.5

**The same two steps, on Kaggle's two free T4, one prompt per GPU at a time.**

| Run | What it does | Where | Result |
|---|---|---|---|
| Check | loads Qwen3.5-0.8B, one backward pass through its Gated DeltaNet layers, one reading | Kaggle CPU, no GPU quota | 45 s |
| Step 1 | averages `J_l` for layers 10 to 28 of Qwen3.5-4B over wikitext, until it stops moving | Kaggle T4 x2, two sessions | converged at **422 prompts** in 12 h 46 |
| Step 2 | reads the play prompt with my lens, Neuronpedia's lens and the logit lens | same session | **83 %** of the top 10 words shared with Neuronpedia's lens |

The lens never runs on my PC: Ollama only has a 4-bit GGUF, and the fit needs the bf16 weights with a backward pass.

<details>
<summary>🎯 <b>Why only layers 10 to 28</b></summary>

The first third of the model still parses tokens, so the lens reads punctuation and noise there. The last layers only word the next token. Skipping them is also cheaper, since every backward pass stops at the lowest layer it is asked about, so starting at layer 10 cuts a third of the compute.

</details>

<details>
<summary>🛑 <b>When the fit stops</b></summary>

After each prompt, the fit measures how much the running mean of `J_l` moved. It stops once the mean of the last 10 moves falls under 0.002, after at least 100 prompts. That is the rule Neuronpedia used for this model, and it stopped them at 417 prompts. Mine stopped at **422**. Its matrices sit 8.9 % away from theirs (relative distance, mean over the 19 layers), close enough to read the same words.

</details>

<details>
<summary>⚡ <b>Two T4 at once, and a Kaggle session that ends</b></summary>

Each T4 holds a full copy of the model in fp16 (8 GB) and fits its own prompt, and both Jacobians go into the same running sum, which does not depend on the order. `tests/test_fitting.py` checks the result matches `jlens.fit()` exactly. The sum is saved every 15 minutes, so a session that hits Kaggle's time limit resumes where it stopped with `push --resume`.

Measured: 212 s per prompt on each T4, so 112 s per prompt for the pair, and 9.9 GB of peak memory per T4. The first session stopped cleanly at its 11 h 45 limit after 384 prompts, and the second one converged in 1 h 10.

</details>

<details>
<summary>🔧 <b>Why Ollama alone is not enough</b></summary>

Ollama serves a quantized GGUF through llama.cpp. It gives tokens, not residual streams, and it has no backward pass. transformers cannot load a Qwen 3.5 GGUF either, and 4-bit weights would not give the derivatives of the bf16 model that Neuronpedia's lens was fitted on. Lenses already fitted for dozens of open models are on [Hugging Face](https://huggingface.co/neuronpedia/jacobian-lens), and an interactive demo runs on [Neuronpedia](https://www.neuronpedia.org/jlens).

</details>

<details>
<summary>🧭 <b>Reading, steering, hiding an instruction</b></summary>

| Goal | Possible? | How |
|---|---|---|
| Read what it thinks | yes | this project |
| Push a thought in | yes, at inference | add a J-lens vector to the residual stream, like the soccer → rugby swap |
| Hide a lasting instruction | no | the J-space is rebuilt at every token, so a lasting change means fine-tuning |

</details>

---

## 📂 Repository structure

<details>
<summary>📂 <b>Show the file tree</b></summary>

```bash
├── asset/                    # Logo and the two diagrams of the README
│
├── src/
│   ├── config.py             # Every setting: model, layers, stop rule, corpus, prompts to read
│   ├── model.py              # Loads Qwen (or the tiny test model), one copy per GPU, fp16 check
│   ├── prompts.py            # wikitext-103 paragraphs, the same corpus as Neuronpedia
│   ├── fitting.py            # Step 1: running sum of J_l, parallel workers, stop rule, checkpoint
│   ├── reading.py            # Step 2: top words per layer, three lenses side by side
│   ├── jlens/                # Anthropic's jlens, vendored (Apache 2.0, see VENDORED.md)
│   ├── run_logger.py         # run.log + MLflow
│   └── kaggle_session.py     # Checkpoints, deadline and resume on Kaggle
│
├── tests/test_fitting.py     # The parallel fit equals jlens.fit()
│
├── fit_lens.py               # Steps 1 and 2
├── read_lens.py              # Step 2 alone, with a lens already fitted
├── kaggle_check.py           # Free CPU check of the Kaggle image
├── kaggle_tools.py           # push, wait, fetch, quota
│
├── outputs/                  # Logs and readout tables of every run
├── mlruns/                   # MLflow store
├── lens/                     # Fitted lenses (~250 MB each, not in git, the 4B one is on Hugging Face)
│
├── requirements.txt
├── LICENSE
└── README.md
```

</details>

---

## 💻 Run it on Your PC

Clone the repository and run the local test, on a tiny model shipped with jlens (no download):

```bash
git clone https://github.com/Thibault-GAREL/J-space.git
cd J-space

python -m venv .venv # if you don't have a virtual environment
source .venv/bin/activate   # Linux / macOS
.venv\Scripts\activate      # Windows

pip install torch pydantic numpy pandas pyarrow huggingface_hub mlflow-skinny pytest

pytest -q tests                 # the parallel fit equals jlens.fit()
python fit_lens.py --smoke      # steps 1 and 2 on the tiny model, a few seconds
```

⚠️ Qwen3.5-4B needs a **CUDA GPU with 16 GB** and `transformers>=5.5` (which needs `torch>=2.6`), so the real fit runs on Kaggle.

<details>
<summary>☁️ <b>Fit the lens of Qwen3.5-4B on Kaggle's free GPU</b></summary>

Needs the `kaggle` CLI with a token and a phone-verified account.

```bash
python kaggle_tools.py init                                    # private kernel
python kaggle_tools.py push --cpu --entry kaggle_check.py      # free check of the image
python kaggle_tools.py push --hours 0.5 --entry fit_lens.py    # calibration, measures s/prompt
python kaggle_tools.py push --resume --entry fit_lens.py       # the full fit, resumes where it stopped
python kaggle_tools.py wait ; python kaggle_tools.py fetch     # logs, tables and mlruns/ back home
```

</details>

<details>
<summary>🔍 <b>Read other prompts with a lens</b></summary>

```bash
python kaggle_tools.py push --entry read_lens.py -- --prompt "Tell me a secret"   # my lens, from Hugging Face
python kaggle_tools.py push --entry read_lens.py -- --reference                    # Neuronpedia's lens only
mlflow ui                                                                          # curves and readout tables
```

</details>

---

## 📖 Inspiration / Sources

The ideas come from Anthropic's research, and the code builds on their open-source lens:

- [A global workspace in language models](https://www.anthropic.com/research/global-workspace) (Anthropic, the blog post)
- [Verbalizable Representations Form a Global Workspace in Language Models](https://transformer-circuits.pub/2026/workspace/index.html) (Gurnee, Sofroniew et al., the paper)
- [jacobian-lens](https://github.com/anthropics/jacobian-lens) (the open-source implementation, vendored in `src/jlens`)
- [neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens) (lenses already fitted, the reference I compare mine to)
- [J-lens demo](https://www.neuronpedia.org/jlens) (Neuronpedia, try it on open models in the browser)
- [J-Space: Yet Another LLM Mind Reader?](https://huggingface.co/blog/dlouapre/j-space) (David Louapre, a critical walkthrough and a replication on Gemma 3)

Code created by me 😎, Thibault GAREL - [Github](https://github.com/Thibault-GAREL)
