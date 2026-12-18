# How modern AI (LLMs) works: a primer

*For curious readers of any background, with extra detail for programmers.*

> **How to read it.** The text does not simplify, but it does help: 💡 boxes explain technical terms, and every code example is
> marked **For programmers** and followed by a 📖 box with the same idea in plain words. Skip the code freely.
>
> **Two parts.** Part A (sections 1 to 8) explains how the technology works and changes slowly.
> Part B (section 9) is a dated snapshot of the market and goes stale in months.
> To refresh the document, update Part B and the changelog at the end.
>
> **Market snapshot last updated: 6 December 2026.**

---

## Contents

**[Short summary of AI and why it's not intelligent](#short-summary-of-ai-and-why-its-not-intelligent)**

1. [The short version](#1-the-short-version) (includes a short history from Prolog to ChatGPT)
2. [Tokens: what the model actually sees](#2-tokens-what-the-model-actually-sees)
3. [The transformer](#3-the-transformer)
4. [Training: how a model is made](#4-training-how-a-model-is-made)
5. [Inference: how a model answers](#5-inference-how-a-model-answers)
6. [Parameters: what 8B vs 52B really means](#6-parameters-what-8b-vs-52b-really-means) (includes 6.6, a good home PC by year, 2018 to 2026)
7. [Mixture of Experts (MoE)](#7-mixture-of-experts-moe)
8. [Limits, failure modes and the security angle](#8-limits-failure-modes-and-the-security-angle)
9. [Market snapshot (December 2026)](#9-market-snapshot-december-2026)
10. [Glossary](#10-glossary)
11. [Further reading: people, papers, podcasts and books](#11-further-reading-people-papers-podcasts-and-books)
12. [How to update this document](#12-how-to-update-this-document)
13. [Credits](#13-credits)

---

## Short summary of AI and why it's not intelligent

Today's AI chat assistants, such as ChatGPT, Claude and Gemini, are built on **Large Language Models**: programs
trained on a large part of everything humans have written, to do one thing extremely well, which is to predict
the next piece of text. Further training teaches them to follow requests, to be helpful and to work through
problems step by step. The result can write, summarize, translate, explain, program and argue, often better
than most people, and it is improving every few months.

It *looks* intelligent because human writing is full of intelligence: explanations, arguments, solutions and
code. A model that has absorbed trillions of words of it can recombine those patterns to answer questions it
has never seen. But in the everyday sense of the word, it is **not intelligent**:

- **It learned about the world only from text.** It has read descriptions of things, not met them. Its sense of
  what is true is a sense of what is *likely to be written*.
- **It has no sense of truth.** It cannot tell what it knows from what it makes up, so it can state false things
  with complete confidence ("hallucination").
- **It does not learn from experience.** Its knowledge is frozen when training ends. Each conversation starts from
  zero, and "memory" features are notes pasted back into the conversation.
- **It has no goals or wishes of its own.** It does nothing until asked. When an AI "agent" pursues a goal, a
  person gave it that goal.
- **Its skills are uneven in a non-human way.** It can draft a legal contract and then miscount the letters in a
  word, or fail at a simple puzzle phrased in an unfamiliar way.
- **Its "thinking" is more of the same.** A reasoning model's step-by-step working is also generated text. It
  helps a lot, but it is not a separate mind checking the work.

A fair caveat: there is no agreed definition of intelligence, experts disagree about how much these systems
"understand", and the line keeps moving as abilities grow. The safest way to see today's AI is as an
extraordinarily capable pattern machine: **skilled, but not wise**. Use it as a powerful tool, and check its
work on anything that matters. The rest of this document explains how it works and why it behaves this way.

---

## 1. The short version

> 💡 **In plain words.** An **LLM** (Large Language Model) is the engine inside ChatGPT, Claude (including Claude Code) and Google Gemini. The app is the car; the LLM is the engine. "Large" refers to its size: billions of internal numbers learned from text.

### The AI pyramid at a glance

```text
         .       \      |      /       .
           .      \     |     /      .
             .     \    |    /     .
               .    \   |   /    .
                 .   \  |  /   .
                   .  \ ' /  .
                       / \
  - - - - - - -       /   \       - - - - - - -
      .  .  .        /  👁 \        .  .  .
                    /_______\


                / To Be Defined \                   § ?   the next layer: not known yet
               /_ _ _ _ _ _ _ _ _\
              _ __ _ ___ _ __ _ __
             /   Apps and agents   \                §5    chat apps, coding tools, agents
            /_______________________\
           /      Reasoning (RL)     \              §4.5  thinking models
          /___________________________\
         /      Preference tuning      \            §4.4  RLHF: helpful, honest, safe
        /_______________________________\
       /        Instruction tuning       \          §4.3  SFT: follows requests
      /___________________________________\
     /             Pretraining             \        §4.1  the base model: next-token prediction
    /_______________________________________\
   /           Transformer + tokens          \      §2-3  the architecture
  /___________________________________________\
 /                 Data + GPUs                 \    §4.1  trillions of words, huge compute
/_______________________________________________\
```

Read it from the bottom up. Each layer is built on the one below, and the section numbers point to where it is explained. Like the unfinished pyramid on the US one-dollar bill, the top is not finished:

- **The eye** sits in the glowing capstone, as on the one-dollar bill. It is the only part most people see: the chat app or assistant (ChatGPT, Claude, Gemini).
- **The pyramid below** is unfinished (its top edge is ragged): each year adds a new layer (reasoning in 2024 to 2025, agents in 2025 to 2026).
- **"To Be Defined"** is a placeholder layer (dashed base) between the pyramid and the capstone: the next breakthrough, which nobody can name yet. The space around it is the part still missing.

A **Large Language Model (LLM)** is a very large function that takes a piece of text and returns a
probability for every possible next piece of text. That is all it does at its core:

**For programmers:**

```
f(previous text) -> probability distribution over the next token
```

> 📖 **The same idea, without code.** Imagine the world's most well-read autocomplete. You type "The capital of France is", and it ranks every possible next word-piece: "Paris" 92%, "a" 3%, and so on. It picks one, adds it to the text, and asks itself again. A whole essay is written this way, one word-piece at a time.

To write a whole answer, you call it in a loop: pick a next token from the distribution, append it,
call again. Everything else people see, such as chat, coding, reasoning and tool use, is built on that loop.

What makes it "large" is the number of **parameters**: the numbers (weights) inside the function that were
tuned during training. An "8B" model has about 8 billion of them, and a "52B" model has about 52 billion.
More parameters means more capacity to store knowledge and patterns. It also needs more memory and compute,
and it costs more to run.

Nobody writes the rules into an LLM. Its behaviour comes from training on trillions of words of text
and then refining it on examples and feedback. That is why it can be very capable and still make
confident mistakes. It has learned what plausible text looks like, not a database of verified facts.

The rest of this document unpacks each of those sentences.

### 1.1 How this differs from older AI (a very short history)

> 💡 **In plain words.** **AI** is the whole field of making computers do things that look intelligent. **Machine learning** is the part where the computer learns from examples instead of following rules a person wrote. LLMs are one kind of machine learning.

| When | Approach | Examples | How it worked |
|---|---|---|---|
| 1956 to 1980s | **Symbolic AI**, "good old-fashioned AI" | LISP, **Prolog** (1972), expert systems such as MYCIN (medicine) and XCON (computer configuration) | Humans wrote facts and rules (`parent(X,Y) :- ...`). A logic engine searched for proofs. |
| Late 1980s to 1990s | "AI winters" and statistical methods | Bayesian spam filters, decision trees, Deep Blue (chess, 1997) | Rule systems were too brittle and expensive to maintain, so the field moved to learning probabilities from data. |
| 2000s | Classical machine learning | SVMs, random forests, statistical machine translation | Humans designed the *features*, and the computer learned the weights. |
| 2012 to 2017 | **Deep learning** | AlexNet (images, 2012), word2vec, AlphaGo (2016) | Neural networks learned the features too. GPUs and big datasets made them practical. |
| 2017 to 2020 | **Transformers** and pretraining | "Attention Is All You Need" (2017), BERT, GPT-2, GPT-3 (2020, 175B) | One architecture, trained on huge amounts of text to predict the next token. Scale turned out to matter most. |
| Nov 2022 onward | **Chat assistants** | ChatGPT, then Claude, Gemini, and open models | The same models, plus instruction tuning and RLHF so they follow requests (section 4). Since 2024, RL for reasoning and agents. |

**What changed, and why the new approach won**

- **Rules written by people vs patterns learned from data.** In Prolog you encode knowledge explicitly, and the
  system reasons correctly *within* that knowledge. An LLM is never given rules. It absorbs patterns statistically
  from trillions of words. Nobody had to write the rules of grammar, coding style or medicine.
- **Brittle vs flexible.** Expert systems failed outside their narrow domain, and on any input their authors
  did not foresee (typos, odd phrasing). LLMs handle open-ended, messy language in any domain.
- **Exact vs approximate.** This is the trade-off. A Prolog answer is a proof: deterministic, explainable and
  either right or "no". An LLM answer is a likely continuation. It can be wrong while sounding confident, and you
  cannot trace exactly why it said what it said.
- **What made the switch possible:** the internet (data), GPUs (cheap parallel compute) and the transformer (an
  architecture that keeps improving as both grow). The old idea of rules is not dead. Modern systems often pair an
  LLM with exact tools such as code execution, databases, calculators or solvers, combining both approaches.

---

## 2. Tokens: what the model actually sees

> 💡 **In plain words.** A **token** is the unit of measure for text in AI, like a byte for storage or a kWh for electricity. It is roughly a word or a piece of a word (about 4 letters of English). Prices, limits and speed are all counted in tokens, and images or audio are converted into tokens too.

The model does not see characters or words. It sees **tokens**: integer IDs from a fixed vocabulary
(typically 100k to 260k entries) produced by a tokenizer, usually a variant of **Byte-Pair Encoding (BPE)**.

- BPE starts from bytes and repeatedly merges the most frequent adjacent pairs found in a training corpus.
  Common words become one token (`" security"`), and rare words split into pieces (`" Coutinho"` -> `" Cout" "inho"`).
- A rule of thumb for English: **1 token ≈ 0.75 words ≈ 4 characters**. Code, Portuguese and Chinese usually
  take more tokens per word, so the same content costs more.
- Every limit and price is in tokens: the **context window** (how many tokens the model can attend to at once,
  now 128k to 1M+), API prices (per million tokens, input and output priced separately), and speed
  (tokens per second).

Side effects worth knowing:

- Character-level tasks (counting letters, reversing strings, exact arithmetic on long numbers) are awkward,
  because the model never sees the characters directly.
- Each token ID is mapped to a vector (an **embedding**, for example 4,096 floats). From there on, the model only
  does linear algebra on vectors.

---

## 3. The transformer

> 💡 **In plain words.** A **neural network** is a huge stack of simple maths steps (multiply and add) whose numbers are adjusted until the output comes out right. The **transformer** is the design almost every modern AI model uses, published by Google researchers in 2017. Its key trick, **attention**, lets each word look back at all the earlier words to work out what they mean together, for example what "it" refers to.

Almost every LLM is a **decoder-only transformer** (the 2017 "Attention Is All You Need" architecture,
the decoder half). Conceptually it is a stack of identical **layers** (blocks), 30 to 120+ of them.
Each layer refines a vector per token position:

**For programmers:**

```
tokens -> embeddings -> [ layer 1 ] -> [ layer 2 ] -> ... -> [ layer N ] -> output head -> next-token probabilities

each layer:
    x = x + Attention(norm(x))      # tokens look at earlier tokens
    x = x + FeedForward(norm(x))    # each token is processed on its own (the "MLP")
```

> 📖 **The same idea, without code.** Picture an assembly line with 30 to 120 stations. Each word-piece enters as a list of numbers. At every station two things happen: first the word-pieces compare notes with the earlier ones (attention: "which earlier words matter to me?"), then each one is refined on its own using what the model learned in training. After the last station, the result becomes the ranked list of possible next word-pieces.

### Attention (mixing information between tokens)

For each token, the layer computes three vectors by matrix multiplication: a **query** (what am I looking for),
a **key** (what do I contain) and a **value** (what I pass on). Each token compares its query with the keys of
all *earlier* tokens (dot products, then softmax), and takes a weighted average of their values.

- It is a learned, soft, content-addressed lookup, done in parallel by many **heads** (for example 32 to 128),
  each free to learn a different kind of relationship (syntax, coreference, "which variable is this").
- It is **causal**: a token can only look backwards. That is what makes next-token prediction training honest.
- Cost grows with the square of sequence length during prompt processing. Long context is expensive, and much
  engineering (FlashAttention, grouped-query attention, sliding windows, sparse and linear attention) exists
  to tame that.

### Feed-forward (the MLP)

A two-layer network applied to each position independently, typically 3 to 4 times wider than the model
dimension. **Most parameters live here**, and this is where much of the "knowledge" seems to be stored.
It is also the part that Mixture of Experts (section 7) replaces.

### Why this architecture won

Training processes all positions of a sequence in parallel, which maps perfectly onto GPU matrix hardware.
It scales: performance improves predictably as you add parameters, data and compute (the **scaling laws**).
Alternatives such as state-space models (Mamba) and hybrids exist, and some 2026 models mix them in for long
context, but the transformer is still the backbone.

---

## 4. Training: how a model is made

> 💡 **In plain words.** **Training** is how the model learns: it is shown text, makes a guess, is told how wrong it was, and its internal numbers are nudged slightly. This repeats trillions of times. The maker does it once, at a cost of millions; using the model afterwards does not change it.

Training means adjusting the parameters by gradient descent so that the model's predictions get better.
It happens in stages.

### 4.1 Pretraining (the expensive part)

- **Data:** trillions of tokens (modern models use 15T to 40T+) of web text, books, code, papers and,
  increasingly, synthetic data generated by other models. Data cleaning, deduplication and mixing are a major
  part of the work.
- **Objective:** predict the next token. The loss is cross-entropy between the predicted distribution and the
  actual next token. This is *self-supervised*: the text is its own label, so no human annotation is needed.
- **Compute:** about **6 × parameters × training tokens** floating-point operations. A 70B model on 15T tokens
  is about 6 × 70e9 × 15e12 ≈ 6.3e24 FLOPs, which is weeks on thousands of GPUs and tens of millions of
  dollars. Frontier runs are 10 to 100 times that.
- **Result:** a **base model**. It is a superb autocomplete. It knows grammar, facts, code and reasoning
  patterns, but it does not follow instructions. Ask it a question and it might continue with more questions.

The "Chinchilla" rule (about 20 tokens per parameter) is the compute-optimal training size. Modern models train
far past it (for example 8B models on 15T+ tokens, about 2,000 tokens per parameter). It costs more in
training, but you get a smaller model that is cheaper to run forever after.

### 4.2 Mid-training (common since 2024)

A continuation of pretraining on curated, higher-quality data: more code and math, long documents to extend
the context window, and reasoning traces. It is the bridge between the raw base model and post-training.

### 4.3 Supervised fine-tuning (SFT, or instruction tuning)

> 💡 **In plain words.** **Fine-tuning** is extra lessons on a specific skill after the general education. **RLHF** (next section) is learning from feedback: people rate answers, and the model is rewarded for the kind of answers people prefer.

Train further on tens of thousands to millions of examples of the format *(instruction, good answer)*,
multi-turn chats and tool calls. The model learns the assistant role, the chat template, and when to stop.
It is cheap compared with pretraining. **Distillation** is a common variant: training a smaller model on the
outputs of a larger one. That is how small models get surprisingly good.

### 4.4 Preference tuning (RLHF, DPO)

SFT teaches the format. Preference tuning teaches "better versus worse":

- **RLHF** (Reinforcement Learning from Human Feedback): humans compare two answers. A **reward model** learns
  to predict their preference, and the LLM is optimized with RL (for example PPO) to get high reward, with a
  penalty for drifting too far from the SFT model.
- **DPO** and related methods skip the separate reward model and optimize directly on the preference pairs.
  It is simpler and widely used.
- **RLAIF / Constitutional AI**: some of the feedback comes from an AI judging against written principles,
  which is cheaper and more consistent than human labelling alone.

This stage shapes helpfulness, tone, honesty and safety behaviour (including refusals).

### 4.5 Reinforcement learning with verifiable rewards (the 2025 to 2026 driver)

> 💡 **In plain words.** A **reasoning** (or "thinking") model writes out its working before it answers, like a student showing their steps. It is slower and costs more, but gets hard problems right more often.

The biggest capability jumps of the last two years come from RL on tasks where correctness can be **checked
automatically**: math with known answers, code that must pass tests, agent tasks in sandboxes with a
measurable outcome. The model tries, gets a reward if it succeeds, and the successful strategies are reinforced.

This is what produced **reasoning models** ("thinking" modes). The model learns to write a long internal
chain of thought before answering: planning, trying, checking and backtracking. More thinking tokens at
inference time usually gives better answers on hard problems. This is called **test-time compute** scaling, a
second scaling axis alongside model size.

### 4.6 Safety evaluation and release

Red-teaming, capability evaluations (cyber, bio, autonomy), system cards. Then deployment behind an API,
or publication of the weights.

### Summary table

| Stage | Data | Cost share | What it adds |
|---|---|---|---|
| Pretraining | Trillions of raw tokens | Most of it | Knowledge, language, raw ability |
| Mid-training | Curated, long, reasoning data | Small to medium | Quality, long context |
| SFT | Instruction and chat examples | Small | Follows instructions, chat format |
| Preference tuning | Ranked answer pairs | Small | Helpful, honest, safe behaviour |
| RL (verifiable) | Tasks with checkable results | Growing fast | Reasoning, coding, agent skills |

**Weights are frozen after training.** The model does not learn from your chats as it runs. "Memory" features
in products are text that is stored and pasted back into the context. Knowledge has a **cutoff date** unless the
product adds web search or documents (see RAG in the glossary).

---

## 5. Inference: how a model answers

> 💡 **In plain words.** **Inference** simply means using the model: you send a question, it produces an answer. Every chat with ChatGPT is inference. The **prompt** is what you send; the **context window** is how much text the model can keep in view at once, its working memory for that conversation.

Running a trained model is called **inference**. It has two phases.

1. **Prefill.** The whole prompt (system prompt, chat history, documents, your question) is processed in one
   parallel pass. It is compute-bound and fast per token. It produces the **KV cache**, the keys and values of
   every prompt token in every layer, so they are not recomputed.
2. **Decode.** Tokens are generated one at a time. Each step reads *all* the active weights from memory to
   produce one token. It is **memory-bandwidth-bound**, which is why output tokens are slower and cost 3 to 5
   times more than input tokens.

### Sampling

The model outputs probabilities. The application picks a token:

- **Temperature** sharpens (low) or flattens (high) the distribution. 0 is close to deterministic.
- **Top-p / top-k** restrict sampling to the most likely candidates.
- Same prompt, different runs, different output: that is sampling, not a bug.

### What a "chat" really is

There is no session state inside the model. Each request sends the **entire conversation** again as tokens.
The KV cache and **prompt caching** in APIs make repeated prefixes cheap. Longer chats cost more and,
past some length, the model's attention to early details degrades.

### Tools and agents

> 💡 **In plain words.** An **agent** is an AI that can take actions, not just talk: search the web, run code, edit files. Claude Code is an example: it reads and changes code for you.

Models are trained to emit structured **tool calls** (for example JSON naming a function and arguments).
The application runs the tool (search, code execution, a shell, a database) and puts the result back into the
context. An **agent** is just this loop running for many steps with a goal. Protocols such as **MCP** (Model
Context Protocol) standardize how tools are exposed to models.

### Speed rule of thumb (useful for local models)

**For programmers:**

```
max decode speed (tokens/s) ≈ memory bandwidth (GB/s) / bytes of active weights read per token (GB)
```

> 📖 **The same idea, without code.** To write each word-piece, the computer must read the whole model from memory once. So speed depends mostly on how fast the memory is compared with how big the model is: fast memory and a small model give quick answers, slow memory and a huge model give slow ones. It is like a librarian who must walk the entire library for every word.

Example: a Mac with 400 GB/s of unified memory running a 5 GB quantized 8B model tops out around 80 tokens/s.
Real numbers are lower, but the ratio explains why memory bandwidth matters more than raw FLOPs for chat.

---

## 6. Parameters: what 8B vs 52B really means

> 💡 **In plain words.** **Parameters** are the internal numbers the model learned, a bit like the strength of connections in a brain. "8B" means 8 billion of them. Think of it as engine size: more parameters usually means more knowledge and skill, but also more memory, slower answers and higher cost.

"B" means billion parameters. Each parameter is one number in a weight matrix. Parameter count is the single
best rough indicator of a model's capacity, but it is not the whole story.

### 6.1 Memory

> 💡 **In plain words.** A **GPU** (graphics card) is the chip that does AI maths fast. **VRAM** is the GPU's own memory: the model must fit in it to run fast. **Unified memory** (Apple Silicon Macs and some new PCs) is one shared pool for the processor and the GPU, so much bigger models fit.

Memory for the weights is simply **parameters × bytes per parameter**:

| Precision | Bytes/param | 8B model | 52B model | 400B model |
|---|---|---|---|---|
| FP32 (training master copy) | 4 | 32 GB | 208 GB | 1.6 TB |
| BF16 / FP16 (standard) | 2 | 16 GB | 104 GB | 800 GB |
| FP8 / INT8 | 1 | 8 GB | 52 GB | 400 GB |
| 4-bit (Q4, NF4, MXFP4) | ~0.55 incl. overhead | ~4.5 GB | ~29 GB | ~220 GB |

On top of the weights you need the **KV cache**, which grows with context length and the number of parallel
users:

**For programmers:**

```
KV cache bytes ≈ 2 (K and V) × layers × kv_heads × head_dim × context_tokens × bytes_per_value
```

> 📖 **The same idea, without code.** While writing, the model keeps notes on every word-piece of the conversation so it does not redo that work. The notes grow with the length of the conversation, so a very long document can need as much memory as the model itself.

For a typical 8B model (32 layers, 8 KV heads, head_dim 128, FP16), that is about 128 KB per token, so a
32k-token context needs about 4 GB on top of the weights. Long contexts can need more memory than the
model itself.

**Training** needs far more: weights, gradients and optimizer state (Adam keeps two extra numbers per
parameter) come to about 16 bytes per parameter before activations. An 8B model needs about 128 GB+ to fully
fine-tune, which is why people use **LoRA / QLoRA** (train small adapter matrices on top of frozen,
possibly 4-bit, weights).

### 6.2 What runs where, and what it costs

These tables assume you **own nothing yet** and buy a complete, new, working machine at full price. They are
for anyone deciding whether to run AI models at home, for example to power an agent such as OpenClaw, instead
of paying for a subscription. Section 6.2d answers the real question: what you gain or give up compared with a
$20 a month plan.

> **Prices: launch (list) prices in USD for a complete system, for consistency.** Street prices in December 2026
> are much higher because of a worldwide memory (DRAM) shortage: for example, an RTX 5090 card alone sells for
> $3,000 to $5,000+ (launch price $1,999), AMD 128 GB mini PCs for $2,500 to $3,400, a DGX Spark for about $4,700,
> and an RTX Pro 6000 for $12,000 to $16,000. Apple withdrew the 256 and 512 GB M3 Ultra Mac Studio in mid-2026;
> the M5 Ultra Mac Studio (September 2026, from $5,499 with 96 GB) brought 512 GB back in October. Check real
> prices before buying.

How to read the tables:

- **Model year** is when that machine (or its main parts) came out. PC processors are a step below that year's
  top model (roughly 80% of the best), as most people buy.
- **Memory for models** is what the model, its KV cache and the system must share. "Largest model" assumes
  4-bit quantization (section 6.3) and leaves about 20% free for context.
- **$ per GB** = price ÷ memory for models. It is the best single "price efficiency" number for *what fits*.
- **Speed** is for one user, generating text, at 4-bit. Real results are about 55 to 70% of the bandwidth
  ceiling from section 5. Dense 14B ≈ Qwen 14B class. Dense 30B ≈ Qwen 3.8 27B class. Dense 70B ≈ Llama 3.3 70B
  class. MoE 120B ≈ gpt-oss-120b (5B active), which is why it runs fast on slow memory (section 7).
- **Power** is under load. Idle draw is much lower (10 to 60 W for a home box, 100 to 200 W for a server).

#### 6.2a Home lab: a PC or Mac on your desk

| Option | Model year | Example hardware (complete system) | Memory for models (bandwidth) | Price | $ per GB | Largest model (4-bit) | Rough speed (tokens/s) | Power, noise |
|---|---|---|---|---|---|---|---|---|
| **MacBook Air M2** | 2022 | MacBook Air M2, 16 GB (8 GB was the base, but is too small for local AI) | ~11 GB unified (100 GB/s) | ~$1,399 | ~$125 | ~8B | 8B: ~10 to 12 | 20 to 30 W, silent |
| **MacBook Pro M4** | 2024 | MacBook Pro 14" M4, 32 GB | ~22 GB unified (120 GB/s) | ~$1,999 | ~$90 | ~14B dense; ~30B MoE with few active (e.g. 30B-A3B) | 8B: ~14; 14B: ~8; 30B-A3B: ~25 to 35 | 30 to 40 W, near silent |
| **MacBook Pro M6** | 2026 | MacBook Pro 14" M6, 24 GB | ~16 GB unified (170 GB/s) | ~$2,199 | ~$135 | ~14B dense; ~30B-A3B MoE (tight) | 8B: ~20; 14B: ~12 | 30 to 40 W, near silent |
| **Windows laptop, 32 GB** | 2025 | Ryzen AI 7 or Core Ultra 7 laptop, 32 GB | ~20 GB (100 to 120 GB/s) | ~$1,500 | ~$75 | ~14B dense; ~30B-A3B MoE | 8B: ~12; 14B: ~7 | 30 to 60 W, quiet |
| **AM4 gaming PC** | 2021 | Ryzen 7 5800X, 16 GB DDR4, RTX 3060 12 GB | 12 GB VRAM (360 GB/s) | ~$1,200 | ~$100 | ~14B | 8B: ~40; 14B: ~22 | ~250 W, audible |
| **AM5 gaming PC** | 2024 | Ryzen 9 7900X, 32 GB DDR5, RTX 4070 Super 12 GB | 12 GB VRAM (504 GB/s) | ~$1,700 | ~$140 | ~14B | 8B: ~55; 14B: ~35 | ~350 W, audible |
| **Entry gaming PC** | 2025 | Ryzen 7 9700X, 32 GB DDR5, RTX 5060 Ti 16 GB | 16 GB VRAM (448 GB/s) | ~$1,300 | ~$80 | ~20B | 8B: ~50; 14B: ~30 | ~300 W, audible |
| **Top gaming PC** | 2025 | Ryzen 9 9900X, 64 GB DDR5, RTX 5090 32 GB | 32 GB VRAM (1,792 GB/s) | ~$3,500 | ~$110 | ~45B | 30B: ~60; 70B: does not fit | ~600 W, loud under load |
| **AMD mini PC** | 2025 | Ryzen AI Max+ 395, 128 GB (Framework Desktop, GMKtec Evo X2, Corsair AI Workstation 300) | ~110 GB unified (256 GB/s) | ~$2,000 | ~$18 | ~120B dense; ~200B MoE | 30B: ~8 to 10; 70B: ~4; MoE 120B: ~30 to 40 | ~150 W, quiet |
| **NVIDIA mini PC** | 2025 | DGX Spark (or partner versions), 128 GB | ~110 GB unified (273 GB/s) | $3,999 | ~$36 | ~120B dense; ~200B MoE | 30B: ~10; 70B: ~5; MoE 120B: ~30 to 40 | ~240 W, quiet. Faster prompt reading than the AMD box, full NVIDIA (CUDA) software. |
| **Mac Studio, 128 GB** | 2025 | Mac Studio M4 Max 128 GB | ~100 GB unified (546 GB/s) | ~$3,500 | ~$35 | ~120B dense; ~200B MoE | 30B: ~25 to 40; 70B: ~12 to 18; MoE 120B: ~50+ | ~150 W, near silent |
| **Big AMD mini PC** | 2026 | Framework Desktop with Ryzen AI Max+ PRO 495, 192 GB | ~170 GB unified | $6,799 | ~$40 | ~300B MoE | Similar per-GB speed to the 395 | ~150 W, quiet |

**Home lab verdict:** ordinary laptops and gaming PCs, old or new, top out at about 14 to 20B models: fine for
chat and simple jobs, weak for agents (6.2d). For *capacity per dollar*, the 128 GB AMD mini PC wins clearly. For
*speed* on small models, a gaming PC wins, but its graphics memory caps the model size. A 128 GB Mac Studio is
the best all-rounder (fast, silent) at about the price of the DGX Spark.

#### 6.2b Small server: one box in a closet or rack

The first three rows are **used** servers built from older data-centre parts; the rest are **new**. Together
they show the trade-off: used is far cheaper per GB, new is faster, quieter per GB and under warranty.

| Option | Model year | Example hardware (complete system) | Memory for models (bandwidth) | Price | $ per GB | Largest model (4-bit) | Rough speed (tokens/s) | Power, noise |
|---|---|---|---|---|---|---|---|---|
| **Used EPYC, CPU only** | 2019 to 2021 parts, bought used | AMD EPYC 7002/7003 (32 to 64 cores), 8 × 64 GB DDR4 ECC | 512 GB system RAM (~150 to 200 GB/s) | ~$2,500 (used, early 2025) | ~$5 | ~700B MoE (DeepSeek R1 / V3 class, GLM-5) | 600B+ MoE: ~4 to 5; long prompts are slow to read | 250 to 400 W, loud |
| **Used EPYC + 1 to 2 GPUs** | 2019 to 2021 parts, bought used | As above (or 768 GB to 1 TB RAM) + 1 to 2 RTX 3090 for the shared layers | 512 GB to 1 TB RAM + 24 to 48 GB VRAM | $4,000 to $7,500 | ~$7 | ~700B MoE (512 GB) to ~1.6T MoE (1 TB, e.g. DeepSeek V4 Pro at 4-bit) | Big MoE: ~8 to 15; much faster prompt reading | 500 to 900 W, loud |
| **4 × RTX 3090** | 2020 GPUs | Workstation or server board, 4 × RTX 3090, 128 GB RAM | 96 GB VRAM (936 GB/s each) | ~$8,000 (4 × $1,499 launch + platform) | ~$85 | ~120B dense; ~150B MoE | 70B: ~15 to 25; MoE 120B: ~60+; serves a few users at once | 1.2 to 1.5 kW, loud, hot; may need its own circuit |
| **New CPU server** | 2025 | AMD EPYC 9005 (32 to 64 cores), 768 GB DDR5 on 12 channels, no GPU | ~700 GB system RAM (~460 GB/s) | ~$9,000 | ~$13 | ~1T MoE (DeepSeek R1 / V3 class, GLM-5, Kimi K2 class) | Big MoE: ~8 to 12; long prompts are slow to read | 350 to 500 W, loud |
| **New CPU server + GPU** | 2025 | As above + 1 × RTX 5090 for the shared layers and prompt reading | ~700 GB RAM + 32 GB VRAM | ~$11,000 | ~$15 | ~1T MoE | Big MoE: ~12 to 20; much faster prompt reading | 700 to 1,000 W, loud |
| **4 × RTX 5090** | 2025 | Workstation or server board, 4 × RTX 5090, 128 GB RAM | 128 GB VRAM (1,792 GB/s each) | ~$12,000 | ~$95 | ~150B dense; ~200B MoE | 70B: ~30+; MoE 120B: ~100+; serves a few users at once | ~2.5 kW, loud, hot; needs its own circuit |
| **1 × RTX Pro 6000 Blackwell** | 2025 | Workstation or 2U server, 1 × RTX Pro 6000 (96 GB) | 96 GB VRAM (1,792 GB/s) | ~$11,500 | ~$120 | ~120B dense; ~150B MoE | 30B: ~70; 70B: ~30; MoE 120B: ~160 | ~600 to 800 W, moderate |
| **4 × RTX Pro 6000** | 2025 | 4U GPU server | 384 GB VRAM | ~$44,000 | ~$115 | ~600B MoE | Big MoE: fast; serves a small team | 2.5 to 3 kW, very loud; needs a server room |

**Server verdict:** a server with lots of RAM, used or new, is the cheapest way to run *the largest* open models
at all, but slowly and noisily. GPU servers are fast but cost 8 to 20 times more per GB. The 1 to 3 trillion
parameter flagships of 2026 (Kimi K3, DeepSeek V4 Pro) are at or beyond the limit of any single box.

#### 6.2c Running cost and the API comparison

- **Electricity:** watts × hours × price per kWh. A 150 W mini PC busy 4 hours a day uses about 18 kWh a month,
  about $4 at $0.20/kWh. A 400 W server on 24/7 uses about 290 kWh a month, about $58. Look up your own tariff.
- **Against pay-per-use (API, section 9.4):** $5,000 buys about 250 million output tokens of a frontier model at
  $20 per million, or billions of tokens of a cheap open model such as DeepSeek V4.1 Flash. A home box producing
  30 tokens/s non-stop makes about 78 million tokens a month.
- **Hardware loses value.** After 3 to 4 years it runs the new models of that time slowly or not at all, while a
  subscription always gives you the current model.

#### 6.2d Local model vs a $20 a month subscription: what you give up

A $20 a month plan (Claude Pro, ChatGPT Plus, Google AI Pro) gives you a **frontier model** (section 9.2), fast
answers, long context, web search and tools, for $240 a year. Here is what the same money in hardware gets you.
The "roughly as good as" column is a rough estimate from public benchmark comparisons; real results depend on the task.

| You spend | Best model that fits | Roughly as good as online models from | Agents (OpenClaw and similar) | How it feels |
|---|---|---|---|---|
| **$20 a month** (subscription) | Current frontier (Claude, GPT, Gemini) | Today | Reliable for long, multi-step tasks | Fast: typically 50 to 150 tokens/s, long documents read in seconds |
| **~$1,300 to $1,600** (laptop or entry PC) | 8 to 20B | ~2023 | Unreliable: frequent tool-call mistakes, loses track of the task | Fast on short chats; struggles with long inputs |
| **~$3,500** (top gaming PC) | ~30B dense | ~mid-2024 | Usable for short, simple tasks | Fast, but context is limited by 32 GB of graphics memory |
| **~$2,000 to $4,000** (128 GB AMD, NVIDIA or Mac) | ~120 to 200B MoE (e.g. gpt-oss-120b, Qwen mid-size) | ~late 2024 to early 2025 | Workable, but each step can take a minute or more to read a long agent context (except on the Mac, which is faster) | Good for chat; slow for agents |
| **~$9,000 to $12,000** (server) | 600B to 1T MoE (DeepSeek, GLM, Kimi K2 class) | ~6 to 12 months behind | Capable, but slow | 8 to 20 tokens/s, noisy, uses real power |

What this means in practice:

- **Money:** even the cheapest useful machine costs as much as 5 to 8 years of a $20 plan, plus electricity,
  and will be out of date in 3 to 4. The 128 GB machines cost 8 to 17 years of subscription.
- **Quality:** what fits at home is roughly **1 to 2 years behind** the frontier. The best open models are only 3
  to 7 months behind (section 9.1), but they need a server to run.
- **Speed:** a subscription answers in seconds. A home machine that fits a decent model often writes at 5 to 40
  tokens/s and can take minutes to read a long document.
- **Agents are the hardest case.** An agent such as OpenClaw sends a large prompt (instructions, tool list,
  history, files) at *every* step, and needs the model to call tools correctly many times in a row. That is
  exactly where small models fail most and slow hardware hurts most. Weaker models are also easier to hijack
  by prompt injection (section 8), and an agent usually has access to your files and accounts.
- **Limits of the $20 plan:** it has usage caps. Heavy agent use can need a higher plan ($100 to $200 a month)
  or pay-per-use API access. Even then, an API for a cheap open model (section 9.4) usually costs less than
  buying hardware.
- **When local is worth it:** **privacy** (documents never leave the house), **offline** use, **learning and
  experimenting**, unlimited small jobs (sorting, tagging, summarizing private files), or as a backup when the
  online service is down. Many people combine both: a subscription for hard work, a small local model for
  private or bulk jobs.

### 6.3 Quantization

> 💡 **In plain words.** **Quantization** is compression for models, like saving a photo as JPEG instead of RAW: the file gets much smaller and the quality drops only slightly.

Quantization stores weights with fewer bits (8, 6, 5, 4, even 2 to 3) plus per-block scaling factors.

- **8-bit:** essentially no quality loss.
- **4-bit:** small loss on most tasks, the usual sweet spot for local use. Some models are now *trained* to be
  run at 4-bit (for example MXFP4), which shrinks the loss further.
- **Below 4-bit:** noticeable degradation, especially in reasoning, code and non-English languages.
- Rule of thumb: **a bigger model at 4-bit usually beats a smaller model at 16-bit** of the same memory size.

Common formats: GGUF (llama.cpp / Ollama), MLX (Apple Silicon), AWQ / GPTQ (GPU servers).

### 6.4 Quality

More parameters generally means:

- More stored knowledge (fewer hallucinated facts on obscure topics).
- Better multi-step reasoning, instruction following and robustness to messy prompts.
- Better multilingual ability.

But parameter count is a weak comparator *across* model families and years. A 2026 8B model trained on 20T
tokens with good RL can beat a 2023 70B model. Data quality, training tokens, post-training and RL matter as
much as size. Compare models on **benchmarks and your own tasks**, not on parameter counts.

Rough expectations today:

- **1 to 4B:** on-device tasks: classification, extraction, autocomplete, simple chat. Weak on facts.
- **7 to 14B:** a capable local assistant for summarization, drafting and simple code. It makes mistakes on hard reasoning.
- **25 to 70B:** strong general use. Good open models here approach the commercial models of 1 to 2 years ago.
- **Hundreds of billions to trillions (mostly MoE):** frontier territory, open and closed.

### 6.5 Cost

- **Inference compute** ≈ **2 × active parameters** FLOPs per token. A 52B dense model costs about 6.5 times
  as much per token as an 8B model, and it is slower.
- **API pricing** reflects this. Small models cost cents per million tokens, and frontier models dollars to tens
  of dollars per million output tokens (see section 9.4).
- **Self-hosting:** the cost is hardware plus power, and it is worth it mainly for privacy, offline use, or very
  high steady volume. For occasional use, APIs are usually cheaper than the hardware.

### 6.6 What a good home PC could run, 2018 to 2026

Each row is a **realistic good machine** of that year, not a maxed-out one: the processor and graphics card are
one step below that year's top model (roughly 80% of the best), and the memory is what such a machine typically
had. System RAM barely changes what a PC can run, because the model has to fit in the graphics card's memory. "Largest model" means at 4-bit quantization with a modest context, using today's
software (llama.cpp, Ollama, MLX). Before 2023 that software did not exist, and before 2023 there were almost no
good open models to run, so the early rows describe what the hardware *could* hold.

The rule behind the numbers: **usable memory ÷ ~0.55 bytes per parameter**, keeping about 20% free for the
KV cache. **Speed** comes from memory bandwidth (section 5): for an 8B model at 4-bit (~5 GB), divide the
bandwidth by 5 for a ceiling in tokens per second. The top models of each year are in brackets, for reference.

**Budget: about $2,000 per machine.** The cost is a rough estimate of the whole computer at that year's launch prices
(processor, board, memory, graphics card, power supply, case and SSD; no monitor). Where a machine went over
$2,000, the processor or memory was taken one step further down; the graphics card was kept, because it decides
what models fit.

| Year | CPU and system RAM | GPU (VRAM, bandwidth) | Est. total machine cost | Largest model (4-bit) | Open models of the time |
|---|---|---|---|---|---|
| **2018** | Core i7-8700K or Ryzen 7 2700X (top: Core i9-9900K); 8 GB DDR4 | RTX 2080 (8 GB, 448 GB/s) (top: 2080 Ti, 11 GB) | ~$1,550 | ~8 to 10B | GPT-2 (1.5B, 2019), BERT. Nothing chat-capable yet. |
| **2020** | Ryzen 7 5800X (top: Ryzen 9 5950X); 16 GB DDR4 | RTX 3080 (10 GB, 760 GB/s) (top: 3090, 24 GB) | ~$1,650 | ~13B | GPT-J 6B (2021), GPT-NeoX 20B (2022). Raw base models only. |
| **2022** | Core i5-13600K (one more step down, to stay under budget; top: Ryzen 9 7950X); 16 GB DDR5 | RTX 4080 (16 GB, 717 GB/s) (top: 4090, 24 GB) | ~$1,990 | ~20B | LLaMA 1 leaked and llama.cpp appeared in early 2023: local AI begins. |
| **2022** (Mac) | Mac Studio M1 Max, 32 GB unified (400 GB/s), the smallest M1 Max option (top: M1 Ultra, 128 GB) | Same chip | $1,999 | ~30B (tight) | Same as above; Apple's unified memory lets the GPU use most of the RAM. |
| **2023** | Mac Studio M2 Max, 32 GB unified (400 GB/s) (top: M2 Ultra, 192 GB); or a PC with Ryzen 7 7700, 16 GB and RTX 4070 Ti (12 GB, 504 GB/s) | | Mac $1,999; PC ~$1,650 | ~30B (tight) on the Mac; ~14B on the PC | Llama 2, Mistral 7B, Mixtral 8x7B (first popular open MoE). Usable local chat. |
| **2024** | Ryzen 7 7800X3D (top: Ryzen 9 7950X3D); 16 GB DDR5 | RTX 4080 Super (16 GB, 736 GB/s) (top: 4090) | ~$1,950 | ~20B | Llama 3 / 3.1 (8B, 70B, 405B), Qwen 2.5, Gemma 2. A 70B local model approaches the original GPT-4, but does not fit here. |
| **2025** | Ryzen 7 9700X (one more step down, to stay under budget; top: Ryzen 9 9950X3D); 32 GB DDR5 | RTX 5080 (16 GB, 960 GB/s) (top: 5090, 32 GB) | ~$1,900 | ~20B | DeepSeek V3 / R1 (671B MoE, open reasoning), Qwen 3, gpt-oss-120b / 20b. gpt-oss-20b fits. |
| **2025** (unified) | AMD Ryzen AI Max+ 395 with 64 GB (~256 GB/s), or Mac mini M4 Pro with 48 GB (273 GB/s) (top: 128 GB, or M3 Ultra with 512 GB) | Same chip | AMD ~$1,600; Mac ~$1,800 | ~70B dense (tight) on the AMD; ~50B on the Mac | Mid-size MoE models such as Qwen3 30B-A3B run well. |
| **2026** | Ryzen 7 9700X or Core Ultra 7 265K; 32 GB DDR5 | RTX 5080 (16 GB) (top: 5090) | ~$1,900 (street: ~$2,500+ in the memory shortage) | ~20B | Qwen 3.8 / 4 small and mid sizes, gpt-oss, Gemma 4, Mistral Small 4. |
| **2026** (unified) | AMD Ryzen AI Max+ 395 with 128 GB, now the common "AI box" (top: Ryzen AI Max+ PRO 495 with 192 GB, or M5 Ultra Mac Studio up to 512 GB) | Same chip | ~$2,000 (street: $2,500 to $3,400) | ~120B dense; ~200B MoE (e.g. gpt-oss-120b) | The 1 to 3T flagships (Kimi K3, DeepSeek V4 Pro) do not fit in any home PC or Mac (see 6.2b for servers). |

What the table shows:

- **Graphics memory, not the CPU, is the bottleneck.** A realistic gaming card went from 8 GB (2018) to only
  16 GB (2026): double in eight years. Most good home PCs still stop at about 20B models. CPUs barely matter for
  local LLMs except as a slow fallback.
- **Unified memory changed the game.** Apple Silicon (from 2022) and then AMD Strix Halo and NVIDIA DGX Spark
  (2025) let the GPU use most of the system memory, so a mid-priced 64 to 128 GB box fits models 3 to 6 times
  larger than a gaming PC. Discrete GPUs are faster per token; unified memory machines fit far bigger models. MoE
  models (section 7) suit unified memory especially well, because only the active experts are read for each token.
- **Software and models improved more than hardware.** A 2020 RTX 3080 runs today's 8 to 12B models, which beat
  GPT-3.5, the model ChatGPT launched with in 2022. The same card could only run weak base models when it launched.
- **Frontier open models outgrew the home.** Only a maxed-out Mac (512 GB, about $10,000) ever held the best
  open model, in 2025. The 2026 flagships at 1T+ parameters need several hundred GB even at 4-bit, so they run at
  home only in cut-down ("distilled" or smaller sibling) versions.

---

## 7. Mixture of Experts (MoE)

> 💡 **In plain words.** A **Mixture of Experts** model is like a big firm with many specialists, where only a few work on each task. It knows a lot (big *total* size), but each answer only costs the effort of the few specialists used (small *active* size).

Most large models released since 2024, open and closed, are **MoE** models. Instead of one big feed-forward
block per layer, an MoE layer has many smaller **experts** (for example 64 to 384), and a small **router**
picks a few of them (for example 2 to 8) for each token.

**For programmers:**

```
token vector -> router -> top-k experts (e.g. 8 of 256) -> weighted sum of their outputs
```

> 📖 **The same idea, without code.** Each word-piece goes to a receptionist (the router), who sends it to the few specialists best suited to it, for example 8 out of 256. Their answers are blended together. The other 248 stay idle for that word-piece, which is why the model is fast for its size.

That is why MoE models are described with two numbers, for example **"1T total / 32B active"** or **"35B-A3B"**:

| | Total parameters | Active parameters (per token) |
|---|---|---|
| Determines | **Memory** needed (all experts must be loaded) | **Compute and speed** per token |
| Relates to | Knowledge capacity | Cost of each token |

Consequences:

- An MoE model with 300B total / 15B active has the knowledge capacity of a large model but **runs at about
  the speed and cost of a 15B dense model**, *if* you can fit all 300B in memory.
- That makes MoE great for providers (cheap per token at scale), and good for machines with lots of
  relatively slow memory (Macs with large unified memory). It is harder on consumer GPUs with small VRAM.
- Quality is usually somewhere between a dense model of the active size and one of the total size. A common
  rough estimate is the geometric mean: √(total × active).
- Experts are not neat topics ("the French expert"). Routing is learned and mostly token-level.

**Dense** models (all parameters used for every token) are still common at small sizes (1B to 32B), where
simplicity and memory efficiency matter more.

---

## 8. Limits, failure modes and the security angle

> 💡 **In plain words.** A **hallucination** is when the AI states something false with confidence, because it produces plausible text, not checked facts. **Prompt injection** is hidden instructions in a web page, email or document that trick an AI into doing something you did not ask: the AI version of phishing.

- **Hallucination:** the model produces plausible text, not verified facts. Grounding (search, documents,
  citations) and reasoning modes reduce it but do not eliminate it. Verify anything important.
- **Knowledge cutoff:** the weights stop at a date. Without tools, the model does not know newer events.
- **Context limits:** even with 1M-token windows, recall and reasoning degrade over very long inputs.
- **Non-determinism:** sampling and batching make outputs vary between runs.
- **Prompt injection:** the model cannot reliably tell instructions from data. Text in a web page, email or
  file can hijack an agent that has tools. This is the main security risk of agentic AI. Give agents the least
  privilege, and require human confirmation for irreversible actions.
- **Data handling:** whatever you send to an API leaves your machine. Check the provider's retention and
  training policies. A local open-weight model keeps data on your hardware.
- **Supply chain:** downloaded weights are data, but some formats (old pickle-based `.bin` / `.pt`) can execute
  code when loaded. Prefer **safetensors** or GGUF from known publishers.

---

## 9. Market snapshot (December 2026)

> **Last updated: 6 December 2026.** Model names, prices and rankings change monthly. Treat everything here
> as a dated snapshot, and refresh it with the checklist in section 12.

### 9.1 The big picture

> 💡 **In plain words.** A **closed** model can only be used through its maker's app or paid online service; you never get the model itself (ChatGPT, Claude, Gemini). An **open-weight** model is published as a file anyone can download and run on their own computer (DeepSeek, Qwen, Mistral). An **API** is how programs talk to an online service; developers pay per token.

- **Two camps.** *Closed (commercial)* models are only reachable through an API or app: weights stay private.
  *Open-weight* models publish the weights for download and self-hosting. "Open source" is usually a misnomer:
  the training data and code are rarely released, and licences range from fully permissive (MIT, Apache 2.0)
  to restricted (revenue thresholds, attribution, use bans).
- **Gap:** the best open-weight models trail the closed frontier by roughly **3 to 7 months** on aggregate
  indices (Epoch AI, Artificial Analysis). That is close enough that for many everyday tasks, open models are
  good enough at a fraction of the price.
- **Geography:** the closed frontier is American (Anthropic, OpenAI, Google, xAI). The open-weight frontier is
  mostly **Chinese** (Moonshot/Kimi, DeepSeek, Alibaba/Qwen, Z.ai/GLM, MiniMax, Xiaomi), with Mistral (France),
  Meta, NVIDIA, Google (Gemma) and OpenAI (gpt-oss) as Western open-weight providers.
- **Technical trends of 2026:** almost every large model is MoE; 1M-token context is common at the top;
  reasoning ("thinking") modes are standard; agentic coding and computer use are the main competitive
  battleground; model families come in tiers (a large flagship plus cheaper fast variants).

### 9.2 Commercial (closed) models

| Vendor | Current flagship family (Dec 2026) | Notes |
|---|---|---|
| **Anthropic** (Claude) | Claude Fable 5.2 (Nov 2026), Opus 5.5, Sonnet 5.5, Haiku 5.5 | Fable 5.2 led the Artificial Analysis index in early December. Strong in coding and agents. Largest share of enterprise API spend. |
| **OpenAI** (GPT, ChatGPT) | GPT-6.2 Astra and Sol (Nov 2026), GPT-6.1 Terra | Largest consumer user base (ChatGPT). Also publishes open-weight gpt-oss. |
| **Google** (Gemini) | Gemini 4 Neon, Hydrogen, Carbon (Oct to Nov 2026), Gemini 4 Live | Deep integration with Android, Workspace and Search. Also open-weight Gemma 4. |
| **xAI** (Grok) | Grok 4.7 (Sep 2026) | Bundled with X. |
| **Others** | Amazon (Ergo 1.0, Dec 2026), Meta (closed Muse Spark line), Microsoft (MAI) | Cloud providers also resell the models above (AWS Bedrock, Google Vertex, Azure). |

Why choose closed: best quality on the hardest tasks, no hardware to manage, polished apps and tools,
enterprise agreements (no training on your data, compliance).

### 9.3 Open-weight models

| Model (vendor, country) | Size (total / active) | Licence | Notes |
|---|---|---|---|
| **Kimi K3 / K3.1 Pro** (Moonshot, CN) | ~2.8T MoE (K3) | Custom Kimi licence | Top open model on aggregate indices; K3.1 Pro weights released Nov 4. |
| **DeepSeek V4 Pro / V4.1 Flash** (DeepSeek, CN) | 1.6T / 49B; Flash ~284 to 304B / 13B | MIT | Very cheap APIs; permissive licence. |
| **Qwen 3.8 / Qwen4** (Alibaba, CN) | Up to 2.4T / 95B; also 27B dense and 35B-A3B (Dec 4) | Apache 2.0 (most sizes) | Widest range of sizes; the default choice for local use. Top Qwen4-Max is API only. |
| **GLM-5.2 / 5.3** (Z.ai, CN) | 744B / 40B; 5.3-Flash 320B / 18B | MIT | Strong in coding. GLM-5.4 (Dec 2) open-weight status unconfirmed. |
| **Muse Spark Open** (Meta, US) | 816B / 42B | Muse Model License (restricted) | Oct 2026. Meta's return to open weights after replacing Llama with the closed Muse line. |
| **Mistral Large 4 / Small 4** (Mistral, FR) | Large 3 was 675B / 41B; Small 4 119B / 6.5B | Apache 2.0 | The European option; weights for Large 4 since Oct 29. |
| **Nemotron 3 Ultra** (NVIDIA, US) | 550B / 55B | NVIDIA open model licence | Also publishes training data and recipes, unusually open. |
| **gpt-oss-120b / 20b** (OpenAI, US) | 117B / 5B; 21B / 4B | Apache 2.0 | Aug 2025, still popular for local use (20b runs on a 16 GB machine). |
| **Gemma 4** (Google, US) | Small dense sizes (e.g. 12B) | Gemma licence | Good small models for laptops and phones. |

Why choose open: privacy (data never leaves your machine), offline use, no vendor lock-in, fine-tuning on
your own data, and far lower per-token prices from third-party hosts (often 5 to 30 times cheaper).
Costs: you need the hardware or a host, and you are a few months behind the frontier.

### 9.4 Prices (list API prices, USD per million tokens, input / output)

| Model | Price | Type |
|---|---|---|
| GPT-6.2 Astra | $8 / $40 | Closed |
| Claude Opus 5.5 | $4 / $20 | Closed |
| Gemini 4 Neon | $3 / $15 | Closed |
| GPT-6.2 Sol | $2 / $10 | Closed |
| Kimi K3.1 Pro | ~$2 / $10 (reported) | Open-weight |
| Mistral Large 4 | $0.70 / $2.10 | Open-weight |
| DeepSeek V4.1 Flash | $0.15 to 0.30 / $0.60 to 1.20 (off-peak / peak) | Open-weight |

Consumer apps (ChatGPT, Claude, Gemini) use subscriptions instead, typically about $20/month for the
standard tier and $100 to $250/month for heavy-use tiers.

### 9.5 Business side

- **Anthropic:** valued at $965B (May 2026 round). Filed an S-1 for an IPO (amended Nov 2, 2026): revenue of
  $17.0B in Q3 2026. Leads enterprise API spending (estimates from about 40% to 65% depending on the survey and
  the measure).
- **OpenAI:** reported $11B raise at about a $1.25T valuation (Nov 2026). Run-rate revenue of about $50B,
  mostly consumer ChatGPT subscriptions; still heavily loss-making.
- **Google, Meta, Microsoft, Amazon** fund AI from existing profits and spend hundreds of billions per year
  combined on datacenters. **NVIDIA** remains the main supplier of training hardware.
- **Chinese labs** compete mainly through open weights and low prices, despite US export limits on top GPUs.
- Note: revenue figures are not comparable one to one (Anthropic reports cloud resale gross, OpenAI net).

### 9.6 Practical takeaways for this household

- For hard work (coding, analysis, long documents): a closed frontier model through its app or API is still the
  best result per minute of your time.
- For private material (documents you would not upload) or offline use: run an open-weight model locally on
  the Mac. Open-source tools: **llama.cpp**, **Ollama**, **MLX** (Apple Silicon), and **Open WebUI** as a chat
  front end. Start with a Qwen or gpt-oss model that fits in about half your RAM at 4-bit.
- Licences matter if you build anything commercial on an open model: MIT and Apache 2.0 are simple, while the
  Meta, Kimi and Gemma licences have conditions.

### Sources for this snapshot

- Model release dates: [Opper model release tracker](https://opper.ai/model-releases), [LLM Stats updates](https://llm-stats.com/llm-updates)
- Open versus closed gap and prices: [shattered.io, 5 Dec 2026](https://shattered.io/open-weight-vs-closed-ai-models-27x-cheaper-input-gap-3-to-7-months-dec-5/)
- Open-weight sizes and licences: [Kingy AI shortlist](https://kingy.ai/news/best-open-weight-ai-models-in-2026-glm-5-2-vs-deepseek-v4-vs-kimi-k2-6-vs-qwen-vs-mistral/), [The New Stack on Muse Spark Open](https://thenewstack.io/meta-muse-spark-open/)
- Revenue and valuations: [Crypto Briefing](https://cryptobriefing.com/openai-revenue-stalls-anthropic-enterprise-share/), [FourWeekMBA](https://fourweekmba.com/ai-openai-anthropic-both-near-1-25t-only-one-files-revenue/), [SiliconANGLE, 6 Nov 2026](https://siliconangle.com/2026/11/06/openai-reportedly-raises-11b-in-new-funding-at-1-25t-valuation/), [Al Jazeera, 29 May 2026](https://www.aljazeera.com/economy/2026/5/29/anthropic-soars-to-965bn-valuation-leapfrogging-openai)
- Hardware prices (6.2): [Digital Applied buyer guide, Jun 2026](https://www.digitalapplied.com/blog/best-hardware-run-local-ai-models-2026-price-brackets-guide), [Compute Market on the DRAM shortage](https://www.compute-market.com/blog/dram-shortage-2026-gpu-prices-what-to-buy), [OpenClaw DC on used EPYC servers, Aug 2026](https://openclawdc.com/blog/epyc-server-cpu-inference-moe/), [Tom's Hardware on Strix Halo prices](https://www.tomshardware.com/desktops/mini-pcs/corsairs-strix-halo-ai-workstation-300-gets-even-more-expensive-amid-the-rampocalypse-ryzen-ai-max-395-flagship-now-sits-at-usd3-399), [Phoronix on the Ryzen AI Max+ PRO 495 Framework Desktop](https://www.phoronix.com/news/Framework-Desktop-Gorgon-Halo)
- Rankings to check when refreshing: [Artificial Analysis](https://artificialanalysis.ai), [LMArena](https://lmarena.ai), [Epoch AI](https://epoch.ai)

---

## 10. Glossary

| Term | Meaning |
|---|---|
| **Active parameters** | In an MoE model, the parameters actually used per token. Drives speed and cost. |
| **Agent** | An LLM in a loop that calls tools to reach a goal over many steps. |
| **Base model** | A pretrained model before instruction tuning; an autocomplete, not an assistant. |
| **Context window** | Maximum tokens (prompt + output) the model can attend to in one request. |
| **Distillation** | Training a smaller model to imitate a larger one's outputs. |
| **Embedding** | The vector representing a token (or a whole text, for search). |
| **Fine-tuning / LoRA** | Further training on specific data; LoRA trains small adapters only. |
| **Hallucination** | Confident, plausible, false output. |
| **Inference** | Running a trained model to produce output. |
| **KV cache** | Stored keys and values of earlier tokens, so they are not recomputed each step. |
| **MCP** | Model Context Protocol, an open standard for connecting tools and data to models. |
| **MoE** | Mixture of Experts: many sub-networks, only a few used per token. |
| **Open-weight** | Weights downloadable; not necessarily open source (data and code often withheld). |
| **Parameters (weights)** | The learned numbers inside the model. "8B" = 8 billion. |
| **Quantization** | Storing weights in fewer bits to save memory, with some quality loss. |
| **RAG** | Retrieval-Augmented Generation: search your documents, paste relevant parts into the prompt. |
| **Reasoning model** | A model trained (with RL) to think step by step in hidden tokens before answering. |
| **RLHF / DPO** | Training on human preferences between answers. |
| **System prompt** | Instructions placed before the conversation by the app or developer. |
| **Temperature** | Sampling randomness. |
| **Token** | The unit of text the model reads and writes, about 4 characters of English. |

---

## 11. Further reading: people, papers, podcasts and books

> 💡 **In plain words.** A starting list for going deeper, chosen to show **different views**: builders,
> sceptics, safety researchers, economists and writers. Nobody on it is always right, and several of them
> disagree with each other in public. That disagreement is the most useful part.

### 11.1 People to follow

| Person | Field and perspective | Where to start |
|---|---|---|
| **Andrej Karpathy** | Builder (ex-OpenAI, ex-Tesla). Best teacher of how LLMs work, from zero. | [YouTube: "Intro to Large Language Models" and "Zero to Hero"](https://www.youtube.com/@AndrejKarpathy) |
| **Geoffrey Hinton** | Pioneer of neural networks (Nobel Prize in Physics 2024). Now warns about the risks. | Interviews and lectures; his [Nobel lecture](https://www.nobelprize.org/prizes/physics/2024/hinton/lecture/) |
| **Yann LeCun** | Pioneer (Turing Award 2018). Argues LLMs alone will *not* reach human-level intelligence. | Talks on "world models"; [X / Threads @ylecun](https://x.com/ylecun) |
| **Yoshua Bengio** | Pioneer (Turing Award 2018). Leads international work on AI safety. | [yoshuabengio.org](https://yoshuabengio.org) |
| **Fei-Fei Li** | Computer vision (ImageNet). Human-centred AI. | Book *The Worlds I See* (2023) |
| **Demis Hassabis** | DeepMind founder (Nobel Prize in Chemistry 2024 for AlphaFold). AI for science. | Interviews; the documentary *The Thinking Game* |
| **Chris Olah** | Interpretability: looking inside models to see what they compute. | [transformer-circuits.pub](https://transformer-circuits.pub) |
| **Melanie Mitchell** | Complexity scientist. Careful, sceptical on "understanding" and benchmarks. | Book *Artificial Intelligence: A Guide for Thinking Humans*; [Substack](https://aiguide.substack.com) |
| **Gary Marcus** | Cognitive scientist. Leading critic of LLM hype and reliability. | [garymarcus.substack.com](https://garymarcus.substack.com) |
| **Emily M. Bender** | Linguist. Co-author of "Stochastic Parrots"; argues LLMs model form, not meaning. | Book *The AI Con* (2025, with Alex Hanna) |
| **Arvind Narayanan and Sayash Kapoor** | Princeton. Separate what AI can do from what is sold. | Book and newsletter [*AI Snake Oil*](https://www.aisnakeoil.com) |
| **Ethan Mollick** | Wharton. Practical use of AI at work and in education. | Book *Co-Intelligence*; [One Useful Thing](https://www.oneusefulthing.org) |
| **Stuart Russell** | Berkeley; co-author of the standard AI textbook. The control problem. | Book *Human Compatible* |
| **Simon Willison** | Independent developer. Hands-on testing, and the best writing on prompt injection. | [simonwillison.net](https://simonwillison.net) |
| **Sebastian Raschka** | Researcher and teacher. Clear technical summaries of new models. | [Ahead of AI](https://magazine.sebastianraschka.com); book *Build a Large Language Model (From Scratch)* |
| **Kate Crawford** | Researcher on the material and political cost of AI (labour, energy, data). | Book *Atlas of AI* |

### 11.2 Papers that shaped the field

Most are free to read. The technical ones are hard going; their abstracts and introductions are readable.

| Year | Paper | Why it matters |
|---|---|---|
| 1950 | Alan Turing, ["Computing Machinery and Intelligence"](https://doi.org/10.1093/mind/LIX.236.433) | Asks "Can machines think?" and proposes the imitation game (the Turing test). Very readable. |
| 1980 | John Searle, ["Minds, Brains, and Programs"](https://doi.org/10.1017/S0140525X00005756) | The "Chinese Room": following rules for symbols is not understanding. The classic argument behind "why it's not intelligent". |
| 1986 | Rumelhart, Hinton and Williams, ["Learning representations by back-propagating errors"](https://doi.org/10.1038/323533a0) | Backpropagation: how neural networks learn. |
| 2012 | Krizhevsky, Sutskever and Hinton, "ImageNet Classification with Deep Convolutional Neural Networks" (AlexNet) | The moment deep learning beat everything else. |
| 2017 | Vaswani et al., ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) | The transformer (section 3). |
| 2019 | Richard Sutton, ["The Bitter Lesson"](http://www.incompleteideas.net/IncIdeas/BitterLesson.html) | Short essay: methods that scale with compute beat human cleverness. Thought-provoking. |
| 2019 | François Chollet, ["On the Measure of Intelligence"](https://arxiv.org/abs/1911.01547) | Defines intelligence as efficiency at learning new skills, not stored skill. The best counterweight to benchmark hype. |
| 2020 | Kaplan et al., ["Scaling Laws for Neural Language Models"](https://arxiv.org/abs/2001.08361) | Why bigger models predictably get better. |
| 2020 | Brown et al., ["Language Models are Few-Shot Learners"](https://arxiv.org/abs/2005.14165) (GPT-3) | Scale alone produced surprising abilities. |
| 2021 | Bender, Gebru et al., ["On the Dangers of Stochastic Parrots"](https://doi.org/10.1145/3442188.3445922) | The critical view: cost, bias, and fluent text without meaning. |
| 2022 | Ouyang et al., ["Training language models to follow instructions with human feedback"](https://arxiv.org/abs/2203.02155) (InstructGPT) | The RLHF recipe behind ChatGPT (section 4.4). |
| 2022 | Bai et al., ["Constitutional AI"](https://arxiv.org/abs/2212.08073) | Training behaviour from written principles instead of only human ratings. |
| 2025 | DeepSeek-AI, ["DeepSeek-R1"](https://arxiv.org/abs/2501.12948) | Open recipe for reasoning via reinforcement learning (section 4.5). |

### 11.3 Podcasts and video

| Podcast | Host | Why |
|---|---|---|
| [**Hidden Forces**](https://podcasts.apple.com/podcast/id1205359334) | Demetri Kofinas | The forces behind markets, technology, politics and society. Long interviews that put AI in its economic and political context. |
| [**Dwarkesh Podcast**](https://www.dwarkesh.com) | Dwarkesh Patel | Deep, well-prepared interviews with lab leaders and researchers. |
| [**Machine Learning Street Talk**](https://www.youtube.com/@MachineLearningStreetTalk) | Tim Scarfe | Technical and philosophical; many sceptics and theorists. |
| [**Latent Space**](https://www.latent.space) | swyx and Alessio Fanelli | For builders and engineers: what is working now. |
| [**Hard Fork**](https://www.nytimes.com/column/hard-fork) | Kevin Roose and Casey Newton | Weekly tech news, easy listening. |
| [**Your Undivided Attention**](https://www.humanetech.com/podcast) | Center for Humane Technology | The social and ethical side of technology and AI. |
| [**Lex Fridman Podcast**](https://lexfridman.com/podcast) | Lex Fridman | Very long conversations with many of the people above. |
| [**3Blue1Brown: Neural networks**](https://www.3blue1brown.com/topics/neural-networks) | Grant Sanderson | The best visual explanation of neural networks and transformers. |

### 11.4 Books of interest, including fiction

| Book | Why read it in an AI context |
|---|---|
| George Orwell, [*1984*](https://en.wikipedia.org/wiki/Nineteen_Eighty-Four) (1949) | Surveillance, control of information and of language itself. More relevant when machines can watch, write and rewrite at scale. Public domain in the EU since 2021: [free text at Project Gutenberg Australia](https://gutenberg.net.au/ebooks01/0100021.txt). |
| Aldous Huxley, [*Brave New World*](https://en.wikipedia.org/wiki/Brave_New_World) (1932) | The opposite warning to *1984*: control through comfort and distraction, not fear. |
| Isaac Asimov, *I, Robot* (1950) | The Three Laws of Robotics, and stories about why rules for machines fail in unexpected ways. |
| Kazuo Ishiguro, *Klara and the Sun* (2021) | An artificial companion seen from the inside. Quiet and moving. |
| Douglas Hofstadter, *Gödel, Escher, Bach* (1979) | How meaning and minds might arise from simple rules. Demanding, and a classic. |
| Shoshana Zuboff, *The Age of Surveillance Capitalism* (2019) | How personal data became the raw material of the tech economy. |
| Daron Acemoglu and Simon Johnson, *Power and Progress* (2023) | Who gains from new technology, from history to AI. |
| Brian Christian, *The Alignment Problem* (2020) | How hard it is to make AI do what we actually mean. Very readable. |
| Nick Bostrom, *Superintelligence* (2014) | The original long-term risk argument. |
| Mustafa Suleyman, *The Coming Wave* (2023) | An industry insider (DeepMind, Microsoft) on containing powerful technology. |

---

## 12. How to update this document

Part A (sections 1 to 8) changes rarely; review it once a year. Part B (section 9) should be refreshed
every 3 to 6 months or after a big launch:

1. Change the "last updated" date at the top and in section 9.
2. Check the current leaders on Artificial Analysis and LMArena, and a release tracker for the last few months.
3. Update the tables in 9.2 (closed), 9.3 (open-weight) and 9.4 (prices). Remove superseded models.
4. Update 9.5 (funding, revenue, IPOs) from recent news.
5. Re-check the open versus closed gap estimate in 9.1.
6. Re-check the prices in 6.2 and add a row for the new year to the hardware table in 6.6.
7. Add a line to the changelog below.

### Changelog

| Date | Change |
|---|---|
| 2026-12-06 | First version. |
| 2026-12-06 | Added 1.1, a short history from Prolog and expert systems to ChatGPT. |
| 2026-12-10 | Added 6.6, what a powerful home PC could run each year from 2018 to 2026. |
| 2026-12-18 | Portuguese (pt/) and Romanian / Moldovan (ro/) translations added, with PDFs. |
| 2026-12-18 | Published on GitHub; link to the latest version added to the credits. |
| 2026-12-18 | Credits shortened; licence CC BY 4.0. |
| 2026-12-18 | Added Credits. |
| 2026-12-18 | 6.6: estimated total machine cost per year, capped at about $2,000 (2022, 2025 CPUs and the 2025 Mac stepped down). |
| 2026-12-18 | Pyramid: added a "To Be Defined" placeholder layer below the capstone for proportion. |
| 2026-12-18 | Pyramid: eye back inside the capstone, with ASCII rays for the glow. |
| 2026-12-11 | 6.6: system RAM halved on PCs and Macs (one step down); CPUs and GPUs unchanged. |
| 2026-12-11 | 6.6 rebuilt with realistic machines: CPU and GPU one step below the top (~80%), typical RAM; top models shown in brackets. |
| 2026-12-11 | Removed the years-of-$20-subscription column from 6.2a and 6.2b (6.2d keeps the comparison). |
| 2026-12-11 | 6.2: model year column; M2, M4 and M6 MacBooks, AM4 and AM5 gaming PCs, CPUs at ~80% of the top; used servers restored next to new ones; M5 Ultra corrected. |
| 2026-12-11 | 6.2 reworked: complete new systems at full price (nothing assumed owned), years-of-subscription column, new-hardware server rows, and 6.2d local vs a $20 subscription (incl. agents such as OpenClaw). |
| 2026-12-11 | Added section 11, further reading: people, papers, podcasts (incl. Hidden Forces) and books (incl. *1984*). |
| 2026-12-11 | Opened the primer to all readers: new title, "Short summary of AI and why it's not intelligent", and a plain-words twin for every code example. |
| 2026-12-11 | Pyramid redrawn: sloped sides, eye as its own layer, empty top. |
| 2026-12-11 | Added the AI pyramid diagram in section 1 and "In plain words" boxes for non-technical readers. |
| 2026-12-10 | Switched 6.2 to launch prices for consistency; street prices noted above the tables. |
| 2026-12-10 | Rebuilt 6.2 as home lab and small server tables with prices, $ per GB, speed and power, plus running cost vs API (6.2c). Updated the 2026 row in 6.6 for the memory shortage. |

---

## 13. Credits

- **Author and editor:** Jorge Neto Valente (WhatsApp: @jorginhovalente)
- **Written with:** Claude Opus 5.5 (Anthropic)
- **Latest version:** <https://github.com/JorgeValente/ai-primer> (Markdown, PDF and translations). If you have a
  printed or PDF copy, check there for updates.
- **Errors:** any errors, simplifications and estimates (especially prices and speeds) are the author's own.
  Feedback and corrections are very welcome: please point out anything wrong.
- **Licence:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Share and adapt freely, with credit to the author.
