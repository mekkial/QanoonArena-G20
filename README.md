# QanoonArena G20: a legal chatbot that remembers

A chatbot for questions about Pakistani law. It remembers what you said earlier in the conversation, follows your
corrections, and checks its own citations before it answers.

![Replay: without memory the bot loses the first message; with memory it finds the right section](report/demo.gif)

**▶ [Download the full film, with sound](report/film.mp4?raw=true)** (86 seconds, 8 MB)

*A replay of recorded answers and memory contents from our runs.*

> **Not legal advice.** This is a student research prototype.

## Result

Adding our memory raised the practice score from **55.8 to 89.8** out of 100, on the same 4B model.

| Version | Score | Accuracy | Citation F1 | Memory recall | Tokens per turn |
| --- | --- | --- | --- | --- | --- |
| Base model | 55.84 | 0.58 | 0.49 | 0.19 | 1,693 |
| **Base model + our memory** | **89.81** | **0.86** | **0.89** | **0.90** | **1,416** |
| Fine-tuned | 49.73 | 0.51 | 0.47 | 0.00 | 1,599 |
| Fine-tuned + our memory | 88.92 | 0.84 | 0.90 | 0.84 | 1,386 |

- **Memory:** +36.7 points (95% interval +29.8 to +43.4).
- **Fine-tuning:** −3.4 points (−7.3 to +0.3). It did not help.

Each number is the mean of three seeds on the course's practice set. We looked at that set while building the memory
rules, so expect lower scores on unseen questions. Full analysis: [report/section.pdf](report/section.pdf).

## How it works

```mermaid
flowchart LR
    U[User message] --> R[Read memory]
    R --> S[Search statutes<br/>and judgments]
    S --> G[Qwen3-4B writes<br/>an answer]
    G --> C{Were the cited<br/>sources seen?}
    C -->|Yes, or nothing cited| A[Answer with<br/>checked sources]
    C -->|None of them| N[I am not sure]
    A --> W[Write memory]
    N --> W
    W -.->|next turn| R
```

- **Memory graph.** Dates, people, statute sections and court cases become a graph for each conversation. It is built
  by rules, so it makes no extra model calls.
- **Corrections.** "Sorry, it was 5 March, not 3 March" retires the old date and tells the model not to use it.
- **Law over time.** For each section you name, it looks up the amendment dates and compares them with your dates.
- **Only your words are stored.** The bot's own answers never enter the memory, so a wrong answer can't become a "fact".
- **Citation check.** Sources the bot did not actually see are removed. If none are left, it says it is not sure.

Details and examples: [MEMORY.md](MEMORY.md). Fine-tuning: [MODEL_CARD.md](MODEL_CARD.md).

![Dashboard comparing the four versions](report/dashboard.png)

Every step of every answer is traced. Here, the memory read for one question, in Arize Phoenix:

![A trace showing what the memory held for one question](report/phoenix_screenshots/3_M3+A1_DEV-T4-0080_turn5_memory_read.png)

## Who did what

- **Mekkial Bilal:** memory design, code and tests; the fine-tuning notebook and run; the citation-checker policy;
  dashboard, regression test and trace import.
- **Ahmed Siddiqui:** most of the evaluation runs, reproducibility and extra experiments, trace exports, integration.
- **Zarpash Nasim:** the memory demo and latency runs, most of the error labels, the report's Results and Analysis.

The course provided the evaluation harness, retriever, prompt, model choice and practice questions (`harness/`).

## Run it

You can recompute the results table without a GPU or the law documents:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install "langgraph>=0.4,<2" pyyaml "networkx>=3" pytest
python -m harness.summarize --group G20 --split dev
```

The chatbot and the 71 tests also need the course's law documents in `harness/corpus/`, which we may not share.
With them in place:

```bash
python -m pytest                      # tests
python -m agent.m3_demo               # shows the memory after every message, no GPU
pip install -r requirements.txt       # then, for the real model on a GPU:
python scripts/chat.py --memory M3
```

The course's original instructions are in [STARTER_KIT.md](STARTER_KIT.md).

## Limits

- The memory misses relative dates such as "yesterday", and sections described only in words.
- The model can still misread a correct memory. Our three worked examples in [MEMORY.md](MEMORY.md) include such errors.
- The citation check confirms that the bot saw a source, not that the source supports the answer.

---

> **About this copy.** Group G20's work for AI-4016 Assignment 3 (QanoonArena). To respect the course rules, this
> repository does **not** include the law documents (`harness/corpus/`, supplied by the course) or our answers to the
> secret test. Without the documents, the tests and evaluation scripts need the course's corpus placed in
> `harness/corpus/` to run. Our report is `report/section.pdf`; our results are in `results/`.
