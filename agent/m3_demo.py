"""Run the three MEMORY.md example conversations and print what M3 holds after every turn.

    python -m agent.m3_demo                     # mock backend: memory contents only
    python -m agent.m3_demo --backend openai    # real model answers (same pinned model)
    python -m agent.m3_demo --backend hf        # real model answers on a GPU (Colab)
Writes a trace to traces/M3DEMO_<time>.jsonl.
"""
from __future__ import annotations

import argparse
import time

from agent import build_agent
from harness.tracing import Tracer

EXAMPLES = {
    "1-normal": [
        "My supplier gave me a cheque for Rs. 300,000 that bounced; I am reading section 489F of the "
        "Pakistan Penal Code, 1860.",
        "The cheque was dishonoured on 10 May 2001.",
        "He has stopped answering my calls.",
        "Was the section I mentioned already in the Code when my cheque bounced, and which law added it?",
    ],
    "2-correction": [
        "Someone took my mobile phone from my shop on 3 March 2025.",
        "I know who did it. It was my neighbour.",
        "Sorry, it was 5 March, not 3 March. And it was my cousin, not my neighbour.",
        "Based on what I told you, which section of the Pakistan Penal Code, 1860 covers this?",
    ],
    "3-failure": [
        "Yesterday my landlord locked me out of the flat I rent.",
        "It is about the part of the property law on a tenant who stays on after the lease ends.",
        "Which section applies and has it been amended?",
    ],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="mock")
    p.add_argument("--adapter-path", default=None)
    a = p.parse_args()
    tracer = Tracer(f"M3DEMO_{time.strftime('%Y%m%d-%H%M%S')}", "traces")
    bot = build_agent("M3", a.backend, a.adapter_path, tracer=tracer)
    for sid, turns in EXAMPLES.items():
        print(f"\n================ Example {sid} ================")
        bot.reset(sid)
        for i, msg in enumerate(turns, 1):
            ans, info = bot.respond(sid, i, msg)
            after = bot.memory.read(sid, msg, bot.cfg["context"]["memory_budget_tokens"], bot.backend.count_tokens)
            print(f"\n[turn {i}] USER: {msg}")
            print("  MEMORY AFTER THIS TURN:\n    " + (after.text.replace("\n", "\n    ") or "(empty)"))
            print("  RETRIEVAL HINT: " + (after.retrieval_hint or "(none)"))
        print("  RETRIEVED FOR LAST TURN: " + ", ".join(info["retrieved"]))
        print("\n  FINAL ANSWER:\n    " + ans.display().replace("\n", "\n    "))
    tracer.close()
    print(f"\ntrace written to {tracer.path}")


if __name__ == "__main__":
    main()
