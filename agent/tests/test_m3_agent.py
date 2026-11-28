from agent import build_agent

TURNS = ["My supplier gave me a cheque that bounced; I am reading section 489F of the Pakistan Penal Code, 1860.",
         "He has stopped answering my calls.",
         "Please keep your answer short.",
         "Has the provision I mentioned been amended, and in which year?"]


def run(memory):
    bot = build_agent(memory=memory, backend="mock")
    bot.reset("s")
    return bot, [bot.respond("s", i, u) for i, u in enumerate(TURNS, 1)]


def test_m3_runs_inside_the_langgraph_agent():
    bot, out = run("M3")
    ans, info = out[-1]
    assert bot.memory.code == "M3"
    assert "PPC-489F" in info["allowed_ids"]          # memory makes the section "seen"
    assert info["mem_tokens"] > 0
    assert "PPC-489F" in info["retrieved"]           # the hint steered BM25 to the section


def test_switching_off_to_m0_changes_nothing_else():
    bot0, out0 = run("M0")
    bot3, _ = run("M3")
    assert bot0.memory.code == "M0" and len(out0) == 4
    assert type(bot0) is type(bot3) and type(bot0.retriever) is type(bot3.retriever)
