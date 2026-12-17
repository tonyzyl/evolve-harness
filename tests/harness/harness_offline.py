"""Deterministic, picklable LLM stand-in for real worker tests; never billed."""
import asyncio
from functools import partial
import re

from evolve_harness.llm import config as llm_config
from evolve_harness.llm.openrouter import ModelOutputError

SPEC = "toy_problem.problem:PROBLEM"
INITIAL = 'def features(x):\n    terms = [x]\n    return [f"t{i}" for i in range(len(terms))], terms\n'
TERMS = ("x * x", "__import__('math').sin(2 * x)", "x ** 3", "__import__('math').cos(2 * x)", "abs(x)")


class OfflineLLM:
    """Initialization returns INITIAL; each proposal appends the next term to the parent.

    After each rejected reply it skips one more term, unless the model is "offline-repeat".
    """
    def __init__(self, config, **kwargs):
        self.model = config.name

    def rejections(self, messages):
        return 0 if self.model == "offline-repeat" else len(messages) // 2

    async def generate_with_context(self, system_message="", messages=None, **kwargs):
        if self.model == "offline-hang":
            await asyncio.sleep(60)
        if self.model == "offline-provider-down":
            raise RuntimeError("OpenRouter request failed (APIConnectionError, status=None)")
        if self.model == "offline-truncated":
            raise ModelOutputError("OpenRouter response was truncated at the token limit")
        text = messages[-1]["content"]
        if "Design the first" in text:
            return f"<design_rationale>Start from the raw input only.</design_rationale>\n```python\n{INITIAL}```"
        # Diff context lines carry a prefix, so only the Current Program matches.
        # It is in the first message; later turns are rejected replies and their rejections.
        line = re.search(r"^    terms = \[.*\]$", messages[0]["content"], re.MULTILINE)[0]
        index = line.count(",") + self.rejections(messages)
        new = line[:-1] + f", {TERMS[index]}]" if index < len(TERMS) else line
        rationale = f"<design_rationale>Add term {index + 1} as a hypothesis.</design_rationale>\n"
        opening = messages[0]["content"]
        if "# Response Format\nReturn the complete replacement" in opening:
            parent = opening.split("# Current Program\n```python\n", 1)[1].split("\n```", 1)[0]
            return rationale + f"```python\n{parent.replace(line, new)}\n```"
        return rationale + f"<<<<<<< SEARCH\n{line}\n=======\n{new}\n>>>>>>> REPLACE"

    async def generate(self, prompt, **kwargs):
        return await self.generate_with_context(messages=[{"content": prompt}], **kwargs)


class OfflineDrawsLLM(OfflineLLM):
    """Like OfflineLLM, but first-program draw k adds the first k terms, so each island starts from its own program.

    The counter is per process; first-program requests are all made in the campaign process. Draws listed in
    ``invalid`` return no program.
    """
    draws, invalid = 0, ()

    async def generate_with_context(self, system_message="", messages=None, **kwargs):
        if "Design the first" not in messages[-1]["content"]:
            return await super().generate_with_context(system_message, messages, **kwargs)
        index, OfflineDrawsLLM.draws = OfflineDrawsLLM.draws, OfflineDrawsLLM.draws + 1
        if index in OfflineDrawsLLM.invalid:
            return "No program in this draw."
        code = INITIAL.replace("terms = [x]", "terms = [" + ", ".join(["x", *TERMS[:index]]) + "]")
        return f"<design_rationale>Draw {index}.</design_rationale>\n```python\n{code}```"


LEAGUE_SPEC = "league_problem.problem:PROBLEM"
LEAGUE_INITIAL = "PLAN = [0]\n\n\ndef move(history):\n    return PLAN[len(history) % len(PLAN)]\n"
PLAN_MOVES = (1, 1, 2, 0, 2, 1)


class OfflineLeagueLLM(OfflineLLM):
    """Initialization returns LEAGUE_INITIAL; each proposal extends the parent's move cycle."""
    async def generate_with_context(self, system_message="", messages=None, **kwargs):
        text = messages[-1]["content"]
        if "Design the first" in text:
            return f"<design_rationale>Cycle through a fixed plan.</design_rationale>\n```python\n{LEAGUE_INITIAL}```"
        line = re.search(r"^PLAN = \[.*\]$", messages[0]["content"], re.MULTILINE)[0]
        index = line.count(",") + self.rejections(messages)
        new = line[:-1] + f", {PLAN_MOVES[index]}]" if index < len(PLAN_MOVES) else line
        return (f"<design_rationale>Extend the cycle to {index + 2} moves.</design_rationale>\n"
                f"<<<<<<< SEARCH\n{line}\n=======\n{new}\n>>>>>>> REPLACE")


class OfflineLeagueDrawsLLM(OfflineLeagueLLM):
    """Like OfflineLeagueLLM, but first-program draw k plans k more moves, so each island starts from its own program.

    Draws listed in ``invalid`` return no program.
    """
    draws, invalid = 0, ()

    async def generate_with_context(self, system_message="", messages=None, **kwargs):
        if "Design the first" not in messages[-1]["content"]:
            return await super().generate_with_context(system_message, messages, **kwargs)
        index, OfflineLeagueDrawsLLM.draws = OfflineLeagueDrawsLLM.draws, OfflineLeagueDrawsLLM.draws + 1
        if index in OfflineLeagueDrawsLLM.invalid:
            return "No program in this draw."
        code = LEAGUE_INITIAL.replace("PLAN = [0]", "PLAN = " + str([0, *PLAN_MOVES[:index]]))
        return f"<design_rationale>Draw {index}.</design_rationale>\n```python\n{code}```"


def offline_config(path=llm_config.DEFAULT_CONFIG, *, usage_directory=None, session_id=None, client=OfflineLLM):
    """The real profile loader, with each client factory replaced by an offline client."""
    config = llm_config.load_llm_config(path, usage_directory=usage_directory, session_id=session_id)
    for model in config.llm.models + config.llm.evaluator_models:
        model.init_client = partial(client, **model.init_client.keywords)
    return config
