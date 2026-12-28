"""The research agent: read, look at the code, implement, check, report. Every stage can be replaced from setup.toml.

python pipeline.py              runs setup.toml
python pipeline.py input=2508.20324 budget_usd=0.40    changes some choices
"""
import asyncio, json, re, statistics, sys, time, tomllib
from pathlib import Path

import context
from agents import SAFETY, Chat, agent, bad_claims, limited, parse
from coders import CODERS
from llm import RUN, Meter, model
from sources import Library, Live, arxiv_id
from workspace import Workspace

ROOT, SEEDS = Path(__file__).parent, (0, 1, 2)
# Every choice, with what we measured. The page shows these notes, so nobody picks an option thinking that it was tested.
OPTIONS = {
    "task": {"paper": "read a paper, study its code, implement it and report", "research": "answer a question from arXiv papers and GitHub", "finance": "answer a question from SEC company filings"},
    "model": {"deepseek": "DeepSeek V4.1 Flash. Measured: 78.3% on 100 questions", "gemma": "Gemma 4 E4B without training. Measured: 35.0% on 30 linked questions. Needs a GPU server"},
    "search": {"parallel": "up to 4 searches in one call. Measured: 78.3%, 23.2 searches", "react": "one search at a time. Measured: 67.0%, 10.0 searches"},
    "coder": {"loop": "our own simple loop. Measured without thinking: 12 of 28 coding tasks", "opencode": "OpenCode 1.19.6. Measured without thinking: 10 of 28", "pi": "Pi 1.10.0. Measured without thinking: 12 of 28"},
    "thinking": {"off": "the model answers directly", "code": "it thinks before it plans and writes code. Measured: 16 of 28 coding tasks, against 12 without thinking"},
    "context": {"summary": "the coder gets the notes of the reader and of the code analyst. Measured: 37 of 56 coding tasks, 10.0 calls", "pack": "the coder also gets the exact lines of the paper and the code that decide each step. Measured: 37 of 56, 6.2 calls, same price"},
    "checker": {"hidden_tests": "tests that the coder never sees", "none": "no tests: the report says that nothing was checked"},
}
CLAIMS = '"claims": [{"claim": "<one fact>", "doc": "<document id>", "quote": "<exact words copied from that document, 5 to 30 words, without formulas>"}]'


def load_setup(**changes):
    s = {**tomllib.loads((ROOT / "setup.toml").read_text()), **changes}
    for k, allowed in OPTIONS.items():
        if s[k] not in allowed: raise ValueError(f"{k} = {s[k]!r}: choose one of {', '.join(allowed)}")
    s["budget_usd"], s["send_back"] = float(s["budget_usd"]), int(s["send_back"])
    if not str(s["input"]).strip(): raise ValueError("write an arXiv id or a question")
    if s["task"] == "paper" and not arxiv_id(str(s["input"])) and not (str(s["input"]).lower().endswith(".pdf") and Path(s["input"]).expanduser().is_file()): raise ValueError("the paper task needs an arXiv id, such as 2505.17612, or a PDF of this computer")
    return s


def the_model(name):
    if name == "gemma":
        import gpu
        return gpu.local("google/gemma-4-E4B-it", False)
    return model().model_copy(update={"max_tokens": 16000})


class Run:
    """One run: its setup, budget, events and what each stage left for the next."""
    def __init__(self, setup, say=None, attempt=1):
        self.setup, self.say_to, self.library, self.events, self.stages, self.start = setup, say, Library(), [], {}, time.time()
        self.meter = Meter(f"pipeline/{setup['task']}", attempt, setup["budget_usd"]); RUN.set(self.meter); self.llm = the_model(setup["model"]); self.thinking = 6000 if setup["thinking"] == "code" else 0

    def say(self, stage, text):
        self.events.append({"at": round(time.time() - self.start, 1), "stage": stage, "text": text, "usd": round(self.meter.usd, 5)})
        if self.say_to: self.say_to(self.events[-1])

    async def stage(self, name, work):
        before, t = self.meter.usd, time.time(); self.say(name, "started")
        try: return await work
        finally:
            s = self.stages.setdefault(name, {"usd": 0, "seconds": 0}); s["usd"] += self.meter.usd - before; s["seconds"] += time.time() - t
            self.say(name, f"finished in {time.time() - t:.0f} s")

    def talk(self, name, instruction, tools=(), thinking=0): return Chat(agent(name, self.llm, f"{instruction}\n{SAFETY}", tools, thinking))


async def ask(chat, text, needs, turns=2, check=lambda r: []):
    """Asks for one JSON object, and gives the model two chances to fix what the code finds wrong."""
    result = parse(await chat.ask(text, turns))
    for _ in range(2):
        bad = ([f"the final JSON object is missing or has no {k}" for k in needs if not (result or {}).get(k)]) or check(result)
        if not bad: return result
        try: result = parse(await chat.ask("Fix these problems and give the full JSON object again:\n- " + "\n- ".join(map(str, bad[:12])), 6)) or result
        except RuntimeError as e:
            if "LlmCallsLimit" not in str(e): raise
            break  # it kept searching: what it had stays, and the code drops the claims without a true quote
    if not result or any(not result.get(k) for k in needs): raise RuntimeError(f"the model did not give {', '.join(needs)}")
    return result


def keep_true(result, tools):
    """Drops every claim whose quote is not in its document. Returns how many were dropped."""
    claims = [c for c in result.get("claims") or [] if isinstance(c, dict)]
    result["claims"] = [c for c in claims if not bad_claims({"answer": "x", "claims": [c]}, tools)]; return len(claims) - len(result["claims"])


async def read(run):
    """The reader sees the whole paper in its own context. The other stages only get its summary."""
    d = await run.library.paper(str(run.setup["input"])); tools = Live(run.library); run.say("read", f"{d['title']}: {len(d['text'].split()):,} words")
    if d["text"].startswith("This text was read from a PDF"): run.say("read", d["text"].split(" Do not trust")[0])
    chat = run.talk("reader", f"""You read a scientific paper for an engineer who will implement it. Read the method and the appendices, not only the abstract.
Finish with one JSON object and nothing after it:
{{"answer": "<what the paper proposes, one sentence>", "problem": "<what it solves>", "method": ["<each step of the method, precise enough to write code, with its formulas in plain text>"],
"recipes": [{{"result": "<a number that the paper reports>", "how": "<the data, model, method and settings that produced it>"}}], "limits": ["<what the paper does not solve>"], "learned": ["<an idea that is useful beyond this paper>"], {CLAIMS}}}
Give 6 to 10 claims: the key points of the paper, each with its quote. Leave out what you are not sure about.""")
    result = await ask(chat, f"Document id: {d['doc']}\nTitle: {d['title']}\n\n{d['text']}", ("answer", "method", "claims"), check=lambda r: bad_claims(r, tools))
    if n := keep_true(result, tools): run.say("read", f"{n} claims dropped: their quote is not in the paper")
    links = sorted(set(re.findall(r"github\.com/([\w.-]+/[\w.-]+)", d["text"]))); return {**result, "title": d["title"], "url": d["url"], "date": d["date"], "start": d["text"][:3000], "links": [l.rstrip(".") for l in links]}


async def look(run, paper):
    """The code analyst: finds the repository and says where each idea of the paper is, and what is different."""
    tools = Live(run.library, 18, lambda text: run.say("look at the code", text))
    chat = run.talk("code_analyst", f"""You study the public code of a paper for an engineer who will implement the method.
Find the repository of the authors, or another implementation if they have none, and say in the answer which of the two it is: it is of the authors only if the paper links it. A README that says "implementation of the paper" does not prove it: then say that the authors are not confirmed.
Then list its files and open the ones that implement the method. Skip data, plots and copied libraries. Say which file implements each step, and what the code does that the paper does not say, or does differently.
If there is no repository, say so in "answer" and leave the lists empty.
Finish with one JSON object and nothing after it:
{{"answer": "<what the repository contains, two sentences>", "repo": "<owner/name or empty>", "license": "<license or unknown>", "map": [{{"idea": "<step of the method>", "file": "<path>", "how": "<how the code does it>"}}], "differences": ["<paper against code>"], {CLAIMS}}}
Every claim is about the code and quotes a file that you opened. Give 3 to 6.""", limited(tools, "search_repos", "repo_files", "open_file"))
    result = await ask(chat, json.dumps({"title": paper["title"], "arxiv": paper["url"], "links_in_the_paper": paper["links"], "method": paper["method"]}, ensure_ascii=False), ("answer",), 22, lambda r: bad_claims(r, tools) if r.get("repo") else [])
    if n := keep_true(result, tools): run.say("look at the code", f"{n} claims dropped: their quote is not in the file")
    run.say("look at the code", f"{result.get('repo') or 'no repository'}, {sum(l['tool'] == 'open' for l in tools.log)} files opened"); return result


async def beside_the_point(run, paper, spec):
    """Compares the plan with the start of the paper, where the authors say what is new. Returns what is wrong, or None."""
    chat = run.talk("plan_judge", """Somebody will test the main idea of a paper with a tiny experiment. You read the title and the start of the paper, and the plan. You decide if the plan tests the MAIN idea.
First write the main idea: what the authors present as their contribution, the thing that the title names. A paper often has extra tricks that help the main idea. An experiment about only one of those tricks does not test the main idea.
A tiny or synthetic version is fine, and a plan can test one central claim about the main idea.
Reply with one JSON object: {"ok": true, "main_idea": "<one sentence>", "plan_tests": "<what differs between the method and the baseline of the plan>", "same": true or false, "why": "<one sentence>"}""")
    r = parse(await chat.ask(json.dumps({"title": paper["title"], "start_of_the_paper": paper["start"], "proposes": paper["answer"], "plan": {k: spec.get(k) for k in ("answer", "experiment", "compare", "simplified")}}, ensure_ascii=False), 2)) or {}
    return f"The main idea of the paper is: {r.get('main_idea')} The plan only tests: {r.get('plan_tests')} {r.get('why')}" if r.get("same") is False else None


FAIR = {  # what we learned to ask from the comparisons that were not fair. Every "no" goes back to the architect
    "unseen_test": "Are the test examples kept out of the training AND of the choice of settings, and are there enough different examples for that? If the task has only a few possible inputs, the answer is no.",
    "own_settings": "Does each side choose its own best settings from the same number of candidates, looking only at validation data? One value given to both sides is a no when that setting acts differently in each side, such as a decay, a learning rate or a weight of the loss.",
    "same_information": "Do both sides learn from the same information? It is a no if one side sees right answers, tools or facts that the other never gets, unless that is exactly what the paper compares.",
    "same_effort": "Do both sides have the same model, data size, training steps and tries when they answer, except for the one thing that the paper changes?",
    "learnable": "Can a tiny model learn this task in seconds, so that the baseline is clearly better than guessing and still has room to improve?",
    "can_fail": "Must each side really learn something to score well? It is a no if a tool or the environment gives the right answer whatever the model does, or if the right action is the same for every example, because then the score is decided before the training.",
    "right_measure": "Does the compared number say how well the task is done on the test examples? It is a no if it is a side effect that the method changes by construction, such as the size of its weights.",
}


async def unfair_plan(run, paper, spec):
    """Asks the fixed questions about the plan before anybody writes code. Returns the problems."""
    chat = run.talk("fairness_judge", f"""You decide if a small experiment is a fair comparison, before anybody writes its code. You read the main idea of the paper and the plan. Answer each question from the words of the plan only. What the plan does not say is a "no".
{chr(10).join(f"- {k}: {q}" for k, q in FAIR.items())}
A small or synthetic experiment is fine, and it is fine if the method may lose.
Reply with one JSON object that has every question: {{"ok": true or false, "questions": {{"<question>": {{"plan_says": "<its words, or nothing>", "verdict": "yes" or "no", "fix": "<the smallest change to the plan>"}}}}}}""")
    said = lambda r, k: ((r or {}).get("questions") or {}).get(k)
    r = await ask(chat, json.dumps({"paper": paper["answer"], "plan": {k: spec.get(k) for k in ("answer", "experiment", "data", "settings", "results", "compare", "simplified")}}, ensure_ascii=False), ("questions",),
                  check=lambda r: [f"answer the question {k}" for k in FAIR if not isinstance(said(r, k), dict) or str(said(r, k).get("verdict")).lower() not in ("yes", "no")])
    return [f"{k}: {FAIR[k]} The plan says: {a.get('plan_says')} Fix: {a.get('fix')}" for k in FAIR if str((a := said(r, k) if isinstance(said(r, k), dict) else {}).get("verdict")).lower() != "yes"]  # no answer is not a yes


async def specify(run, paper, code, pack=None):
    """The contract between who writes the code and who tests it. Both see this and not each other."""
    chat = run.talk("architect", """You decide how to implement the core of a paper as a small and honest experiment. You do not write the code.
Choose the ONE claim of the paper that a tiny experiment can really test, and leave the rest out. The best plan is the simplest one that somebody can write in 150 lines per file and that surely finishes.
Limits: Python with numpy, scipy, scikit-learn, pandas and torch, no network, 1 CPU core, 1.5 GB of memory, 40 seconds for the experiment, with the choice of settings included. So the data is synthetic and made in code, and any model is tiny. Keep the real mechanism of the paper: do not replace it with random numbers that imitate its results. The task must be easy enough for a tiny model to learn part of it, and the baseline must be able to solve it too, so that both can win. The method and the baseline differ in ONE thing only, the one that the claim is about.
A fair comparison: make three groups of different examples (training, validation, test) from a task with many possible inputs. Each side tries the same number of candidate settings, 2 to 4, chooses its own best one on the validation examples, and is measured once on the test examples. Neither side sees answers or facts that the other does not get, unless that is what the paper compares. The compared number says how well the task is done on the test examples.
There are two files. `method.py` has the functions of the method: 3 to 5, small, each one testable alone, with exact types and behaviour, including edge cases. Arguments are numbers, strings, lists, dicts, arrays or functions, never objects of a class that you do not define. For a function argument give its exact arguments and what it returns, and for a dict or a list of dicts give every key. Randomness always comes from a `seed` or a generator that is an argument. `experiment.py` runs `python experiment.py --seed N`, compares the method with a fair baseline that has the same budget, and writes `results.json`: one flat object with 3 to 6 numbers.
Finish with one JSON object and nothing after it:
{"answer": "<what will be implemented, one sentence>", "functions": [{"signature": "<def name(arg: type, ...) -> type>", "behaviour": "<what it returns, exactly, with one small example>"}], "experiment": "<method, baseline and what is measured>", "data": "<how the training, validation and test examples are made, how many, and why no test example is in the others>", "settings": {"method": ["<each candidate that it tries>"], "baseline": ["<each candidate, the same number>"]}, "results": {"<name>": "<what this number means and if higher is better>"}, "compare": ["<name of the result of the method>", "<name of the same result of the baseline>"], "simplified": ["<what is smaller or different from the paper>"], "expected": "<what the paper predicts for this comparison>"}""", thinking=run.thinking)
    needs = ("answer", "functions", "experiment", "data", "settings", "results", "compare")
    spec = await ask(chat, json.dumps({"method": paper["method"], "recipes": paper.get("recipes"), "code": {k: code.get(k) for k in ("map", "differences")}, **({"exact_lines": context.notes(pack)} if pack else {})}, ensure_ascii=False), needs)
    for last in (False, True):  # the easy part of a paper is tempting: the plan goes back once
        run.say("plan", f"plan: {spec['answer']}")
        if not (off := await beside_the_point(run, paper, spec)): break
        run.say("plan", f"{'the plan still leaves out' if last else 'sent back: the plan leaves out'} the main idea")
        if last: spec["off_topic"] = off; break
        spec = parse(await chat.ask(f"{off}\nMake a new plan that tests the main idea itself, as small as you need, and give the full JSON object again.", 2)) or spec
    for last in (False, False, True):  # an unfair plan gives an unfair result, even if the code is perfect. A new plan is cheap, so it can go back twice
        if not (unfair := await unfair_plan(run, paper, spec)): run.say("plan", "the comparison of the plan is fair"); break
        run.say("plan", f"{'still' if last else 'sent back:'} not fair in {', '.join(u.split(':')[0] for u in unfair)}")
        if last: spec["unfair"] = unfair; break
        spec = (parse(await chat.ask("The comparison is not fair yet. Keep the main idea, correct these points as simply as you can, and give the full JSON object again:\n- " + "\n- ".join(unfair), 2)) or spec) | ({"off_topic": spec["off_topic"]} if "off_topic" in spec else {})
    # Two people will work from this text without talking, so a third one says first what they would have to guess
    reader = run.talk("contract_reader", """Two people get this contract. One writes the functions and the other writes their tests, and they cannot talk. List only what they would have to guess and could guess differently: the shape of an argument or a result, the keys of a dict, how a function argument is called, an example that contradicts the text, an edge case that the text mentions without its result.
Reply with one JSON object: {"ok": true or false, "unclear": ["<function: what is missing>"]}""")
    unclear = (parse(await reader.ask(json.dumps({"functions": spec["functions"]}, ensure_ascii=False), 2)) or {}).get("unclear") or []
    if unclear:
        run.say("plan", f"{len(unclear)} unclear points in the contract, sent back"); spec = (parse(await chat.ask("Two readers would guess these points differently. Decide each one inside the contract, and give the full JSON object again:\n- " + "\n- ".join(map(str, unclear[:15])), 2)) or spec) | {k: spec[k] for k in ("off_topic", "unfair") if k in spec}
    if any(not spec.get(k) for k in needs): raise RuntimeError("the plan is not complete")
    return spec


async def write_tests(run, spec):
    """The checker writes its tests from the contract alone, before it could see any code."""
    chat = run.talk("checker", """You write the hidden tests of a module that somebody else writes. You see only its contract, and the author never sees your tests.
Write pytest tests for `method.py`: 8 to 14 small tests, each about one behaviour that the contract states. Compute the expected values by hand. Test the mechanism (what must change the result, and what must not), edge cases and that the same seed gives the same result. Do not test what the contract leaves open, and use a tolerance with floats. Each test takes under 2 seconds.
Reply with only one Python code block.""")
    code = re.search(r"```(?:python)?\n(.*?)```", await chat.ask(json.dumps({"functions": spec["functions"]}, ensure_ascii=False), 2), re.S)
    if not code or "def test_" not in code[1]: raise RuntimeError("the checker did not write tests")
    return code[1]


async def test(files, tests):
    """Runs the hidden tests in a new container, so nothing that the coder left there can help. Returns {test: error or None}."""
    async with Workspace() as w:
        for path, text in files.items(): await w.write(path, text)
        await w.write("test_hidden.py", tests)
        _, out = await w.run("python -m pytest -q -p no:cacheprovider --tb=line --junitxml=/tmp/r.xml test_hidden.py; echo; cat /tmp/r.xml 1>&2 2>/dev/null; true", 120)
        _, xml = await w._docker("exec", w.name, "cat", "/tmp/r.xml")
    from xml.etree import ElementTree
    try: root = ElementTree.fromstring(xml)
    except ElementTree.ParseError: return {"the tests could not start": out[-600:]}
    result = {}
    for c in root.iter("testcase"):
        fail = next((x for x in c if x.tag in ("failure", "error")), None); result[c.get("name") or "import"] = None if fail is None else (fail.get("message") or fail.text or "failed")[:400]
    return result or {"the tests could not start": out[-600:]}


async def judge_tests(run, spec, tests, failed):
    """A failed test can be wrong too. A clean context decides from the contract, without the code. It writes its reason first, and it can remove a quarter of the tests at most."""
    chat = run.talk("test_judge", """Some hidden tests failed. For each one, compare what the test expects with the contract. First write what the contract says about it, then decide:
- "code": the contract supports what the test expects, so the code is wrong. This is also the answer when you doubt.
- "test": the test expects something that contradicts the contract, or that the contract does not say.
Reply with one JSON object: {"ok": true, "tests": [{"test": "<name>", "contract_says": "<its exact words>", "wrong": "code" or "test"}]}""")
    r = parse(await chat.ask(json.dumps({"contract": spec["functions"], "tests": tests, "failed": failed}, ensure_ascii=False), 2)) or {}
    wrong = {t["test"]: str(t.get("contract_says", "")) for t in r.get("tests") or [] if isinstance(t, dict) and t.get("test") in failed and t.get("wrong") == "test"}
    return dict(list(wrong.items())[:tests.count("def test_") // 4])


CODER = """You implement the core of a paper in Python, following a contract exactly: the same function names, arguments and behaviour.
Keep it short: simple code that is easy to read. First write `method.py` and a complete `experiment.py` in their simplest form, and make them run from start to end with results.json. Only then improve them, and keep them working after each change. Use only numpy, scipy, scikit-learn, pandas and torch. There is no network.
Before you look at the method, make the BASELINE learn: its result must be clearly better than guessing and leave room to improve. If it is not, make the task easier or harder, looking only at the baseline. When both sides get 0 or both get everything right, the experiment says nothing.
The comparison must be fair, and code checks it. `experiment.py` also writes `fairness.json`: {"train": [...], "validation": [...], "test": [...], "tried": {"method": [...], "baseline": [...]}}. The first three lists have one short text for EVERY example that was used, the input exactly as the model gets it, without the answer. "tried" has every setting that each side tried, the same number for both and at least 2. Each side chooses its setting on the validation examples, and the test examples are used only once, at the end. Fill these lists from the real data of the program, never by hand.
Somebody else tests your functions against the contract with tests that you cannot see. Never fake a result, never write a number by hand in results.json, and do not change the comparison to make the method look better: if the method does not win, that is a valid result.
When `python experiment.py --seed 0` works and writes results.json and fairness.json in under 40 seconds, finish with one JSON object and nothing after it: {"answer": "<what you implemented, one sentence>", "how": ["<a decision you made and why>"], "problems": ["<what did not work, or what a reader should doubt>"]}"""


async def audit(run, spec, files, numbers):
    """Tests cannot see if a comparison is fair. A clean context reads the experiment and looks for that."""
    chat = run.talk("auditor", """You review a small experiment that somebody else wrote. Read the code, not the intentions. Report only serious problems:
- a result that is written by hand, or that does not come from running the method;
- a comparison that one side cannot win: the baseline has less data, less training or no way to get the right answer;
- the method and the baseline differ in more than the thing that the experiment says it tests;
- the test data is in the training data, or the right answer leaks into the input;
- the code does not use the functions of method.py that it says it tests;
- a side has settings that it did not choose on validation data, or a setting that acts differently in each side has one value for both;
- fairness.json does not come from the data that the program really uses.
A small or simple experiment is not a problem. A result where the method loses is not a problem.
Reply with one JSON object: {"ok": true or false, "problems": [{"where": "<function or line of the code>", "why": "<one or two sentences>", "fix": "<what to change>"}]}""")
    r = parse(await chat.ask(json.dumps({"contract": spec, "experiment.py": files.get("experiment.py", ""), "method.py": files.get("method.py", ""), "results": numbers}, ensure_ascii=False), 2)) or {}
    return [f"{p.get('where')}: {p.get('why')} Fix: {p.get('fix')}" for p in r.get("problems") or [] if isinstance(p, dict) and not re.fullmatch(r"(?i)\W*(none|no|nothing|n/a|no change.*|not needed.*)?\W*", str(p.get("fix") or ""))][:5]  # a problem without a change is not a problem


def unfair_data(record):
    """What code can prove about a comparison: no test example was seen before, and both sides had the same number of tries."""
    if not isinstance(record, dict) or not all(isinstance(record.get(k), list) for k in ("train", "validation", "test")) or not isinstance(record.get("tried"), dict): return ["fairness.json is missing or is not complete: it needs the lists train, validation and test, and tried with method and baseline"]
    seen = {k: {json.dumps(x, sort_keys=True) for x in record[k]} for k in ("train", "validation", "test")}; bad = []
    if not seen["test"] or not seen["validation"]: bad.append("fairness.json: the validation and test examples cannot be empty")
    for a, b in (("test", "train"), ("test", "validation"), ("validation", "train")):
        if both := seen[a] & seen[b]: bad.append(f"{len(both)} of {len(seen[a])} {a} examples are also in {b}. Make the groups different, from a task with more possible inputs")
    tried = [record["tried"].get(k) for k in ("method", "baseline")]
    if not all(isinstance(t, list) and len(t) > 1 for t in tried) or len(tried[0]) != len(tried[1]): bad.append("both sides must try the same number of settings, at least 2, and choose the best one on the validation examples")
    return bad


async def experiment(files, wanted=()):
    """Runs the experiment again from its files, once per seed, in a new container. The report can only use these numbers.
    Returns the numbers, the error, and what code finds unfair."""
    rows, unfair = [], []
    async with Workspace() as w:
        for path, text in files.items():
            if path not in ("results.json", "fairness.json"): await w.write(path, text)
        for seed in SEEDS:
            await w.run("rm -f results.json fairness.json", 10); code, out = await w.run(f"python experiment.py --seed {seed}", 90)
            try: row = json.loads(await w.read("results.json"))
            except ValueError: return None, f"seed {seed}: exit code {code}, no results.json. {out[-500:]}", []
            try: unfair += unfair_data(json.loads(await w.read("fairness.json", 5_000_000)))
            except ValueError: unfair += unfair_data(None)
            rows.append({k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    keys = [k for k in rows[0] if all(k in r for r in rows)]; keys = [k for k in keys if k in wanted] or keys
    return ({k: {"mean": statistics.fmean(r[k] for r in rows), "values": [r[k] for r in rows]} for k in keys}, None, list(dict.fromkeys(unfair))) if keys else (None, "results.json has no numbers", [])


def says_nothing(spec, numbers):
    """The same result on both sides with every seed: the task was impossible or too easy, so nothing was compared."""
    pair = [numbers.get(str(k)) for k in spec["compare"][:2]] if numbers else []
    if len(pair) == 2 and all(pair) and pair[0]["values"] == pair[1]["values"]:
        return [f"The method and the baseline have the same result with every seed ({pair[0]['values']}), so the experiment compares nothing. Change the difficulty of the task until the baseline learns part of it, looking only at the baseline."]
    return []


def best_version(history):
    """A correction can break what worked. The checks choose the version, and never the score of the method: that would be choosing the result that we like."""
    return max(range(len(history)), key=lambda i: (history[i]["experiment"] == "ran", -len(history[i]["failed"]), -len(history[i]["problems"]), i))


async def implement(run, paper, code, spec, tests, pack=None):
    tool = CODERS[run.setup["coder"]]
    async with tool.place() as box:
        coder, dropped, history, versions = tool(run, box), {}, [], []
        brief = json.dumps({"contract": {k: spec.get(k) for k in ("functions", "experiment", "data", "settings", "results", "compare", "expected")}, "method": paper["method"], "public_code": code.get("map")}, ensure_ascii=False) + (f"\n\nThe lines of the paper and of its code that decide each step. When they disagree with the contract, the contract wins:\n\n{context.notes(pack)}" if pack else "")
        async def work(text, instruction=""):
            said = await coder.ask(text, instruction); return parse(said) or {"answer": said[-1500:]}
        fix = lambda problems: work("The checker found these problems. Fix the code, run the experiment again and give the final JSON object again:\n- " + "\n- ".join(problems))
        notes, problems = await run.stage("implement", work(brief, CODER)), []
        for _ in range(2):  # the code must finish by itself before anybody reviews it
            _, error, _ = await experiment(await box.files(), spec["results"])
            if not error: break
            run.say("implement", "the experiment does not finish yet"); notes = await run.stage("implement", fix([f"python experiment.py must finish for the seeds {SEEDS} and write results.json. {error}"]))
        for turn in range(run.setup["send_back"] + 1):
            files = await box.files()
            async def check():
                checks, (numbers, error, unfair) = (await test(files, tests)) if tests else {}, await experiment(files, spec["results"]); failed = {t: e for t, e in checks.items() if e and t not in dropped}
                if failed and not dropped: dropped.update(await judge_tests(run, spec, tests, failed))  # once, so tests cannot disappear little by little
                return checks, numbers, error, says_nothing(spec, numbers) + unfair + (await audit(run, spec, files, numbers) if tests and numbers else [])
            checks, numbers, error, problems = await run.stage("check", check())
            failed = {t: e for t, e in checks.items() if e and t not in dropped}; history.append({"passed": sum(not e for e in checks.values()), "failed": failed, "experiment": error or "ran", "problems": problems, "numbers": numbers})
            run.say("check", f"{history[-1]['passed']} of {len(checks)} hidden tests passed, {len(dropped)} tests judged wrong, experiment {'ran' if numbers else 'failed'}, {len(problems)} problems in the comparison")
            versions.append({"notes": notes, "files": files, "checks": checks, "problems": problems, "numbers": numbers, "error": error})
            if not failed and not problems and numbers or turn == run.setup["send_back"]: break
            notes = await run.stage("implement", fix([f"{t}: {e}" for t, e in failed.items()] + ([f"experiment: {error}"] if error else []) + problems))
    best = best_version(history); run.say("check", f"version {best + 1} of {len(history)} is the one with the fewest failures")
    return {**versions[best], "dropped": dropped, "history": history, "version": best + 1, "steps": coder.used}


def loose_numbers(text, known):
    """Numbers of a text that nobody measured: they are not in what the writer was given."""
    return [n for n in re.findall(r"(?<![\w.])\d+(?:[.,]\d+)*", re.sub(r"\{\{.*?\}\}", "", text)) if n not in known and n not in ("0", "1", "2", "3")]


async def write_report(run, paper, code, spec, work):
    """The model writes the words. Code writes every number of our results, the checks and the cost."""
    numbers = work["numbers"] or {}
    given = {"proposes": paper["answer"], "problem": paper.get("problem"), "claims": [c["claim"] for c in paper["claims"]], "learned": paper.get("learned"), "limits": paper.get("limits"), "code_differences": code.get("differences"),
             "contract": spec, "coder": work["notes"], "failed_tests": work["history"][work["version"] - 1]["failed"], "problems_in_the_comparison": work["problems"] + ([spec["off_topic"]] if "off_topic" in spec else []) + spec.get("unfair", []), "results": {k: round(v["mean"], 4) for k, v in numbers.items()}}
    known = set(re.findall(r"\d+(?:[.,]\d+)*", json.dumps({k: v for k, v in given.items() if k != "results"}, ensure_ascii=False)))
    parts = ("learned", "implemented", "how", "results", "doubts")

    if not numbers: parts = ("learned", "implemented", "how", "doubts")  # nothing was measured, so nobody writes about results

    def check(r):
        bad = [f"{k} must be a list of short sentences" for k in parts if not isinstance(r.get(k), list)]
        if bad: return bad
        for k in parts:
            for s in r[k]:
                bad += [f"{k}: the number {n} is not in the data. Write {{{{name}}}} for a result, or remove it" for n in loose_numbers(str(s), known)]
                bad += [f"{k}: there is no result called {n}" for n in re.findall(r"\{\{(.*?)\}\}", str(s)) if n not in numbers]
        return bad
    chat = run.talk("reporter", f"""You write the report of an agent that read a paper, studied its code and implemented its method. Write in {run.setup['language']}, in short and simple sentences, for a student.
Never write a number of our results: write its name between double braces, such as {{{{accuracy_method}}}}, and the program puts the number there. Say plainly if the method did not beat the baseline, and if a difference is as small as the changes between seeds. Put every problem of the comparison in "doubts". Our experiment is tiny and synthetic: it does not confirm or reject the numbers of the paper.
Finish with one JSON object and nothing after it:
{{"answer": "<the main conclusion, one sentence without numbers>", "learned": ["..."], "implemented": ["..."], "how": ["..."], "results": ["..."], "doubts": ["<what a reader should not conclude>"]}}""")
    r = await ask(chat, json.dumps(given, ensure_ascii=False), ("answer", *parts), check=check)
    if not numbers: r |= {"answer": "The agent read the paper and implemented its functions, but the experiment did not finish, so there is no result.", "results": []}
    show = lambda v: f"{v:.3g}" if abs(v) < 1000 else f"{v:,.0f}"
    fill = lambda s: re.sub(r"\{\{(.*?)\}\}", lambda m: show(numbers[m[1]]["mean"]), str(s))
    bullets = lambda k: "\n".join("- " + fill(s) for s in r[k] if not loose_numbers(str(s), known) and all(n in numbers for n in re.findall(r"\{\{(.*?)\}\}", str(s))))
    official = str(code.get("repo", "")).lower() in [l.lower() for l in paper["links"]]; whose = "Code linked in the paper" if official else "Code that the paper does not link"
    passed, total = sum(not e for e in work["checks"].values()), len(work["checks"])
    tests = f"{passed} of {total} hidden tests pass." + (f" A judge that did not see the code decided that {len(work['dropped'])} of the tests did not follow the contract." if work["dropped"] else "") if total else "The code was not tested."
    table = "\n".join(f"| {k} | {show(v['mean'])} | {', '.join(map(show, v['values']))} | {cell(spec['results'].get(k, ''))} |" for k, v in numbers.items())
    return f"""# {paper['title']}

[Paper]({paper['url']}) ({paper['date']}) · {f"[{whose}](https://github.com/{code['repo']}) (licence: {code.get('license')})" if code.get('repo') else 'No public code found'} · [Our code](code/)

**{r['answer']}**

## Key points of the paper

{chr(10).join(f'- {c["claim"]} ("{c["quote"]}")' for c in paper['claims'])}

## The public code
{'' if official or not code.get('repo') else chr(10) + 'The paper does not link this repository, so other people may have written it.' + chr(10)}

{code['answer']}

{chr(10).join(f"- **{m.get('idea')}:** `{m.get('file')}`. {m.get('how')}" for m in code.get('map') or [] if isinstance(m, dict))}

{chr(10).join(f"- Difference: {d}" for d in code.get('differences') or [])}

## What the agent learned

{bullets('learned')}

## What it implemented

{bullets('implemented')}

## How

{bullets('how')}

## Results

{bullets('results')}

| Result | Mean | Seeds {', '.join(map(str, SEEDS))} | What it means |
|:--|--:|:--|:--|
{table or '| – | – | – | the experiment did not finish |'}

## What this does not say

{bullets('doubts')}
{chr(10).join(f"- Simplified: {s}" for s in spec.get('simplified') or [])}

## Checks

- {tests}
- Fairness of the plan, checked before the code: {f"{len(spec['unfair'])} of {len(FAIR)} questions still fail" if spec.get("unfair") else f"it passes the {len(FAIR)} questions"}.
- Review of the comparison: {len(work['problems'])} serious problems left, {sum(len(h['problems']) for h in work['history']) - len(work['problems'])} found earlier and sent back.
- {len(paper['claims'])} claims about the paper and {len(code.get('claims') or [])} about its code have an exact quote, checked by code.
- The numbers come from running the final files again in a new container, not from the model.
"""


FINISH = f'Finish with one JSON object and nothing after it:\n{{"answer": "<the answer, 1 to 4 sentences>", {CLAIMS}}}\nEvery fact and number of the answer has its own claim. If the sources do not answer the question, say so in the answer.'


async def answer(run):
    """Research and finance: search live sources, calculate if needed, and answer with quotes."""
    finance, many, used = run.setup["task"] == "finance", run.setup["search"] == "parallel", []
    tools = Live(run.library, 20, lambda text: run.say("search", text)); names = ("company_facts", "company_filings", "open_filing") if finance else ("search_papers", "open_paper", "search_repos", "repo_files", "open_file")
    async with Workspace("512m", "1") as box:
        async def calculate(code: str) -> dict:
            """Runs a short Python program for a calculation and returns what it prints. Copy the numbers from the sources into the code.

            Args:
                code: Python code that prints the result.
            """
            exit_code, out = await box.run("python - <<'PROGRAM_END'\n" + code.replace("PROGRAM_END", "") + "\nPROGRAM_END", 30); used.append({"code": code, "output": out}); run.say("search", "calculated: " + out.strip()[:120]); return {"exit_code": exit_code, "output": out}
        how = "Split the question into independent parts and search for several at once in one call. Search one at a time only when a search needs an earlier result." if many else "Search for one thing at a time."
        card = "You answer questions about companies from their official filings at the SEC. Use company_facts for figures and the filings for explanations. Say the period of every figure. Do every calculation with the tool. You inform; you do not recommend to buy or sell." if finance else "You answer research questions from papers and public code. Prefer the paper that proposed an idea over the ones that mention it."
        chat = run.talk("researcher", f"{card}\n{how} Stop as soon as every fact of the answer has a quote. Write the answer and the claims in {run.setup['language']}, and keep each quote as it is in the source.\n{FINISH}", [*limited(tools, *names), calculate])
        result = await run.stage("search", ask(chat, str(run.setup["input"]), ("answer",), 26, lambda r: bad_claims(r, tools)))
    dropped = keep_true(result, tools); url = lambda c: run.library.get(c["doc"])["url"]
    calc = "\n\n".join(f"```python\n{u['code'].strip()}\n```\n\nIt printed: `{u['output'].strip()[:300]}`" for u in used)
    text = f"# {run.setup['input']}\n\n{result['answer']}\n\n## Evidence\n\n" + "\n".join(f'- {c["claim"]} ("{c["quote"]}") [source]({url(c)})' for c in result["claims"]) + (f"\n\n## Calculations\n\n{calc}" if used else "")
    return text + f"\n\n## Checks\n\n- {len(result['claims'])} claims have an exact quote, checked by code. {dropped} were removed because their quote was not in the source.\n" + ("- This informs about filings. It is not advice to invest.\n" if finance else ""), {"result": result, "searches": tools.log}, {}


async def collect(run, paper):
    """The exact lines that decide the implementation, from the paper and from the files that the code analyst opened."""
    files, room = {}, 150_000
    for d in run.library.docs.values():
        name = re.sub(r"[^\w./-]+", "_", d["doc"].split(":", 1)[1] if d["doc"].startswith("github:") else "paper.md" if d["url"] == paper["url"] else "")
        if name and len(d["text"]) <= room: files[name] = d["text"]; room -= len(d["text"])
    pack = await context.collect(run, f"write a small and faithful implementation of the main idea of the paper '{paper['title']}'", files)
    run.say("collect the context", f"{len(pack['items'])} facts with their lines from {len(files)} files, {len(pack['missing'])} points that no source says"); return pack


async def paper_task(run):
    paper = await run.stage("read", read(run)); code = await run.stage("look at the code", look(run, paper)); pack = await run.stage("collect the context", collect(run, paper)) if run.setup["context"] == "pack" else None
    spec = await run.stage("plan", specify(run, paper, code, pack))
    tests = await run.stage("write hidden tests", write_tests(run, spec)) if run.setup["checker"] == "hidden_tests" else ""
    work = await implement(run, paper, code, spec, tests, pack); text = await run.stage("report", write_report(run, paper, code, spec, work))
    return text, {"paper": {k: v for k, v in paper.items() if k != "start"}, "code": code, "pack": pack, "spec": spec, **{k: v for k, v in work.items() if k != "files"}}, {**work["files"], **({"test_hidden.py": tests} if tests else {})}


def cell(text):
    """Text for one cell of a table: a | inside it, as in KL(a||b), would start a new column."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def plain(text):
    """Tags such as <search> are words here, not HTML: without this, a page hides everything that comes after one. Code stays as it is."""
    return "".join(x if i % 2 else re.sub(r"<(?=[A-Za-z/!?])", "&lt;", x) for i, x in enumerate(re.split(r"(```.*?```|`[^`\n]*`)", text, flags=re.S)))


async def go(setup, say=None, attempt=1, out=ROOT / "reports"):
    """Runs one setup and saves the report, the code, the data behind it, and the setup itself."""
    if setup["task"] == "paper" and not arxiv_id(str(setup["input"])): out = ROOT / "runs" / "reports"  # a PDF of the person stays out of the public folder
    run = Run(setup, say, attempt); text, data, files = await (paper_task(run) if setup["task"] == "paper" else answer(run))
    name = (arxiv_id(str(setup["input"])) or re.sub(r"\W+", "-", Path(setup["input"]).stem)) if setup["task"] == "paper" else "-".join(re.findall(r"[a-z0-9]+", str(setup["input"]).lower())[:7]); folder = Path(out) / f"{setup['task']}-{name}"
    total = f"US${run.meter.usd:.3f}, {run.meter.calls} calls to the model, {time.time() - run.start:.0f} seconds"
    text += f"\n## Setup and cost\n\n- {', '.join(f'{k}: {v}' for k, v in setup.items() if k != 'input')}\n- {total}\n\n| Stage | US$ | Seconds |\n|:--|--:|--:|\n" + "".join(f"| {k} | {v['usd']:.4f} | {v['seconds']:.0f} |\n" for k, v in run.stages.items())
    (folder / "code").mkdir(parents=True, exist_ok=True) if files else folder.mkdir(parents=True, exist_ok=True)
    for path, body in files.items(): p = folder / "code" / path; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(body)
    text = plain(text); (folder / "report.md").write_text(text); (folder / "run.json").write_text(json.dumps({"setup": setup, "usd": run.meter.usd, "calls": run.meter.calls, "stages": run.stages, "events": run.events, **data}, ensure_ascii=False, indent=1))
    return text, folder


if __name__ == "__main__":
    changes = dict(a.split("=", 1) for a in sys.argv[1:]); attempt = int(changes.pop("attempt", 1))
    text, folder = asyncio.run(go(load_setup(**changes), lambda e: print(f"{e['at']:6.0f}s ${e['usd']:.4f} {e['stage']}: {e['text']}", flush=True), attempt)); print(f"\n{folder}/report.md")
