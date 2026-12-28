"""Checks of the research agent without network, key or cost: python test_pipeline.py (needs the container image for the last one)."""
import asyncio, subprocess

import pipeline as p
import sources
from sources import Library, Live


def refused(f, *a, **k):
    try: r = f(*a, **k); asyncio.run(r) if asyncio.iscoroutine(r) else None
    except ValueError: return True
    return False


def main():
    # only the known hosts, only https, and no contact without the person's own setting
    for url in ("http://arxiv.org/abs/1", "https://169.254.169.254/latest", "https://localhost/x", "https://arxiv.org.evil.com/x", "file:///etc/passwd"): assert refused(sources.fetch, url), url
    assert "@" not in sources.client_name("arxiv.org") and "@" not in sources.client_name("api.github.com")
    # a page becomes text: formulas stay, scripts go
    t = sources.text_of('<head><title>x</title></head><h2>Loss</h2><p>We use <math alttext="L=-\\log p"><mi>L</mi></math> here.</p><script>bad()</script>')
    assert "## Loss" in t and "$L=-\\log p$" in t and "bad" not in t and "<" not in t
    # setup: wrong choices are refused before spending
    assert p.load_setup()["task"] == "paper" and refused(p.load_setup, coder="other") and refused(p.load_setup, input="no id") and refused(p.load_setup, task="research", input=" ")
    # quotes: an invented one is dropped
    lib = Library(); lib.add("arxiv:1", "T", "u", "The student learns to imitate the teacher with tools."); tools = Live(lib)
    r = {"answer": "x", "claims": [{"claim": "a", "doc": "arxiv:1", "quote": "learns to imitate the teacher"}, {"claim": "b", "doc": "arxiv:1", "quote": "the teacher is always right"}, "bad"]}
    assert p.keep_true(r, tools) == 1 and [c["claim"] for c in r["claims"]] == ["a"]
    # the report cannot carry a number that nobody measured
    assert p.loose_numbers("It got 97.5 and {{accuracy}} in 2 runs of 0.5B", {"0.5"}) == ["97.5"]
    assert p.plain("uses <search> and `<b>` when 1 < 2\n```\n<i>\n```") == "uses &lt;search> and `<b>` when 1 < 2\n```\n<i>\n```"  # a tag cannot hide the rest of a report
    h = lambda ran, failed, problems: {"experiment": "ran" if ran else "no results", "failed": dict.fromkeys(range(failed)), "problems": [0] * problems}
    assert p.best_version([h(1, 2, 0), h(1, 1, 3), h(0, 0, 0)]) == 1 and p.best_version([h(1, 1, 1), h(1, 1, 1)]) == 1  # the checks choose, and a program that does not finish never wins
    assert p.cell("KL(a||b)") == "KL(a\\|\\|b)"  # a formula cannot break the table
    got = sources.listing([{"type": "blob", "path": q, "size": 1} for q in ("a.py", "adam.lua", "w.bin")])
    assert got["files"] == ["a.py (1)", "adam.lua (1)"] and "w.bin" in got["not_shown"]  # a hidden file is not a missing file
    # code proves that no test example was seen before and that both sides had the same tries
    fair = {"train": ["1+2"], "validation": ["2+2"], "test": ["3+2"], "tried": {"method": [1, 2], "baseline": [1, 2]}}
    assert not p.unfair_data(fair) and p.unfair_data(None) and p.unfair_data({**fair, "test": ["1+2"]}) and p.unfair_data({**fair, "tried": {"method": [1, 2], "baseline": [1]}}) and p.unfair_data({**fair, "test": []})
    # two equal results are not a comparison
    n = lambda *v: {"mean": 0, "values": list(v)}; assert p.says_nothing({"compare": ["a", "b"]}, {"a": n(0, 0), "b": n(0, 0)}) and not p.says_nothing({"compare": ["a", "b"]}, {"a": n(.5, .4), "b": n(.4, .4)}) and not p.says_nothing({"compare": ["a", "b"]}, None)
    if subprocess.run(["docker", "image", "inspect", "paper-agent-box"], capture_output=True).returncode: print("no container image: the last check was skipped"); return print("all checks passed")
    good = {"method.py": "def add(a, b): return a + b\n", "experiment.py": "import argparse, json\na = argparse.ArgumentParser(); a.add_argument('--seed', type=int); s = a.parse_args().seed\njson.dump({'x': s * 2, 'note': 'text'}, open('results.json', 'w'))\n", "results.json": '{"x": 999}'}
    tests = "from method import add\ndef test_ok(): assert add(1, 2) == 3\ndef test_bad(): assert add(1, 2) == 4\n"

    async def box(): return await asyncio.gather(p.test(good, tests), p.test({"method.py": "import nothing_here"}, tests), p.experiment(good), p.experiment({"experiment.py": "print(1)"}))
    a, b, (numbers, error, unfair), (none, why, _) = asyncio.run(box())
    assert a["test_ok"] is None and a["test_bad"] and any(b.values()) and error is None and numbers == {"x": {"mean": 2, "values": [0, 2, 4]}} and "fairness.json is missing" in unfair[0] and none is None and "no results.json" in why
    print("all checks passed")


if __name__ == "__main__": main()
