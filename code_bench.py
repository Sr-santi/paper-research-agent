"""Which coding tool completes the code of real papers better? 28 tasks from 10 papers of ResearchCodeBench, the papers whose code runs without a GPU or more packages.

python code_bench.py get                     downloads the tasks to data/ (they have no licence, so they are not in this repository)
python code_bench.py check                   the original code must pass its tests, and the code with the hole must fail them
python code_bench.py run loop,opencode,pi 1 [tasks]    attempt 1 of each tool
python code_bench.py table
"""
import asyncio, csv, io, re, sys, tarfile, time, urllib.request
from pathlib import Path

from coders import CODERS
from llm import RUN, BudgetExceeded, Meter, model
from workspace import Workspace

ROOT = Path(__file__).parent; DATA, RESULTS = ROOT / "data" / "code_bench", ROOT / "results" / "code-bench.csv"
COMMIT = "db3d16d94cfa6b6785bef6f1db0263edfe6f1d34"
TASKS = {"Diff-Transformer": "model.py", "DiffusionDPO": "loss.py", "GPS": "model.py", "OptimalSteps": "OSS.py", "SISS": "losses.py", "TabDiff": "model.py", "Tanh-Init": "model.py", "minp": "implementation.py",
         "schedule_free": "adamw_schedulefree_reference.py", "semanticist": "generate.py"}
UNUSABLE = {("semanticist", "apply embedding masks")}  # its tests pass without this part
FIELDS = ["tool", "task", "part", "attempt", "passed", "tests", "right", "usd", "calls", "input", "cached", "output", "seconds", "error"]
ORDER = """A part of the file {file} is missing. It is marked with a line "# TODO: {part}". The file belongs to the code of a paper, which is in {paper}.
Write the missing part so that the code does exactly what the paper says. The code around it uses names that your code must define. Do not change the other parts, the names or the arguments. Your code is tested with tests that you cannot see, against the results of the original code.
Work only with the files of this folder. Write small checks of your own if they help. When the file is complete, finish with one short sentence."""


def get():
    raw = urllib.request.urlopen(urllib.request.Request(f"https://codeload.github.com/PatrickHua/ResearchCodeBench/tar.gz/{COMMIT}", headers={"User-Agent": "research-client/1.0"}), timeout=60).read()
    for m in (t := tarfile.open(fileobj=io.BytesIO(raw))):
        p = Path(*Path(m.name).parts[1:])
        if m.isfile() and len(p.parts) > 2 and p.parts[0] == "pset" and p.parts[1] in TASKS and ".." not in p.parts and p.suffix in (".py", ".tex", ".md"):
            out = DATA / Path(*p.parts[1:]); out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(t.extractfile(m).read())


def parts(text):
    """The innermost marked parts of a file: [(first line, last line, name)], the marks included."""
    found, open_marks = [], []
    for i, line in enumerate(text.splitlines()):
        if m := re.search(r'# <paper2code name="(.*?)">', line):
            if open_marks: open_marks[-1][2] = True
            open_marks.append([m[1], i, False])
        elif re.search(r"# </paper2code name=", line):
            name, start, parent = open_marks.pop()
            if not parent: found.append((start, i, name))
    return found


def hole(text, name):
    """Removes one part. The rest of the file stays, so the names that the code needs are visible, as in the benchmark."""
    start, end = next((a, b) for a, b, n in parts(text) if n == name); lines = text.splitlines(); first = lines[start]
    lines[start:end + 1] = [f"{first[:len(first) - len(first.lstrip())]}# TODO: {name}"]
    return "\n".join(l for l in lines if "paper2code name=" not in l) + "\n"


def chosen(task):
    """The 3 longest parts of a file: the short ones are often one line that the rest of the file gives away."""
    text = (DATA / task / TASKS[task]).read_text(); return [n for a, b, n in sorted(parts(text), key=lambda p: (p[0] - p[1], p[2]))[:3] if (task, n) not in UNUSABLE]


async def tests(task, text):
    """Runs the tests of the authors in a new container. Returns (tests that pass, tests)."""
    folder = DATA / task
    async with Workspace() as w:
        for p in folder.rglob("*.py"): await w.write(str(p.relative_to(folder)), p.read_text())
        await w.write(TASKS[task], text)
        _, out = await w.run("python -m pytest -q -p no:cacheprovider --tb=no paper2code_test.py", 120)
    n = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|error)", out)}; return n.get("passed", 0), sum(n.values()) or 1


class Quiet:
    def __init__(self, llm, thinking=0): self.llm, self.thinking = llm, thinking
    def say(self, stage, text): pass


async def one(tool, task, part, attempt, total):
    """One tool, one task: it sees the paper and the file with holes, never the tests or the original."""
    meter = Meter(f"code/{tool}/{task}/{part}", attempt, 0.06); RUN.set(meter); folder, file, error, start = DATA / task, TASKS[task], "", time.time()
    name, think = tool.removesuffix("+thinking"), 6000 if tool.endswith("+thinking") else 0
    paper = next(p for p in folder.glob("paper2code_paper.*")); original = (folder / file).read_text(); text = hole(original, part)
    try:
        async with CODERS[name].place() as box:
            await box.write(file, text); await box.write("paper" + paper.suffix, paper.read_text())
            try: await asyncio.wait_for(CODERS[name](Quiet(model().model_copy(update={"max_tokens": 16000 if think else 12000}), think), box).ask(ORDER.format(file=file, part=part, paper="paper" + paper.suffix)), 600)
            except (Exception, BaseExceptionGroup, BudgetExceeded) as e: error = f"{type(e).__name__}: {e}"[:150]
            text = await box.read(file); kept = ROOT / "runs" / "code" / f"{tool}-{task}-{re.sub('[^A-Za-z0-9]+', '_', part)}-{attempt}.py"; kept.parent.mkdir(exist_ok=True); kept.write_text(text)
    except Exception as e: error = f"{type(e).__name__}: {e}"[:150]
    seconds = time.time() - start; passed, _ = await tests(task, text)
    return dict(tool=tool, task=task, part=part, attempt=attempt, passed=passed, tests=total, right=int(passed == total), usd=round(meter.usd, 6), calls=meter.calls, input=meter.input, cached=meter.cached, output=meter.output, seconds=round(seconds), error=error)


async def check():
    """A task is usable when the original code passes all its tests, and the code with the hole does not."""
    gate = asyncio.Semaphore(2)
    async def pair(task, part):
        async with gate:
            original = (DATA / task / TASKS[task]).read_text(); (a, n), (b, _) = await tests(task, original), await tests(task, hole(original, part))
            print(f"{task} / {part}: original {a}/{n}, with the hole {b}/{n}", "ok" if a == n and b < n else "NOT USABLE", flush=True)
    await asyncio.gather(*(pair(t, p) for t in TASKS for p in chosen(t)))


async def run(tools, attempt, tasks):
    done = {(r["tool"], r["task"], r["part"], int(r["attempt"])) for r in rows()}; gate = asyncio.Semaphore(2)  # more containers than this overheated the laptop
    totals = {t: (await tests(t, (DATA / t / TASKS[t]).read_text()))[1] for t in tasks}
    async def work(tool, task, part):
        async with gate:
            r = await one(tool, task, part, attempt, totals[task]); new = not RESULTS.exists()
            with RESULTS.open("a", newline="") as f:
                w = csv.DictWriter(f, FIELDS, lineterminator="\n"); w.writeheader() if new else None; w.writerow(r)
            print(f"{tool:9}{task:17}{part[:32]:33}{r['passed']}/{r['tests']} ${r['usd']:.4f} {r['calls']} calls {r['seconds']} s {r['error']}", flush=True)
    await asyncio.gather(*(asyncio.create_task(work(t, k, p)) for i in range(3) for k in tasks for p in chosen(k)[i:i + 1] for t in tools if (t, k, p, attempt) not in done))


def rows(): return list(csv.DictReader(RESULTS.open())) if RESULTS.exists() else []


def table():
    print("| Tool | Tasks right | Tests passed | Calls to the model | US$ per task | Seconds |\n|:--|--:|--:|--:|--:|--:|")
    for tool in dict.fromkeys(x["tool"] for x in rows()):
        r = [x for x in rows() if x["tool"] == tool]; mean = lambda k: sum(float(x[k]) for x in r) / len(r)
        if r: print(f"| {tool} | {sum(int(x['right']) for x in r)} of {len(r)} | {100 * sum(int(x['passed']) / int(x['tests']) for x in r) / len(r):.0f}% | {mean('calls'):.1f} | {mean('usd'):.4f} | {mean('seconds'):.0f} |")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "get": get()
    elif a[0] == "check": asyncio.run(check())
    elif a[0] == "run": asyncio.run(run(a[1].split(","), int(a[2]), a[3].split(",") if len(a) > 3 else list(TASKS)))
    else: table()
