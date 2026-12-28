"""One agent that does all the work of the team, on papers that nobody used before. python single.py single|team [arXiv ids]

Both have the same model, thinking, price limit, instructions about a fair comparison, and checks by the program. Only the separate agents are missing here.
"""
import asyncio, json, sys, time

from agents import Chat, agent, limited, parse
from agents import SAFETY
from coders import FIX_STEPS, STEPS, Loop
from pipeline import CODER, FAIR, ROOT, Run, experiment, go, load_setup, says_nothing
from sources import Live

PAPERS = ("2306.08543", "2306.13649", "2305.02301", "2504.13958")  # distillation and tool use, chosen before any run
BUDGET, SEARCHES = 0.25, 18
CARD = """You do all the work alone: read the paper, study its public code, plan a small experiment about the main idea of the paper, write and run the code, check it, and say what the results mean.
1. Look at the code of the authors with search_repos, repo_files and open_file, if it exists.
2. Plan the experiment. Test the MAIN idea of the paper, not an extra trick. Keep its real mechanism. The data is synthetic and made in code, and any model is tiny. The limits are 1 CPU core, 1.5 GB of memory and 40 seconds for the experiment, with the choice of settings included.
3. The comparison must pass these questions:
{fair}
4. Write the code. You write the contract yourself, so choose the functions of method.py. {coder}
5. Test your functions and review your own comparison before you finish."""
FINISH = """Finish with one JSON object and nothing after it: {"answer": "<the main conclusion, one sentence>", "main_idea": "<of the paper>", "experiment": "<method, baseline and what is measured>", "compare": ["<name of the method's number in results.json>", "<name of the baseline's number>"], "higher_is_better": true or false, "learned": ["..."], "implemented": ["..."], "doubts": ["<what a reader should not conclude>"]}"""


async def single(paper, attempt=1):
    run = Run(load_setup(input=paper, budget_usd=BUDGET), lambda e: print(f"single {paper} {e['at']:5.0f}s ${e['usd']:.4f} {e['stage']}: {e['text'][:110]}", flush=True), attempt)
    document = await run.library.paper(paper); web = Live(run.library, SEARCHES, lambda text: run.say("look", text)); returned = []
    async with Loop.place() as box:
        coder = Loop(run, box); coder.limit = STEPS + 2 * FIX_STEPS  # the calls that the coder of the team has in total
        card = CARD.format(fair="\n".join(f"- {q}" for q in FAIR.values()), coder=CODER.split("finish with one JSON object")[0] + "you can finish.")
        chat = Chat(agent("researcher", run.llm, f"{card}\n{FINISH}\n{SAFETY}", [*limited(web, "search_repos", "repo_files", "open_file"), coder.write_file, coder.edit_file, coder.read_file, coder.shell], run.thinking))
        said = await chat.ask(f"Title: {document['title']}\n\n{document['text']}", SEARCHES + STEPS + 10)
        for turn in range(3):  # the program returns what it can prove, as it does with the team
            notes, files = parse(said) or {}, await box.files(); numbers, error, unfair = await experiment(files, notes.get("compare") or ())
            problems = ([f"python experiment.py must finish and write results.json. {error}"] if error else []) + unfair + (says_nothing(notes, numbers) if notes.get("compare") else ["the final JSON object is missing or has no compare"])
            if not problems or turn == 2: break
            returned.append(problems); run.say("check", f"returned: {len(problems)} problems")
            said = await chat.ask("The program found these problems. Fix them and give the final JSON object again:\n- " + "\n- ".join(problems), FIX_STEPS + 10)
    folder = ROOT / "reports" / "single-agent" / paper; (folder / "code").mkdir(parents=True, exist_ok=True)
    for path, text in files.items(): p = folder / "code" / path; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)
    (folder / "run.json").write_text(json.dumps({"title": document["title"], "usd": run.meter.usd, "calls": run.meter.calls, "seconds": round(time.time() - run.start), "notes": notes, "numbers": numbers, "problems": problems, "returned": returned, "events": run.events}, ensure_ascii=False, indent=1))


async def team(paper): await go(load_setup(input=paper, budget_usd=BUDGET), lambda e: print(f"team {paper} {e['at']:5.0f}s ${e['usd']:.4f} {e['stage']}: {e['text'][:110]}", flush=True))


async def main(kind, papers):
    two = asyncio.Semaphore(2)  # to keep the computer cool
    async def one(paper):
        async with two:
            try: await {"single": single, "team": team}[kind](paper)
            except Exception as e: print(f"== {kind} {paper} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
    await asyncio.gather(*map(one, papers))


if __name__ == "__main__": asyncio.run(main(sys.argv[1], sys.argv[2:] or PAPERS))
