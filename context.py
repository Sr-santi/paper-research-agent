"""The context pack: the few facts that a coder needs, each with its exact lines from the paper or the code, and one yes/no question to check the result.

The model never copies text. It gives line numbers, and code takes the lines from the source. So a quote cannot be invented, and a formula keeps its LaTeX.
"""
import json, re

from agents import SAFETY, Chat, agent, parse

LONGEST = 1500  # characters of source that one fact can bring


def numbered(files): return "\n\n".join(f"=== {name} ===\n" + "\n".join(f"{i}: {l}" for i, l in enumerate(text.splitlines(), 1) if l.strip()) for name, text in files.items())


def lines(where, files):
    """'paper.tex:12-18' -> those lines, or None if they do not exist."""
    m = re.fullmatch(r"\s*(.+?):(\d+)(?:-(\d+))?\s*", str(where)); text = files.get(m[1]) if m else None
    if text is None: return None
    a, b, all_lines = int(m[2]), int(m[3] or m[2]), text.splitlines()
    return "\n".join(all_lines[a - 1:b]).strip()[:LONGEST] or None if 1 <= a <= b <= len(all_lines) else None


def wrong(pack, files):
    """What code can check about a pack, in words that the model can act on."""
    items = (pack or {}).get("items")
    if not isinstance(items, list) or not items: return ["the final JSON object is missing or has no items"]
    return [f"item {i}: {'it is not an object with fact, where and check' if not isinstance(x, dict) or not x.get('fact') or not x.get('check') else 'its lines do not exist: ' + str(x.get('where'))}"
            for i, x in enumerate(items, 1) if not isinstance(x, dict) or not x.get("fact") or not x.get("check") or not lines(x.get("where"), files)]


async def collect(run, goal, files):
    """Reads everything in its own context and leaves only what the goal needs."""
    chat = Chat(agent("collector", run.llm, f"""You prepare the context for a programmer who will write one piece of code from a paper. You read the paper and the code around it. The programmer trusts your notes, so a wrong fact is worse than a missing one.
Collect only the facts that decide how that piece of code must be: the idea it implements, each formula with its constants, signs, and what is summed or averaged; default values; shapes and types of the inputs and outputs, as the code around it uses them; exact names that must be read or defined; the order of the steps and of the results; what is returned and what is changed in place.
Look for facts in the whole paper, also in algorithms, appendices and tables. When the code around it and the paper disagree, the code wins: say it.
Give for each fact the lines that prove it. The first fact is always the main idea.
Reply with one JSON object and nothing after it. Write formulas in plain text, without backslashes:
{{"answer": "<what the piece of code does, one sentence>", "items": [{{"fact": "<one precise fact>", "where": "<file>:<first line>-<last line>", "check": "<a question about the finished code that is answered yes when it respects this fact>"}}], "missing": ["<something that the code needs and that no source says, with the most likely choice and why>"]}}
Give 5 to 12 items. At most 12 lines each.
{SAFETY}""", (), run.thinking))
    said = f"Goal: {goal}\n\n{numbered(files)}"
    for _ in range(3):
        pack = parse(await chat.ask(said, 2)); bad = wrong(pack, files)
        if not bad: break
        said = "Fix these problems and give the full JSON object again:\n- " + "\n- ".join(bad[:12])
    good = [x for i, x in enumerate((pack or {}).get("items") or [], 1) if not any(b.startswith(f"item {i}:") for b in bad)] if isinstance((pack or {}).get("items"), list) else []
    return {"answer": str((pack or {}).get("answer", "")), "items": [{"fact": str(x["fact"]), "where": str(x["where"]), "source": lines(x["where"], files), "check": str(x["check"])} for x in good], "missing": [str(m) for m in (pack or {}).get("missing") or []]}


def notes(pack):
    """The pack as the text that the coder reads."""
    return f"{pack['answer']}\n\n" + "\n\n".join(f"{i}. {x['fact']}\n[{x['where']}]\n{x['source']}" for i, x in enumerate(pack["items"], 1)) + ("\n\nNo source says these points. This is only the most likely choice:\n- " + "\n- ".join(pack["missing"]) if pack["missing"] else "")


async def review(run, pack, files, about):
    """A clean context answers each question with the lines of the code that prove it. Returns only the facts that the code breaks."""
    chat = Chat(agent("reviewer", run.llm, f"""You check a piece of code against a list of facts. You did not write it. For each fact, find the lines of the code that decide it, follow what they really compute, and answer.
- "yes": the code respects the fact, also when it writes it in another way.
- "no": the code breaks the fact, and you can say which input gives a wrong result.
- "unclear": you cannot decide. This is not an error.
Do not ask for better style, comments or more checks.
Reply with one JSON object: {{"ok": true, "items": [{{"n": <number of the fact>, "lines": "<file>:<first line>-<last line>", "computes": "<what these lines really do>", "answer": "yes", "no" or "unclear", "fix": "<only if no: what is wrong and what the code must do>"}}]}}
{SAFETY}""", (), run.thinking))
    r = parse(await chat.ask(json.dumps({"code_to_check": about, "facts": [{"n": i, **x} for i, x in enumerate(pack["items"], 1)]}, ensure_ascii=False) + "\n\n" + numbered(files), 2)) or {}
    return [f"Fact {x['n']}: {pack['items'][x['n'] - 1]['fact']} Your code ({x.get('lines')}): {x.get('computes')} Fix: {x.get('fix')}" for x in r.get("items") or []
            if isinstance(x, dict) and x.get("answer") == "no" and isinstance(x.get("n"), int) and 1 <= x["n"] <= len(pack["items"]) and lines(x.get("lines"), files)]
