"""The page of the research agent: choose the setup, follow the stages, read the report. It only answers on this computer.

python app.py     then open http://127.0.0.1:7860
"""
import asyncio, json, os, re

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr

from llm import BudgetExceeded
from pipeline import OPTIONS, ROOT, go, load_setup

PLACES, EXAMPLES = (ROOT / "reports", ROOT / "runs" / "reports"), {"paper": "2505.17612", "research": "Which methods train small models to use a search tool, and what do they reward?", "finance": "How did the operating margin of AAPL change in its last two fiscal years?"}


def choice(key, label): return gr.Radio([(f"{name}: {note}", name) for name, note in OPTIONS[key].items()], value=load_setup()[key], label=label)
def for_task(task): return EXAMPLES[task], *(gr.update(visible=v) for v in (task != "paper", *[task == "paper"] * 5))
def folders(): return {p.parent.name: p.parent for p in sorted((p for place in PLACES for p in place.glob("*/report.md")), key=lambda p: -p.stat().st_mtime)}
def saved(): return list(folders())  # the reports of private PDFs are in runs/, which is never uploaded


def files_of(name):
    """The report, its setup and its code. The name must be one of the saved reports, so no other file can be read."""
    if name not in saved(): return "Choose a report.", "", None
    folder = folders()[name]; code = "\n\n".join(f"# ===== {p.relative_to(folder / 'code')} =====\n{p.read_text()}" for p in sorted((folder / "code").rglob("*.py")))
    return re.sub(r"\[Our code\]\(code/\)", "Our code: next tab", (folder / "report.md").read_text()), code or "# This task wrote no code", json.loads((folder / "run.json").read_text())["setup"]


def steps(events, note=""):
    rows = "\n".join(f"| {e['at']:.0f} s | {e['stage']} | {e['text'].replace('|', '/')} | {e['usd']:.4f} |" for e in events[-40:])
    return f"{note}\n\n| Time | Stage | What happened | US$ so far |\n|--:|:--|:--|--:|\n{rows}"


async def start(task, text, model, search, coder, thinking, context, checker, send_back, language, budget):
    events, off, nothing = [], gr.update(interactive=False), (gr.update(), gr.update(), gr.update(), gr.update())
    try: setup = load_setup(task=task, input=text.strip(), model=model, search=search, coder=coder, thinking=thinking, context=context, checker=checker, send_back=send_back, language=language, budget_usd=budget)
    except ValueError as e: yield (f"**Check the setup:** {e}", gr.update(), *nothing); return
    work = asyncio.create_task(go(setup, events.append)); seen = -1
    try:
        while not work.done():
            if len(events) != seen: seen = len(events); yield (steps(events, "**Working**"), off, *nothing)
            await asyncio.wait([work], timeout=1)
        _, folder = work.result()
    except (Exception, BudgetExceeded) as e: yield (steps(events, f"**It stopped:** {e}"), gr.update(interactive=True), *nothing); return
    finally: work.cancel()  # closing the page also stops the spending
    yield (steps(events, f"**Finished:** saved in `{folder.relative_to(ROOT)}`"), gr.update(interactive=True), gr.update(choices=saved(), value=folder.name), *files_of(folder.name))


with gr.Blocks(title="Research agent") as page:
    gr.Markdown("# Research agent\nReads papers, code and company filings, and answers with quotes that code has checked. Each option says what we measured.")
    with gr.Row():
        with gr.Column(scale=2):
            task = choice("task", "Task"); text = gr.Textbox(EXAMPLES["paper"], label="arXiv id, a PDF of this computer, or a question", lines=2)
            button = gr.Button("Start", variant="primary")
            with gr.Accordion("Setup", open=True):
                model, search = choice("model", "Model"), choice("search", "Search")
                coder, thinking, context, checker = choice("coder", "Coding tool"), choice("thinking", "Thinking"), choice("context", "Context of the coder"), choice("checker", "Checker")
                send_back = gr.Slider(0, 3, load_setup()["send_back"], step=1, label="Times that the checker can return the code")
                language = gr.Dropdown(["English", "Spanish"], value=load_setup()["language"], label="Language of the report"); budget = gr.Slider(.02, 1, load_setup()["budget_usd"], step=.02, label="Most that this run can spend, US$")
        with gr.Column(scale=3):
            with gr.Tab("Steps"): log = gr.Markdown("The stages appear here.")
            with gr.Tab("Report"):
                report = gr.Dropdown(saved(), value=None, label="Saved reports"); shown = gr.Markdown(latex_delimiters=[])
            with gr.Tab("Code"): code = gr.Code(language="python", label="Code that the agent wrote")
            with gr.Tab("Setup of this report"): used = gr.JSON()
    search.visible = False  # only the options that the task uses are shown
    task.change(for_task, task, [text, search, coder, thinking, context, checker, send_back])
    report.input(files_of, report, [shown, code, used])
    button.click(start, [task, text, model, search, coder, thinking, context, checker, send_back, language, budget], [log, button, report, shown, code, used], concurrency_limit=1)

if __name__ == "__main__": page.launch(server_name="127.0.0.1", server_port=int(os.environ.get("PORT", 7860)), share=False, allowed_paths=[], css=".prose th, .prose td:nth-child(-n+2) {white-space: nowrap; word-break: normal}")
