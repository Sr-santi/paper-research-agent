"""Open models on a rented GPU (Hugging Face Jobs), with the same agent, tools and questions as the rest.

python gpu.py pack ROUND     here: writes gpu_in/, the only thing the job receives (code, public paragraphs, questions without answers)
python gpu.py run N NAME ... in the job, N runs per question: serves the model with vLLM and saves every run in /out
python gpu.py score FOLDER   here: scores the runs that came back and writes results/gpu-models.csv
"""
import asyncio, os, csv, json, shutil, subprocess, sys, time, traceback, urllib.request
from pathlib import Path

import httpx2 as httpx
from anthropic import AsyncAnthropic
from google.adk.models.anthropic_llm import AnthropicLlm

from llm import RUN, Meter

ROOT, URL = Path(__file__).parent, "http://127.0.0.1:8000"
QWEN = ["--reasoning-parser", "qwen3", "--tool-call-parser", "qwen3_coder", "--language-model-only"]
GEMMA = ["--reasoning-parser", "gemma4", "--tool-call-parser", "gemma4", "--limit-mm-per-prompt", '{"image": 0, "audio": 0, "video": 0}']
MODELS = {  # name: model, thinking, options of the server
    "qwen4b": ("Qwen/Qwen3.5-4B", False, QWEN), "qwen4b_think": ("Qwen/Qwen3.5-4B", True, QWEN), "drtulu4b_think": ("allenai/DR-Tulu2-4B", True, QWEN),
    "gemma_e4b": ("google/gemma-4-E4B-it", False, GEMMA), "gemma_e4b_think": ("google/gemma-4-E4B-it", True, GEMMA), "qwen9b": ("Qwen/Qwen3.5-9B", False, QWEN)}
AT_ONCE, USD_PER_HOUR = int(os.environ.get("AT_ONCE", 40)), 1.00  # a10g-small, 2026-12-27; with 10 runs Gemma used 12% of the cache, Qwen 9B needs 5


class Local(httpx.AsyncBaseTransport):
    """Sends the agent's calls to the local server and counts tokens. No key, no price per token."""
    def __init__(self, thinking, inner=None): self.thinking, self.inner = thinking, inner or httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request):
        body = json.loads(await request.aread()); body.pop("thinking", None); body["chat_template_kwargs"] = {"enable_thinking": self.thinking}
        if self.thinking: body["max_tokens"] = 8000
        headers = {k: v for k, v in request.headers.items() if k.lower() != "content-length"}
        r = await self.inner.handle_async_request(httpx.Request("POST", request.url, headers=headers, content=json.dumps(body).encode(), extensions=request.extensions))
        raw = await r.aread()
        if r.status_code == 200:
            u, m = json.loads(raw).get("usage") or {}, RUN.get(); m.calls += 1
            m.input += u.get("input_tokens") or 0; m.cached += u.get("cache_read_input_tokens") or 0; m.output += u.get("output_tokens") or 0
        return httpx.Response(r.status_code, content=raw, request=request, headers={"content-type": "application/json"})


def local(name, thinking, inner=None):
    return AnthropicLlm(model=name, max_tokens=4000, client=AsyncAnthropic(auth_token="none", api_key=None, base_url=URL, max_retries=1, http_client=httpx.AsyncClient(transport=Local(thinking, inner), timeout=600)))


def pack(name):
    from run import ROUNDS, load
    out = ROOT / "gpu_in"; shutil.rmtree(out, ignore_errors=True); (out / "data" / "index").mkdir(parents=True); qs = load()
    for f in ("agents.py", "data.py", "gpu.py", "gpu_job.sh", "llm.py", "run.py", "sandbox.py", "search.py"): shutil.copy(ROOT / f, out)
    shutil.copytree(ROOT / "data" / "index" / "linked", out / "data" / "index" / "linked")
    (out / "data" / "train.json").write_text(json.dumps([{**qs[i], "answer": "", "gold": []} for i in ROUNDS[name]], ensure_ascii=False))
    (out / "requirements.txt").write_text(subprocess.run(["uv", "export", "--frozen", "--no-hashes", "--no-header", "--no-emit-project", "--prune", "sentence-transformers"], cwd=ROOT, check=True, capture_output=True, text=True).stdout)


async def answer_all(name, count, out):
    from agents import Tools, parallel
    model, thinking, _ = MODELS[name]; llm, gate = local(model, thinking), asyncio.Semaphore(AT_ONCE); qs = json.loads((ROOT / "data" / "train.json").read_text()); started = time.time()
    async def job(q, n):
        async with gate:
            meter, tools, t, result, error = Meter(name, n), Tools(q["task"]), time.time(), None, None; RUN.set(meter)
            try: result = await asyncio.wait_for(parallel(q, llm, tools), 420)
            except Exception as e: error = "".join(traceback.format_exception_only(e)).strip()[:500]
            (out / f"{name}-{q['id']}-{n}.json").write_text(json.dumps({"id": q["id"], "attempt": n, "result": result, "error": error, "log": tools.log, "seconds": time.time() - t, "at_once": AT_ONCE, **{k: getattr(meter, k) for k in ("calls", "input", "cached", "output")}}))
            print(name, q["id"], n, "answer" if result else "NO ANSWER", f"tools {len(tools.log)} {time.time() - t:.0f}s", error or "", flush=True)
    await asyncio.gather(*(asyncio.create_task(job(q, n)) for n in range(1, count + 1) for q in qs if not (out / f"{name}-{q['id']}-{n}.json").exists()))  # a job that was cut continues here
    print(name, f"finished in {time.time() - started:.0f}s", flush=True)


def run(count, names, out=Path("/out")):
    served = server = None
    for name in names:
        model, _, options = MODELS[name]
        if model != served:
            if server: server.terminate(); server.wait()
            t = time.time(); served, server = model, subprocess.Popen(["vllm", "serve", model, "--host", "127.0.0.1", "--max-model-len", "65536", "--max-num-seqs", str(AT_ONCE), "--gpu-memory-utilization", "0.93", "--enable-auto-tool-choice", "--enable-prompt-tokens-details", *options])
            while True:
                if server.poll() is not None: raise SystemExit(f"the server of {model} stopped")
                try: urllib.request.urlopen(f"{URL}/health", timeout=3); break
                except OSError: time.sleep(3)
            print(model, f"ready in {time.time() - t:.0f}s", flush=True)
        asyncio.run(answer_all(name, count, out))
    server.terminate()


async def score(folder):
    from agents import Tools
    from llm import model
    from run import KEEP, load, score as score_run
    qs, jobs, llm, gate = load(), [], model(), asyncio.Semaphore(8)
    async def one(*a):
        async with gate: return await score_run(*a)
    for name in MODELS:
        for f in sorted(Path(folder).glob(f"*/{name}-linked-*.json")):
            r = json.loads(f.read_text()); tools, meter = Tools("linked"), Meter(name, r["attempt"]); tools.log, tools.seen = r["log"], [d for l in r["log"] for d in l["docs"]]
            for k in ("calls", "input", "cached", "output"): setattr(meter, k, r[k])
            meter.usd = r["seconds"] / r.get("at_once", 10) / 3600 * USD_PER_HOUR  # the runs share the GPU; the time to load the model is not here
            jobs.append(one(qs[r["id"]], name, r["attempt"], tools, r["result"], r["error"], meter, r["seconds"], llm))
    rows = await asyncio.gather(*jobs)
    with (ROOT / "results" / "gpu-models.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, ["attempt", *KEEP], extrasaction="ignore"); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    if sys.argv[1] == "pack": pack(sys.argv[2])
    elif sys.argv[1] == "run": run(int(sys.argv[2]), sys.argv[3:])
    else: asyncio.run(score(sys.argv[2]))
