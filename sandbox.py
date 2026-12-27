"""Runs the model's Python in a container with no network and no files. Its only way out is asking this process to search or open."""
import asyncio, json, uuid

IMAGE = "python@sha256:3ed2b2d6f92e4b4fce1ae0ea0e6759f05799626387ec288962e947565ab7d3dc"  # 3.12-alpine
DRIVER = r'''
import sys, json, io, traceback
out, inp = sys.stdout, sys.stdin
def ask(name, *args):
    out.write(json.dumps({"call": name, "args": args}) + "\n"); out.flush()
    r = json.loads(inp.readline())
    if "error" in r: raise RuntimeError(r["error"])
    return r["ok"]
g = {"__name__": "__main__", "search": lambda query, k=3: ask("search", query, k), "open_doc": lambda doc, find="": ask("open_doc", doc, find)}
for line in inp:
    sys.stdout = buf = io.StringIO()
    try: exec(json.loads(line), g)
    except BaseException: buf.write("\n" + traceback.format_exc(limit=-1))
    sys.stdout = out; out.write(json.dumps({"done": buf.getvalue()[:8000]}) + "\n"); out.flush()
'''


class Sandbox:
    def __init__(self, tools, seconds=60, searches=40): self.tools, self.seconds, self.left, self.p, self.name = tools, seconds, searches, None, f"agent-{uuid.uuid4().hex[:12]}"; self.lock = asyncio.Lock()

    async def __aenter__(self): return self

    async def _start(self):
        self.p = await asyncio.create_subprocess_exec(
            "docker", "run", "--rm", "-i", "--name", self.name, "--network", "none", "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", "32", "--memory", "256m", "--memory-swap", "256m", "--cpus", "1", "--user", "65534:65534", IMAGE, "python", "-u", "-c", DRIVER,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, limit=4_000_000)

    async def __aexit__(self, *_):
        p, self.p = self.p, None
        if p:
            await (await asyncio.create_subprocess_exec("docker", "kill", self.name, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)).wait()
            p.stdin.close(); await p.wait()

    async def _answer(self, m):
        """The container is not trusted: only these two calls exist, with checked arguments."""
        self.left -= 1
        if self.left < 0: return {"error": "no searches left, answer with what you have"}
        a = m.get("args") or []
        if m.get("call") == "search" and a: return {"ok": await self.tools.find(str(a[0])[:500], min(max(int(a[1]) if len(a) > 1 else 3, 1), 10))}
        if m.get("call") == "open_doc" and a: return {"ok": await self.tools.open(str(a[0]), str(a[1])[:500] if len(a) > 1 else "")}
        return {"error": "unknown call"}

    async def _run(self, code):
        if not self.p: await self._start()
        send = lambda x: (self.p.stdin.write((json.dumps(x) + "\n").encode()), self.p.stdin.drain())[1]
        await send(code)
        while line := await self.p.stdout.readline():
            m = json.loads(line)
            if "done" in m: return str(m["done"])[:8000] or "(nothing was printed)"
            try: reply = await self._answer(m)
            except (ValueError, TypeError) as e: reply = {"error": str(e)}
            await send(reply)
        raise ConnectionError

    async def run(self, code):
        async with self.lock: return await self._one(code)  # the model may send several blocks at once

    async def _one(self, code):
        try: return await asyncio.wait_for(self._run(code), self.seconds)
        except (asyncio.TimeoutError, OSError, ValueError) as e:
            await self.__aexit__(); return f"The sandbox was restarted ({type(e).__name__}): variables are lost. Use less time or memory."
