"""The coding tools that can implement the method: our own loop, OpenCode and Pi. All use the same model, limits and container."""
import asyncio, json, secrets, uuid
from contextlib import asynccontextmanager

from agents import Chat, agent, parse
from llm import MODEL, RUN, BudgetExceeded, chat
from workspace import Workspace

STEPS, FIX_STEPS = 40, 20  # tool calls for the first version, and for each correction


class Loop:
    """Our own coding tool: one agent that can write, change and read a file, and run a command."""
    def __init__(self, run, box): self.run, self.box, self.used, self.limit, self.chat = run, box, 0, 0, None

    @staticmethod
    @asynccontextmanager
    async def place():
        async with Workspace() as box: yield box

    def _left(self, result):
        """Every answer says how many calls are left, so the agent ends with a program that works and not in the middle of a change."""
        left = self.limit - self.used; return {**result, "calls_left": left, **({"note": "Leave the program working and finish soon."} if left <= 8 else {})}

    def _over(self): self.used += 1; return self.used > self.limit
    STOP = {"error": "No calls left. Give the final answer now."}

    async def write_file(self, path: str, content: str) -> dict:
        """Writes one text file in the working folder, replacing it if it exists.

        Args:
            path: A simple relative path, such as method.py.
            content: The whole file.
        """
        if self._over(): return self.STOP
        try: await self.box.write(path, content)
        except ValueError as e: return self._left({"error": str(e)})
        self.run.say("implement", f"wrote {path} ({len(content.splitlines())} lines)"); return self._left({"ok": True})

    async def edit_file(self, path: str, old: str, new: str) -> dict:
        """Changes one part of a file. Use it for small changes instead of writing the whole file again.

        Args:
            path: Its relative path.
            old: The exact text to replace. It must be in the file only once.
            new: The text that takes its place.
        """
        if self._over(): return self.STOP
        try:
            text = await self.box.read(path)
            if not old or text.count(old) != 1: return self._left({"error": f"the old text is in the file {text.count(old) if old else 0} times, and it must be once"})
            await self.box.write(path, text.replace(old, new))
        except ValueError as e: return self._left({"error": str(e)})
        self.run.say("implement", f"changed {path}"); return self._left({"ok": True})

    async def read_file(self, path: str) -> dict:
        """Reads one file of the working folder.

        Args:
            path: Its relative path.
        """
        if self._over(): return self.STOP
        try: return self._left({"content": (await self.box.read(path))[:20000]})
        except ValueError as e: return self._left({"error": str(e)})

    async def shell(self, command: str) -> dict:
        """Runs one shell command in the working folder, up to 60 seconds, and returns its exit code and output. There is no network.

        Args:
            command: Such as python experiment.py --seed 0
        """
        if self._over(): return self.STOP
        code, out = await self.box.run(command, 60); self.run.say("implement", f"ran {' '.join(command.split())[:90]!r}: exit code {code}"); return self._left({"exit_code": code, "output": out})

    async def ask(self, text, instruction=""):
        """The first call gives the instruction. The next ones continue the same conversation."""
        first = self.chat is None; steps = STEPS if first else FIX_STEPS; self.limit = self.used + steps
        if first: self.chat = Chat(agent("coder", self.run.llm, f"{instruction}\nYou have {steps} tool calls. Use edit_file for small changes.", [self.write_file, self.edit_file, self.read_file, self.shell], self.run.thinking))
        return await self.chat.ask(text, steps + 10)


# --- OpenCode and Pi run inside the container. The only thing that they can reach is this door, which holds the key and the limits ---

DOORS = {}  # pass of one run: (its Meter, calls left)


async def door(scope, receive, send):
    """Answers POST /v1/chat/completions. It decides the model, the provider and the limits: the tool only chooses the messages."""
    if scope["type"] != "http": return
    async def reply(status, body, kind=b"application/json"):
        await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", kind)]}); await send({"type": "http.response.body", "body": body})
    raw = b""
    while True:
        m = await receive(); raw += m.get("body", b"")
        if not m.get("more_body"): break
    state = DOORS.get(dict(scope["headers"]).get(b"authorization", b"").decode().removeprefix("Bearer "))
    if not state: return await reply(401, b'{"error": {"message": "unknown pass"}}')
    if scope["path"] != "/v1/chat/completions" or len(raw) > 4_000_000: return await reply(404, b'{"error": {"message": "not here"}}')
    if state["left"] <= 0: return await reply(403, b'{"error": {"message": "no calls left"}}')
    try: asked = json.loads(raw)
    except ValueError: return await reply(400, b'{"error": {"message": "not JSON"}}')
    state["left"] -= 1; RUN.set(state["meter"])
    body = {k: asked[k] for k in ("messages", "tools", "tool_choice", "stop") if k in asked} | {"model": MODEL, "max_tokens": 12000, "reasoning": {"max_tokens": state["thinking"]} if state["thinking"] else {"enabled": False}, "usage": {"include": True}}
    try: status, data = await chat(body)
    except BudgetExceeded as e: return await reply(403, json.dumps({"error": {"message": str(e)}}).encode())
    if status != 200 or not asked.get("stream"): return await reply(status, data)
    d = json.loads(data); c = d["choices"][0]; msg = c["message"]; base = {"id": d["id"], "object": "chat.completion.chunk", "created": d["created"], "model": MODEL}
    delta = {"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": [{**t, "index": i} for i, t in enumerate(msg["tool_calls"])]} if msg.get("tool_calls") else {})}
    parts = [{**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}, {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": c.get("finish_reason")}]}, {**base, "choices": [], "usage": d["usage"]}]
    await reply(200, b"".join(b"data: " + json.dumps(p).encode() + b"\n\n" for p in parts) + b"data: [DONE]\n\n", b"text/event-stream")


# Copies bytes between the closed network and the door, and to no other address
RELAY = """import asyncio
async def copy(r, w):
    try:
        while d := await r.read(65536): w.write(d); await w.drain()
    except OSError: pass
    finally: w.close()
async def one(r, w):
    r2, w2 = await asyncio.open_connection("host.docker.internal", PORT); await asyncio.gather(copy(r, w2), copy(r2, w))
async def main():
    async with await asyncio.start_server(one, "0.0.0.0", 8080) as s: await s.serve_forever()
asyncio.run(main())"""


async def docker(*args):
    p = await asyncio.create_subprocess_exec("docker", *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT); out, _ = await p.communicate()
    if p.returncode: raise RuntimeError(f"docker {args[0]}: {out.decode()[-300:]}")


class Outside:
    """A public coding tool. It works alone in the container and returns its last message."""
    def __init__(self, run, box): self.run, self.box, self.used, self.started = run, box, 0, False

    @classmethod
    @asynccontextmanager
    async def place(cls):
        import uvicorn
        name, token = f"door-{uuid.uuid4().hex[:10]}", secrets.token_urlsafe(24); DOORS[token] = {"meter": RUN.get(), "left": 0, "thinking": 0}
        server = uvicorn.Server(uvicorn.Config(door, host="127.0.0.1", port=0, log_level="critical", lifespan="off")); server.install_signal_handlers = lambda: None; task = asyncio.create_task(server.serve())
        while not server.started: await asyncio.sleep(.05)
        port = server.servers[0].sockets[0].getsockname()[1]
        try:
            await docker("network", "create", "--internal", name)
            await docker("run", "-d", "--rm", "--name", name, "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--memory", "128m", "paper-agent-box", "python", "-c", RELAY.replace("PORT", str(port)))
            await docker("network", "connect", "--alias", "door", name, name)
            async with Workspace(image="paper-agent-coders", network=name, env=cls.env(token)) as box:
                box.token = token; yield box
        finally:
            DOORS.pop(token, None); server.should_exit = True; await task
            for a in (("kill", name), ("network", "rm", name)):
                try: await docker(*a)
                except RuntimeError: pass

    async def ask(self, text, instruction=""):
        steps = FIX_STEPS if self.started else STEPS; state = DOORS[self.box.token]; state |= {"left": steps + 10, "thinking": self.run.thinking}; before = state["meter"].calls
        await self.box.write("TASK.md", f"{instruction}\n\n{text}" if instruction else text); command = self.command(self.started); self.started = True
        self.run.say("implement", f"{type(self).__name__} is working"); code, out = await self.box.run(command, 600, 200_000); self.used += state["meter"].calls - before
        self.run.say("implement", f"{type(self).__name__} made {state['meter'].calls - before} calls to the model: exit code {code}"); return self.last(out)


ORDER = "Read TASK.md and do what it asks. Work alone until it is done: nobody can answer questions."


class OpenCode(Outside):
    @staticmethod
    def env(token):
        config = {"$schema": "https://opencode.ai/config.json", "autoupdate": False, "share": "disabled", "model": "door/coder", "small_model": "door/coder", "permission": "allow",
                  "provider": {"door": {"npm": "@ai-sdk/openai-compatible", "name": "door", "options": {"baseURL": "http://door:8080/v1", "apiKey": token}, "models": {"coder": {"name": "coder", "tool_call": True, "limit": {"context": 200000, "output": 12000}}}}}}
        return {"OPENCODE_CONFIG_CONTENT": json.dumps(config), "OPENCODE_DISABLE_MODELS_FETCH": "1", "OPENCODE_DISABLE_AUTOUPDATE": "1", "OPENCODE_DISABLE_LSP_DOWNLOAD": "1"}

    def command(self, again): return f"opencode run --format json --title task {'--continue ' if again else ''}'{ORDER}' < /dev/null"

    def last(self, out):
        texts = []
        for line in out.splitlines():
            try: e = json.loads(line)
            except ValueError: continue
            if isinstance(e, dict) and e.get("type") == "text": texts.append((e.get("part") or {}).get("text", ""))
        return texts[-1] if texts else out[-2000:]


class Pi(Outside):
    @staticmethod
    def env(token):
        models = {"providers": {"door": {"baseUrl": "http://door:8080/v1", "api": "openai-completions", "apiKey": token, "models": [{"id": "coder", "contextWindow": 200000, "maxTokens": 12000}]}}}
        return {"PI_OFFLINE": "1", "PI_MODELS": json.dumps(models)}

    def command(self, again): return f"mkdir -p /tmp/pi && printf %s \"$PI_MODELS\" > /tmp/pi/models.json && pi --print --offline --agent-dir /tmp/pi --provider door --model coder {'--continue ' if again else ''}'{ORDER}' < /dev/null"
    def last(self, out): return out


CODERS = {"loop": Loop, "opencode": OpenCode, "pi": Pi}
