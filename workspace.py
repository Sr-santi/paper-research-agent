"""A folder inside a container where the agent writes and runs code: no network, no keys, nothing of this computer, limited memory and time."""
import asyncio, json, re, uuid

IMAGE = "paper-agent-box"  # docker build -t paper-agent-box box
NAME = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,60}(/[A-Za-z0-9_-][A-Za-z0-9_.-]{0,60}){0,2}")
SHOWN = 6000  # characters of output that the model sees


class Workspace:
    def __init__(self, memory="1500m", cpus="1", image=IMAGE, network="none", env=None):
        self.name, self.memory, self.cpus, self.image, self.network, self.env = f"work-{uuid.uuid4().hex[:12]}", memory, cpus, image, network, env or {}

    async def __aenter__(self):
        code, out = await self._docker("run", "-d", "--rm", "--name", self.name, "--network", self.network, "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", "128", "--memory", self.memory, "--memory-swap", self.memory, "--cpus", self.cpus, "--user", "65534:65534", "--env", "HOME=/tmp", "--env", "OMP_NUM_THREADS=1", *(x for k, v in self.env.items() for x in ("--env", f"{k}={v}")),
            "--tmpfs", "/work:size=64m,uid=65534,gid=65534", "--tmpfs", "/tmp:size=256m,exec", self.image, "sleep", "3600")
        if code: raise RuntimeError(f"the container did not start: {out[-300:]}")
        return self

    async def __aexit__(self, *_): await self._docker("kill", self.name)

    async def _docker(self, *args, stdin=None):
        p = await asyncio.create_subprocess_exec("docker", *args, stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        out, _ = await p.communicate(stdin); return p.returncode, out.decode(errors="replace")

    async def write(self, path, content):
        if not NAME.fullmatch(path): raise ValueError("use a simple relative path, such as method.py")
        code, out = await self._docker("exec", "-i", self.name, "sh", "-c", 'mkdir -p "$(dirname "$1")" && cat > "$1"', "sh", path, stdin=content.encode())
        if code: raise ValueError(out[-300:])

    async def read(self, path, size=200_000):
        if not NAME.fullmatch(path): raise ValueError("use a simple relative path, such as method.py")
        code, out = await self._docker("exec", self.name, "head", "-c", str(size), path)
        if code: raise ValueError(f"there is no file {path}")
        return out

    async def files(self):
        """The text files that the agent wrote."""
        _, out = await self._docker("exec", self.name, "find", ".", "-type", "f", "-size", "-200k", "(", "-name", "*.py", "-o", "-name", "*.json", "-o", "-name", "*.md", ")", "-not", "-path", "*/.*")
        return {p: await self.read(p) for p in sorted(x[2:] for x in out.split("\n") if x) if NAME.fullmatch(p)}

    async def run(self, command, seconds=120, shown=SHOWN):
        """Exit code and the end of the output. `timeout` runs inside, so nothing keeps working after the limit."""
        code, out = await self._docker("exec", self.name, "timeout", "-k", "5", str(seconds), "sh", "-c", command)
        if code in (124, 137): out += f"\n(stopped: over {seconds} seconds or too much memory)"
        return code, out if len(out) <= shown else out[:shown // 3] + "\n...\n" + out[-2 * shown // 3:]
