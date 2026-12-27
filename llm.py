"""The only door to the paid API: saved answers, the spending cap and the provider choice live here."""
import asyncio, contextvars, hashlib, json, os, time
from pathlib import Path

import httpx2 as httpx
from anthropic import AsyncAnthropic
from dotenv import dotenv_values
from google.adk.models.anthropic_llm import AnthropicLlm

ROOT = Path(__file__).parent
MODEL = "deepseek/deepseek-v4.1-flash-1214"
PROVIDER = {"only": ["doubleword/fp8"], "allow_fallbacks": False, "data_collection": "deny"}  # one provider: same weights, warm cache
PRICE = {"input": 0.05e-6, "cached": 0.002e-6, "output": 0.30e-6}  # US$ per token, 2026-12-26; used for the reserve only
PROJECT_CAP = 8.00  # US$, every run ever made
MAX_TOKENS = 4000

RUN = contextvars.ContextVar("run", default=None)  # the Meter of the current run


class BudgetExceeded(BaseException):
    """BaseException, so no framework turns it into a retry or an answer."""


class Meter:
    """What one run used. `attempt` is part of the saved-answer key, so repeats are new attempts."""
    def __init__(self, name, attempt=1, cap=0.03):
        self.name, self.attempt, self.cap = name, attempt, cap
        self.usd = self.paid_usd = 0.0
        self.calls = self.saved_calls = self.input = self.cached = self.output = 0


class Transport(httpx.AsyncBaseTransport):
    def __init__(self, folder=ROOT / "runs", inner=None, project_cap=PROJECT_CAP):
        self.folder, self.project_cap = Path(folder), project_cap
        (self.folder / "llm").mkdir(parents=True, exist_ok=True)
        self.ledger = self.folder / "ledger.jsonl"
        self.inner = inner or httpx.AsyncHTTPTransport()
        self.reserved = 0.0
        self.spent = sum(json.loads(l)["usd"] for l in self.ledger.open()) if self.ledger.exists() else 0.0

    async def handle_async_request(self, request):
        meter = RUN.get()
        if meter is None:
            raise RuntimeError("paid call outside a run")
        body = json.loads(await request.aread())
        body["provider"] = PROVIDER
        # The key ignores who asks: react_verifier continues from the exact answers react got, so their difference is the verifier.
        key = hashlib.sha256(json.dumps([body, meter.attempt], sort_keys=True).encode()).hexdigest()
        body["session_id"] = f"{meter.name}-{meter.attempt}"[:256]  # keeps a run on one warm cache
        path = self.folder / "llm" / f"{key}.json"
        if path.exists():
            data = json.loads(path.read_text())
            meter.saved_calls += 1
        else:
            data = await self._pay(request, body, meter, path)
            if isinstance(data, httpx.Response):
                return data  # an error: never saved
        usage = data["usage"]
        meter.calls += 1
        meter.usd += usage["cost"]
        meter.input += usage.get("input_tokens", 0)
        meter.cached += usage.get("cache_read_input_tokens") or 0
        meter.output += usage.get("output_tokens", 0)
        return httpx.Response(200, json=data, request=request)

    async def _pay(self, request, body, meter, path):
        # Worst case of this call: about 3 characters per token, nothing cached, full output.
        reserve = len(json.dumps(body)) / 3 * PRICE["input"] + body["max_tokens"] * PRICE["output"]
        if meter.usd + reserve > meter.cap:
            raise BudgetExceeded(f"run cap ${meter.cap}")
        if self.spent + self.reserved + reserve > self.project_cap:
            raise BudgetExceeded(f"project cap ${self.project_cap}")
        self.reserved += reserve
        try:
            headers = {k: v for k, v in request.headers.items() if k.lower() not in ("content-length", "x-api-key")}
            sent = httpx.Request("POST", request.url, headers=headers, content=json.dumps(body).encode(), extensions=request.extensions)
            started = time.time()
            response = await self.inner.handle_async_request(sent)
            raw = await response.aread()
            if response.status_code != 200:
                return httpx.Response(response.status_code, content=raw, request=request,
                                      headers={k: v for k, v in response.headers.items() if k.lower() in ("content-type", "retry-after")})
            data = json.loads(raw)
            usage = data.get("usage") or {}
            known = usage.get("cost") is not None
            usage["cost"] = usage["cost"] if known else reserve  # unknown cost counts as the worst case
            data["usage"] = usage
            self.spent += usage["cost"]
            meter.paid_usd += usage["cost"]
            with self.ledger.open("a") as f:
                f.write(json.dumps({"at": time.strftime("%FT%TZ", time.gmtime()), "run": meter.name, "attempt": meter.attempt, "usd": usage["cost"],
                                    "cost_reported": known, "seconds": round(time.time() - started, 2), "provider": data.get("provider"), "model": data.get("model")}) + "\n")
            tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(data)); tmp.replace(path)
            return data
        finally:
            self.reserved -= reserve


_transport = None


def model(transport=None):
    """ADK's own Anthropic class pointed at OpenRouter's Anthropic-format endpoint."""
    global _transport
    if transport is None:
        key = os.environ.get("OPENROUTER_API_KEY") or dotenv_values(ROOT / ".env").get("OPENROUTER_API_KEY")
        if not key:
            raise SystemExit("Write your key in final_evaluation/.env: OPENROUTER_API_KEY=...")
        transport = _transport = _transport or Transport()
    else:
        key = "test"
    client = AsyncAnthropic(auth_token=key, api_key=None, base_url="https://openrouter.ai/api", max_retries=3,
                            http_client=httpx.AsyncClient(transport=transport, timeout=180))
    return AnthropicLlm(model=MODEL, max_tokens=MAX_TOKENS, client=client)
