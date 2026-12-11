"""
Tiny AI agent for the "Build & Deploy an AI Agent on Akash" workshop.

An agent = an LLM in a loop that can call tools.
  1. We send the question + a list of tools to the model.
  2. The model replies with JSON: either {"tool": ..., "input": ...} or {"answer": ...}.
  3. If it asked for a tool, we run it, give the result back, and loop.

Python standard library only -> no pip install, no Docker build needed.
The LLM runs on AkashML (OpenAI-compatible inference on Akash GPUs).

Env vars:
  AKASHML_API_KEY  (required)  your key from akashml.com
  MODEL            (optional)  model id; if empty we pick one from /v1/models
  BASE_URL         (optional)  default https://api.akashml.com/v1
  PORT             (optional)  default 8080
"""
import ast, datetime, json, operator, os, re, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from dotenv import load_dotenv

load_dotenv()


API_KEY = os.getenv("AKASHML_API_KEY")
BASE_URL = os.getenv("BASE_URL", "https://api.akashml.com/v1").rstrip("/")
MODEL = os.getenv("MODEL", "")
PORT = int(os.getenv("PORT", "8080"))
MAX_STEPS = 6


# ---------------------------------------------------------------- tools ----
def calculator(expr):
    """Safely evaluate arithmetic like '(12.5 * 4) / 3'."""
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
           ast.USub: operator.neg}

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.operand))
        raise ValueError("only numbers and + - * / ** % allowed")

    return str(ev(ast.parse(str(expr), mode="eval").body))


def current_time(_=""):
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def weather(city):
    """Live weather from open-meteo.com (free, no key)."""
    q = urllib.parse.quote(str(city))
    geo = http_json(f"https://geocoding-api.open-meteo.com/v1/search?name={q}&count=1")
    if not geo.get("results"):
        return f"city not found: {city}"
    p = geo["results"][0]
    w = http_json("https://api.open-meteo.com/v1/forecast?latitude=%s&longitude=%s"
                  "&current=temperature_2m,wind_speed_10m" % (p["latitude"], p["longitude"]))
    c = w["current"]
    return f"{p['name']}, {p.get('country', '')}: {c['temperature_2m']}°C, wind {c['wind_speed_10m']} km/h"


TOOLS = {
    "calculator": (calculator, "do maths. input: an arithmetic expression, e.g. '23*7+1'"),
    "current_time": (current_time, "get the current date and time (UTC). input: empty string"),
    "weather": (weather, "get the live weather for a city. input: city name, e.g. 'London'"),
}

def system_prompt():
    """Built on every request, so tools you add to TOOLS appear automatically."""
    tools = "\n".join(f"- {name}: {desc}" for name, (_, desc) in TOOLS.items())
    return f"""You are a helpful agent. You can use these tools:
{tools}

Reply with ONE JSON object and nothing else:
  {{"tool": "<tool name>", "input": "<tool input>"}}   to use a tool, or
  {{"answer": "<your final answer>"}}                  when you are done.
Use a tool whenever it helps (always use calculator for maths)."""


# ------------------------------------------------------------------ LLM ----
def http_json(url, body=None, headers=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={
        "Content-Type": "application/json", "User-Agent": "akash-workshop-agent", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def auth():
    return {"Authorization": f"Bearer {API_KEY}"}


def pick_model():
    """Use MODEL if set, otherwise choose a small, cheap model from the provider's list."""
    if MODEL:
        return MODEL
    ids = [m["id"] for m in http_json(f"{BASE_URL}/models", headers=auth()).get("data", [])]
    for hint in ("gpt-oss-20b", "gpt-oss", "qwen", "llama"):
        for i in ids:
            if hint in i.lower():
                return i
    return ids[0]


def chat(messages):
    r = http_json(f"{BASE_URL}/chat/completions", {
        "model": ACTIVE_MODEL, "messages": messages, "temperature": 0}, headers=auth())
    return r["choices"][0]["message"].get("content") or ""


def parse_json(text):
    """Models sometimes wrap JSON in prose or ```fences``` - grab the first {...}."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else {"answer": text.strip()}
    except json.JSONDecodeError:
        return {"answer": text.strip()}


# ---------------------------------------------------------- agent loop ----
def run_agent(question):
    messages = [{"role": "system", "content": system_prompt()},
                {"role": "user", "content": question}]
    steps = []
    for _ in range(MAX_STEPS):
        reply = chat(messages)
        action = parse_json(reply)
        messages.append({"role": "assistant", "content": reply})
        if "answer" in action:
            return {"answer": str(action["answer"]), "steps": steps}
        name, arg = action.get("tool"), action.get("input", "")
        try:
            result = TOOLS[name][0](arg) if name in TOOLS else f"unknown tool: {name}"
        except Exception as e:  # show errors to the model so it can recover
            result = f"error: {e}"
        steps.append({"tool": name, "input": arg, "result": result})
        messages.append({"role": "user", "content": f"Tool result: {result}"})
    return {"answer": "Stopped: too many steps.", "steps": steps}


# ------------------------------------------------------------ web page ----
PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>My Akash Agent</title>
<style>body{font:16px system-ui;max-width:680px;margin:40px auto;padding:0 16px;color:#111}
input{width:75%;padding:10px;font-size:16px}button{padding:10px 16px;font-size:16px;background:#ff414c;color:#fff;border:0;border-radius:6px}
.step{font:13px monospace;background:#f4f4f5;padding:8px;margin:6px 0;border-radius:6px}.ans{font-size:18px;margin-top:16px}</style>
<h1>&#129302; My agent on Akash</h1><p>Model: <code>__MODEL__</code></p>
<form id=f><input id=q placeholder="What's 17% of 2,340? / Weather in Lagos?" autofocus> <button>Ask</button></form>
<div id=out></div>
<script>
f.onsubmit = async e => { e.preventDefault(); out.innerHTML = "Thinking...";
  const r = await fetch("/ask", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({question:q.value})});
  const d = await r.json(); const esc = s => String(s).replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
  out.innerHTML = (d.steps||[]).map(s => `<div class=step>&#128295; ${esc(s.tool)}(${esc(s.input)}) &rarr; ${esc(s.result)}</div>`).join("")
    + `<div class=ans>${esc(d.answer || d.error)}</div>`; };
</script>"""


class Handler(BaseHTTPRequestHandler):
    def send(self, code, body, ctype):
        b = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            return self.send(200, "ok", "text/plain")
        self.send(200, PAGE.replace("__MODEL__", ACTIVE_MODEL), "text/html; charset=utf-8")

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            q = json.loads(self.rfile.read(n) or b"{}").get("question", "").strip()[:500]
            out = run_agent(q) if q else {"error": "empty question"}
        except Exception as e:
            out = {"error": f"{type(e).__name__}: {e}"}
        self.send(200, json.dumps(out), "application/json")


if __name__ == "__main__":
    if not API_KEY:
        raise SystemExit("Set AKASHML_API_KEY")
    ACTIVE_MODEL = pick_model()
    print(f"Agent ready on :{PORT} using model {ACTIVE_MODEL}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()