"""
Remote-control spawn client: demonstrate spawning agents via the HTTP API.

Usage:
    python client.py                    # run all demos
    python client.py simple             # single-agent spawn
    python client.py subagents          # orchestrator + subagents
    python client.py stream             # streaming spawn
"""

import json
import sys

import httpx

BASE = "http://localhost:8080"


def check_health(client: httpx.Client) -> None:
    r = client.get(f"{BASE}/health")
    r.raise_for_status()
    print("Server status:", r.json()["status"])


# ── demo 1: simple single-agent spawn ────────────────────────────────────────

def demo_simple(client: httpx.Client) -> None:
    print("\n=== Demo 1: simple agent spawn ===")

    payload = {
        "prompt": "What Python version is available on this system? Run `python3 --version`.",
        "allowed_tools": ["Bash"],
        "max_turns": 5,
    }

    r = client.post(f"{BASE}/spawn", json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()

    print(f"Session : {data['session_id']}")
    print(f"Result  : {data['result']}")
    print(f"Reason  : {data['stop_reason']}")


# ── demo 2: orchestrator spawning named subagents ─────────────────────────────

def demo_subagents(client: httpx.Client) -> None:
    print("\n=== Demo 2: orchestrator + subagents ===")

    payload = {
        "prompt": (
            "Use the file-lister agent to list all Python files in the current "
            "directory, then summarise what you found."
        ),
        "allowed_tools": ["Agent"],
        "agents": {
            "file-lister": {
                "description": "Lists files matching a pattern in the workspace.",
                "prompt": "You find files by pattern and report their names.",
                "tools": ["Glob"],
            }
        },
        "max_turns": 10,
    }

    r = client.post(f"{BASE}/spawn", json=payload, timeout=180)
    r.raise_for_status()
    data = r.json()

    print(f"Session : {data['session_id']}")
    print(f"Result  : {data['result']}")
    print(f"Reason  : {data['stop_reason']}")


# ── demo 3: streaming spawn ───────────────────────────────────────────────────

def demo_stream(client: httpx.Client) -> None:
    print("\n=== Demo 3: streaming spawn ===")

    payload = {
        "prompt": "Say hello and list three interesting facts about Python.",
        "allowed_tools": [],
        "max_turns": 3,
    }

    with client.stream("POST", f"{BASE}/spawn/stream", json=payload, timeout=120) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            msg = json.loads(line)
            mtype = msg.get("type", "")
            if mtype == "ResultMessage":
                print(f"[result]  stop={msg['stop_reason']}")
                print(msg["result"])
            elif mtype == "SystemMessage":
                print(f"[system]  subtype={msg['subtype']} data={msg['data']}")
            else:
                print(f"[{mtype}]")


# ── main ──────────────────────────────────────────────────────────────────────

DEMOS = {
    "simple": demo_simple,
    "subagents": demo_subagents,
    "stream": demo_stream,
}

if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "all"

    with httpx.Client() as c:
        check_health(c)

        if target == "all":
            for fn in DEMOS.values():
                fn(c)
        elif target in DEMOS:
            DEMOS[target](c)
        else:
            print(f"Unknown demo '{target}'. Choose: {', '.join(DEMOS)} or all")
            sys.exit(1)
