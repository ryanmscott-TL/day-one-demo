"""
Remote-control spawn server: accept HTTP requests to spawn Claude agents.

POST /spawn  — spawn an agent with a given prompt and optional subagent definitions
GET  /health — liveness check
"""

import asyncio
import logging
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from claude_agent_sdk import (
    AgentDefinition,
    ClaudeAgentOptions,
    ResultMessage,
    SystemMessage,
    query,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

app = FastAPI(title="Remote-Control Spawn Server", version="0.1.0")


# ── request / response models ────────────────────────────────────────────────

class SubagentDef(BaseModel):
    description: str
    prompt: str
    tools: list[str] = ["Read", "Glob", "Grep"]


class SpawnRequest(BaseModel):
    prompt: str
    allowed_tools: list[str] = ["Read", "Glob", "Grep"]
    # Named subagents the top-level agent may spawn.
    # Key = agent name; value = definition.
    agents: dict[str, SubagentDef] = {}
    max_turns: int = 10


class SpawnResponse(BaseModel):
    session_id: str | None
    result: str
    stop_reason: str | None


# ── endpoints ────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/spawn", response_model=SpawnResponse)
async def spawn(req: SpawnRequest):
    """Spawn a Claude agent and return its final result."""
    log.info("Spawning agent | prompt=%r tools=%s agents=%s",
             req.prompt[:80], req.allowed_tools, list(req.agents))

    agent_defs: dict[str, AgentDefinition] = {
        name: AgentDefinition(
            description=a.description,
            prompt=a.prompt,
            tools=a.tools,
        )
        for name, a in req.agents.items()
    }

    # If subagents are defined, the orchestrator needs the Agent tool.
    allowed = list(req.allowed_tools)
    if agent_defs and "Agent" not in allowed:
        allowed.append("Agent")

    session_id: str | None = None
    result_text: str = ""
    stop_reason: str | None = None

    try:
        async for msg in query(
            prompt=req.prompt,
            options=ClaudeAgentOptions(
                allowed_tools=allowed,
                agents=agent_defs,
                max_turns=req.max_turns,
            ),
        ):
            if isinstance(msg, SystemMessage) and msg.subtype == "init":
                session_id = msg.data.get("session_id")
                log.info("Session started: %s", session_id)

            elif isinstance(msg, ResultMessage):
                result_text = msg.result
                stop_reason = msg.stop_reason
                log.info("Agent finished | stop_reason=%s session=%s",
                         stop_reason, session_id)

    except Exception as exc:
        log.exception("Agent error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return SpawnResponse(
        session_id=session_id,
        result=result_text,
        stop_reason=stop_reason,
    )


@app.post("/spawn/stream")
async def spawn_stream(req: SpawnRequest):
    """Spawn an agent and stream back its messages as newline-delimited JSON."""
    import json

    agent_defs: dict[str, AgentDefinition] = {
        name: AgentDefinition(
            description=a.description,
            prompt=a.prompt,
            tools=a.tools,
        )
        for name, a in req.agents.items()
    }

    allowed = list(req.allowed_tools)
    if agent_defs and "Agent" not in allowed:
        allowed.append("Agent")

    async def event_stream():
        async for msg in query(
            prompt=req.prompt,
            options=ClaudeAgentOptions(
                allowed_tools=allowed,
                agents=agent_defs,
                max_turns=req.max_turns,
            ),
        ):
            payload: dict[str, Any] = {"type": type(msg).__name__}

            if isinstance(msg, SystemMessage):
                payload["subtype"] = msg.subtype
                payload["data"] = msg.data
            elif isinstance(msg, ResultMessage):
                payload["result"] = msg.result
                payload["stop_reason"] = msg.stop_reason

            yield json.dumps(payload) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8080, reload=False)
