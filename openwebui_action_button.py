"""
title: Open RAG Visual Control Panel
author: Antigravity RAG Team
description: Adds a direct clickable button below chat messages in Open WebUI to launch the RAG Visual Control Panel at http://localhost:8005.
version: 1.1.0
"""

from typing import Optional, Callable, Awaitable
from pydantic import BaseModel, Field

class Action:
    class Valves(BaseModel):
        DASHBOARD_URL: str = Field(
            default="http://localhost:8005",
            description="URL to the RAG Visual Control Panel Dashboard"
        )

    def __init__(self):
        self.valves = self.Valves()

    async def action(
        self,
        body: dict,
        __user__: dict = None,
        __event_emitter__: Callable[[dict], Awaitable[None]] = None,
    ) -> Optional[dict]:
        url = self.valves.DASHBOARD_URL
        msg = f"\n\n---\n🔗 **[🚀 Click Here to Open RAG Visual Control Panel]({url})**\n\nDirect Link: [{url}]({url})\n"
        if __event_emitter__:
            await __event_emitter__({
                "type": "message",
                "data": {"content": msg}
            })
        return {"content": msg}
