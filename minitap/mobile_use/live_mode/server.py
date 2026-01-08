"""
FastAPI server for Voice-to-Action Live Mode.

Provides WebSocket endpoints for real-time screen streaming and voice command processing.
"""

import asyncio
import json
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from shutil import which
from typing import Any

from adbutils import AdbClient
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from uuid_utils import uuid7

from minitap.mobile_use.clients.ios_client_config import (
    IdbClientConfig,
    IosClientConfig,
    WdaClientConfig,
)
from minitap.mobile_use.config import initialize_llm_config, settings
from minitap.mobile_use.context import DeviceContext, DevicePlatform, MobileUseContext
from minitap.mobile_use.controllers.platform_specific_commands_controller import get_first_device
from minitap.mobile_use.live_mode.screen_streamer import ScreenStreamer
from minitap.mobile_use.live_mode.voice_processor import (
    CommandStatus,
    VoiceCommand,
    VoiceCommandProcessor,
)
from minitap.mobile_use.sdk import Agent
from minitap.mobile_use.sdk.builders import Builders
from minitap.mobile_use.sdk.types.task import AgentProfile
from minitap.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)

# Global state for the live mode
_live_mode_state: dict[str, Any] = {
    "agent": None,
    "ctx": None,
    "screen_streamer": None,
    "voice_processor": None,
    "connected_clients": set(),
}


class ConnectionManager:
    """Manages WebSocket connections."""

    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        """Broadcast a message to all connected clients."""
        disconnected = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                disconnected.append(connection)

        for conn in disconnected:
            self.disconnect(conn)


manager = ConnectionManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for the FastAPI app."""
    logger.info("Starting Live Mode server...")
    yield
    # Cleanup
    if _live_mode_state["screen_streamer"]:
        await _live_mode_state["screen_streamer"].stop()
    if _live_mode_state["voice_processor"]:
        await _live_mode_state["voice_processor"].stop()
    if _live_mode_state["agent"]:
        await _live_mode_state["agent"].clean()
    logger.info("Live Mode server stopped")


app = FastAPI(
    title="Mobile-Use Live Mode",
    description="Voice-to-Action Live Mode for mobile-use",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/", response_class=HTMLResponse)
async def get_index():
    """Serve the main HTML page."""
    index_path = static_dir / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return HTMLResponse(content="<h1>Live Mode - Static files not found</h1>")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "ok",
        "initialized": _live_mode_state["agent"] is not None,
        "streaming": _live_mode_state["screen_streamer"] is not None
        and _live_mode_state["screen_streamer"]._running,
    }


@app.websocket("/ws/screen")
async def websocket_screen(websocket: WebSocket):
    """WebSocket endpoint for screen streaming."""
    await manager.connect(websocket)
    logger.info("Screen WebSocket client connected")

    try:
        streamer = _live_mode_state.get("screen_streamer")
        if not streamer:
            await websocket.send_json({"type": "error", "message": "Screen streamer not initialized"})
            return

        # Send frames as they come
        async def send_frame(frame: str):
            try:
                await websocket.send_json({"type": "frame", "data": frame})
            except Exception:
                pass

        # Add callback for new frames
        frame_queue: asyncio.Queue[str] = asyncio.Queue()

        def on_frame(frame: str):
            try:
                frame_queue.put_nowait(frame)
            except asyncio.QueueFull:
                pass

        streamer.add_frame_callback(on_frame)

        try:
            while True:
                # Wait for new frame or client message
                try:
                    frame = await asyncio.wait_for(frame_queue.get(), timeout=0.1)
                    await websocket.send_json({"type": "frame", "data": frame})
                except asyncio.TimeoutError:
                    pass

                # Check for client messages (ping/pong)
                try:
                    data = await asyncio.wait_for(websocket.receive_text(), timeout=0.01)
                    if data == "ping":
                        await websocket.send_json({"type": "pong"})
                except asyncio.TimeoutError:
                    pass

        finally:
            streamer.remove_frame_callback(on_frame)

    except WebSocketDisconnect:
        logger.info("Screen WebSocket client disconnected")
    finally:
        manager.disconnect(websocket)


@app.websocket("/ws/commands")
async def websocket_commands(websocket: WebSocket):
    """WebSocket endpoint for voice commands."""
    await manager.connect(websocket)
    logger.info("Commands WebSocket client connected")

    try:
        processor = _live_mode_state.get("voice_processor")
        if not processor:
            await websocket.send_json(
                {"type": "error", "message": "Voice processor not initialized"}
            )
            return

        # Status update callback
        async def send_status(command: VoiceCommand):
            try:
                await websocket.send_json({
                    "type": "command_status",
                    "command": {
                        "id": command.id,
                        "text": command.text,
                        "status": command.status.value,
                        "result": command.result,
                        "error": command.error,
                        "timestamp": command.timestamp.isoformat(),
                    },
                })
            except Exception:
                pass

        # Wrapper for sync callback
        def on_status(command: VoiceCommand):
            asyncio.create_task(send_status(command))

        processor.add_status_callback(on_status)

        try:
            # Send initial state
            await websocket.send_json({
                "type": "init",
                "history": [
                    {
                        "id": cmd.id,
                        "text": cmd.text,
                        "status": cmd.status.value,
                        "result": cmd.result,
                        "error": cmd.error,
                        "timestamp": cmd.timestamp.isoformat(),
                    }
                    for cmd in processor.command_history
                ],
                "is_busy": processor.is_busy,
            })

            while True:
                data = await websocket.receive_text()
                message = json.loads(data)

                if message.get("type") == "command":
                    # New voice command
                    text = message.get("text", "").strip()
                    if text:
                        command_id = str(uuid.uuid4())
                        await processor.queue_command(command_id, text)
                        await websocket.send_json({
                            "type": "command_queued",
                            "id": command_id,
                        })

                elif message.get("type") == "cancel":
                    # Cancel current command
                    cancelled = await processor.cancel_current()
                    await websocket.send_json({
                        "type": "cancel_result",
                        "cancelled": cancelled,
                    })

                elif message.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})

        finally:
            processor.remove_status_callback(on_status)

    except WebSocketDisconnect:
        logger.info("Commands WebSocket client disconnected")
    except Exception as e:
        logger.error(f"Commands WebSocket error: {e}")
    finally:
        manager.disconnect(websocket)


async def initialize_live_mode(
    max_steps: int = 30,
    fps: float = 2.0,
) -> None:
    """Initialize the live mode components."""
    logger.info("Initializing Live Mode...")

    # Initialize LLM config
    llm_config = initialize_llm_config()
    agent_profile = AgentProfile(name="default", llm_config=llm_config)
    config = Builders.AgentConfig.with_default_profile(profile=agent_profile)

    if settings.ADB_HOST:
        config.with_adb_server(host=settings.ADB_HOST, port=settings.ADB_PORT)

    # Create and initialize agent
    agent = Agent(config=config.build())
    await agent.init(
        retry_count=int(os.getenv("MOBILE_USE_HEALTH_RETRIES", 5)),
        retry_wait_seconds=int(os.getenv("MOBILE_USE_HEALTH_DELAY", 2)),
    )

    _live_mode_state["agent"] = agent

    # Get the device context from the agent
    device_ctx = agent._device_context
    if not device_ctx:
        raise RuntimeError("Failed to get device context from agent")

    # Create MobileUseContext for the screen streamer
    trace_id = str(uuid7())
    mobile_ctx = MobileUseContext(
        trace_id=trace_id,
        device=device_ctx,
        llm_config=llm_config,
        adb_client=agent._adb_client,
        ui_adb_client=agent._ui_adb_client,
        ios_client=agent._ios_client,
    )
    _live_mode_state["ctx"] = mobile_ctx

    # Initialize screen streamer
    screen_streamer = ScreenStreamer(ctx=mobile_ctx, fps=fps)
    await screen_streamer.start()
    _live_mode_state["screen_streamer"] = screen_streamer

    # Initialize voice processor - pass the agent directly so it can use run_task
    voice_processor = VoiceCommandProcessor(agent=agent, max_steps=max_steps)
    await voice_processor.start()
    _live_mode_state["voice_processor"] = voice_processor

    logger.info("Live Mode initialized successfully")


async def start_live_mode(
    host: str = "0.0.0.0",
    port: int = 12000,
    max_steps: int = 30,
    fps: float = 2.0,
) -> None:
    """Start the Live Mode server."""
    import uvicorn

    # Initialize components before starting server
    await initialize_live_mode(max_steps=max_steps, fps=fps)

    # Run the server
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="info",
    )
    server = uvicorn.Server(config)
    await server.serve()
