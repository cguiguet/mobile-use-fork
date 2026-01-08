"""
Voice command processor for live mode.

Processes voice commands and executes them using the mobile-use agent.
"""

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from minitap.mobile_use.config import initialize_llm_config
from minitap.mobile_use.context import MobileUseContext
from minitap.mobile_use.graph.graph import get_graph
from minitap.mobile_use.graph.state import State
from minitap.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)


class CommandStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class VoiceCommand:
    """Represents a voice command."""

    id: str
    text: str
    timestamp: datetime = field(default_factory=datetime.now)
    status: CommandStatus = CommandStatus.PENDING
    result: str | None = None
    error: str | None = None


class VoiceCommandProcessor:
    """Processes voice commands and executes them on the device."""

    def __init__(self, ctx: MobileUseContext, max_steps: int = 30):
        self.ctx = ctx
        self.max_steps = max_steps
        self._command_queue: asyncio.Queue[VoiceCommand] = asyncio.Queue()
        self._command_history: list[VoiceCommand] = []
        self._current_command: VoiceCommand | None = None
        self._running = False
        self._task: asyncio.Task | None = None
        self._status_callbacks: list[Any] = []
        self._graph = None

    @property
    def current_command(self) -> VoiceCommand | None:
        """Get the currently executing command."""
        return self._current_command

    @property
    def command_history(self) -> list[VoiceCommand]:
        """Get the command history."""
        return self._command_history.copy()

    @property
    def is_busy(self) -> bool:
        """Check if a command is currently being executed."""
        return self._current_command is not None

    def add_status_callback(self, callback: Any) -> None:
        """Add a callback for status updates."""
        self._status_callbacks.append(callback)

    def remove_status_callback(self, callback: Any) -> None:
        """Remove a status callback."""
        if callback in self._status_callbacks:
            self._status_callbacks.remove(callback)

    def _notify_status(self, command: VoiceCommand) -> None:
        """Notify all callbacks of a status change."""
        for callback in self._status_callbacks:
            try:
                callback(command)
            except Exception as e:
                logger.error(f"Status callback error: {e}")

    async def queue_command(self, command_id: str, text: str) -> VoiceCommand:
        """Queue a voice command for execution."""
        command = VoiceCommand(id=command_id, text=text)
        self._command_history.append(command)
        await self._command_queue.put(command)
        self._notify_status(command)
        logger.info(f"Queued command: {text}")
        return command

    async def _execute_command(self, command: VoiceCommand) -> None:
        """Execute a single voice command."""
        command.status = CommandStatus.RUNNING
        self._current_command = command
        self._notify_status(command)

        try:
            logger.info(f"Executing command: {command.text}")

            # Initialize graph if needed
            if self._graph is None:
                self._graph = await get_graph(self.ctx)

            # Create initial state for the command
            initial_state = State(
                goal=command.text,
                max_steps=self.max_steps,
            )

            # Run the graph
            config = {"recursion_limit": self.max_steps * 10}
            final_state = None

            async for event in self._graph.astream(initial_state, config=config):
                # Process events - we can extract progress info here
                if isinstance(event, dict):
                    for node_name, node_output in event.items():
                        if hasattr(node_output, "final_response"):
                            final_state = node_output

            command.status = CommandStatus.COMPLETED
            command.result = "Command executed successfully"
            logger.info(f"Command completed: {command.text}")

        except asyncio.CancelledError:
            command.status = CommandStatus.CANCELLED
            command.error = "Command was cancelled"
            logger.info(f"Command cancelled: {command.text}")
            raise

        except Exception as e:
            command.status = CommandStatus.FAILED
            command.error = str(e)
            logger.error(f"Command failed: {command.text} - {e}")

        finally:
            self._current_command = None
            self._notify_status(command)

    async def _process_loop(self) -> None:
        """Main processing loop for commands."""
        while self._running:
            try:
                # Wait for a command with timeout to allow checking _running
                try:
                    command = await asyncio.wait_for(
                        self._command_queue.get(), timeout=0.5
                    )
                except asyncio.TimeoutError:
                    continue

                await self._execute_command(command)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Process loop error: {e}")

    async def start(self) -> None:
        """Start the command processor."""
        if self._running:
            return

        self._running = True
        self._task = asyncio.create_task(self._process_loop())
        logger.info("Voice command processor started")

    async def stop(self) -> None:
        """Stop the command processor."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info("Voice command processor stopped")

    async def cancel_current(self) -> bool:
        """Cancel the currently executing command."""
        if self._current_command and self._task:
            self._task.cancel()
            return True
        return False
