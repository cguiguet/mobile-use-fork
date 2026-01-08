"""
Screen streaming service for live mode.

Captures screenshots from the connected device at regular intervals
and provides them for streaming to the web UI.
"""

import asyncio
import base64
from io import BytesIO
from typing import Callable

from PIL import Image

from minitap.mobile_use.controllers.unified_controller import UnifiedMobileController
from minitap.mobile_use.context import MobileUseContext
from minitap.mobile_use.utils.logger import get_logger

logger = get_logger(__name__)


class ScreenStreamer:
    """Captures and streams device screenshots."""

    def __init__(
        self,
        ctx: MobileUseContext,
        fps: float = 2.0,
        quality: int = 70,
        max_width: int = 540,
    ):
        self.ctx = ctx
        self.controller = UnifiedMobileController(ctx)
        self.fps = fps
        self.quality = quality
        self.max_width = max_width
        self._running = False
        self._task: asyncio.Task | None = None
        self._latest_frame: str | None = None
        self._frame_callbacks: list[Callable[[str], None]] = []

    @property
    def latest_frame(self) -> str | None:
        """Get the latest captured frame as base64 JPEG."""
        return self._latest_frame

    def add_frame_callback(self, callback: Callable[[str], None]) -> None:
        """Add a callback to be called when a new frame is captured."""
        self._frame_callbacks.append(callback)

    def remove_frame_callback(self, callback: Callable[[str], None]) -> None:
        """Remove a frame callback."""
        if callback in self._frame_callbacks:
            self._frame_callbacks.remove(callback)

    async def capture_frame(self) -> str | None:
        """Capture a single frame and return as base64 JPEG."""
        try:
            # take_screenshot returns base64 encoded PNG data directly
            screenshot_base64 = await self.controller.take_screenshot()
            if not screenshot_base64:
                return None

            # Decode the base64 PNG and convert to optimized JPEG
            screenshot_bytes = base64.b64decode(screenshot_base64)
            with Image.open(BytesIO(screenshot_bytes)) as img:
                # Resize if needed for bandwidth optimization
                if img.width > self.max_width:
                    ratio = self.max_width / img.width
                    new_size = (self.max_width, int(img.height * ratio))
                    img = img.resize(new_size, Image.Resampling.LANCZOS)

                # Convert to JPEG for smaller size
                if img.mode in ("RGBA", "P"):
                    img = img.convert("RGB")

                buffer = BytesIO()
                img.save(buffer, format="JPEG", quality=self.quality)
                frame_data = base64.b64encode(buffer.getvalue()).decode("utf-8")
                return frame_data

        except Exception as e:
            logger.error(f"Error capturing frame: {e}")
            return None

    async def _stream_loop(self) -> None:
        """Main streaming loop."""
        interval = 1.0 / self.fps
        while self._running:
            try:
                frame = await self.capture_frame()
                if frame:
                    self._latest_frame = frame
                    for callback in self._frame_callbacks:
                        try:
                            callback(frame)
                        except Exception as e:
                            logger.error(f"Frame callback error: {e}")
            except Exception as e:
                logger.error(f"Stream loop error: {e}")

            await asyncio.sleep(interval)

    async def start(self) -> None:
        """Start the screen streaming."""
        if self._running:
            return

        self._running = True
        self._task = asyncio.create_task(self._stream_loop())
        logger.info(f"Screen streamer started at {self.fps} FPS")

    async def stop(self) -> None:
        """Stop the screen streaming."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        logger.info("Screen streamer stopped")
