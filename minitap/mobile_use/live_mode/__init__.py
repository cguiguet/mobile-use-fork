"""
Voice-to-Action Live Mode for mobile-use.

This module provides real-time voice command support with live screen mirroring,
enabling hands-free phone control through natural language voice commands.
"""

from minitap.mobile_use.live_mode.server import start_live_mode

__all__ = ["start_live_mode"]
