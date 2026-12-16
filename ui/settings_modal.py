"""
Settings dialog bridge for ClaimGuard AI (backward-compatible entrypoint).
Delegates to the unified Model Settings page implementation.
"""

from ui.pages.model_settings import render_model_settings


def render_settings_dialog():
    """Render the configuration settings panel."""
    render_model_settings()
