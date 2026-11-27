"""Default OpenRouter models per role. Override any role with the env var PYD_MODEL_<ROLE> (e.g. PYD_MODEL_PAINT)."""
import os

DEFAULTS = {
    "fast": "anthropic/claude-haiku-5.5",      # task-card tier fast
    "standard": "anthropic/claude-sonnet-5.5",  # task-card tier standard (slug unverified)
    "deep": "anthropic/claude-opus-5.5",        # task-card tier deep (slug unverified)
    "paint": "google/gemini-nano-banana-2.1",   # image model for the paint-over
    "judge": "google/gemini-4-argon",           # vision judge of painted images
    "vision": "google/gemini-4-argon",          # plan reading on images
}


def model(role):
    return os.environ.get(f"PYD_MODEL_{role.upper()}") or DEFAULTS[role]
