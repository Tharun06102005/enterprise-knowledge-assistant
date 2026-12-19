"""Settings persistence helpers and prompt tone definitions."""

from sqlalchemy.orm import Session

from app.models import AppSettings

SETTINGS_ROW_ID = 1
DEFAULT_COMPANY_NAME = "Enterprise"
DEFAULT_ASSISTANT_TONE = "professional"
DEFAULT_TOP_K = 4

TONE_INSTRUCTIONS: dict[str, str] = {
    "professional": "Use a clear, polite, and professional tone suitable for workplace communication.",
    "concise": "Be concise and direct. Keep answers brief using short sentences or bullet points.",
    "friendly": "Use a warm, approachable, and helpful tone while remaining accurate.",
    "technical": "Use precise technical terminology and structured explanations with exact details.",
}

ALLOWED_TONES = tuple(TONE_INSTRUCTIONS.keys())


def get_or_create_settings(db: Session) -> AppSettings:
    """Return the singleton AppSettings row, creating it with defaults if missing."""
    settings = db.get(AppSettings, SETTINGS_ROW_ID)
    if settings is None:
        settings = AppSettings(
            id=SETTINGS_ROW_ID,
            company_name=DEFAULT_COMPANY_NAME,
            assistant_tone=DEFAULT_ASSISTANT_TONE,
            top_k=DEFAULT_TOP_K,
        )
        db.add(settings)
        db.commit()
        db.refresh(settings)
    return settings


def get_tone_instruction(tone: str) -> str:
    """Return the prompt guideline corresponding to an assistant tone."""
    return TONE_INSTRUCTIONS.get(tone.lower(), TONE_INSTRUCTIONS[DEFAULT_ASSISTANT_TONE])
