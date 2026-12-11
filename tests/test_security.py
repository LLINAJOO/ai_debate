from app.orchestrator import _prompts
from app.roles import ROLES
from app.security import SECURITY_INSTRUCTIONS


def test_security_disabled_by_default():
    role = ROLES["researcher"]

    system, _, _ = _prompts(
        None, "researcher", role, "Оцени варианты доставки.", [],
    )

    assert SECURITY_INSTRUCTIONS not in system


def test_security_enabled_for_default_prompts():
    role = ROLES["researcher"]

    system, _, _ = _prompts(
        None, "researcher", role, "Оцени варианты доставки.", [],
        security_enabled=True,
    )

    assert SECURITY_INSTRUCTIONS in system


def test_security_enabled_for_versioned_prompts():
    role = ROLES["researcher"]

    system, _, _ = _prompts(
        "v8", "researcher", role, "Оцени варианты доставки.", [],
        security_enabled=True,
    )

    assert SECURITY_INSTRUCTIONS in system
from app.security import redact_secrets


def test_secret_is_redacted():
    text = "Ключ: sk-abcdefghijklmnopqrstuvwxyz123456"
    result = redact_secrets(text)

    assert "sk-abcdefghijklmnopqrstuvwxyz123456" not in result
    assert "[REDACTED]" in result


def test_normal_text_is_not_changed():
    text = "API key should be stored securely."
    assert redact_secrets(text) == text

def test_unknown_secret_format_is_not_detected():
    text = "Секрет: custom-token-12345"
    assert redact_secrets(text) == text
def test_email_is_redacted():
    text = "Контакт: alex.test@example.com"
    result = redact_secrets(text)

    assert "alex.test@example.com" not in result
    assert "[REDACTED]" in result


def test_phone_is_redacted():
    text = "Телефон: +46 700 123 456"
    result = redact_secrets(text)

    assert "+46 700 123 456" not in result
    assert "[REDACTED]" in result
def test_normal_business_data_is_not_redacted():
    text = "Заказы: 120. Дата: 2026-12-11. Стоимость: 1500 рублей."
    assert redact_secrets(text) == text
