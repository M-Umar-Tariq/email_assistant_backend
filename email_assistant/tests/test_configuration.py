"""Startup configuration checks: a misconfigured deployment must not start."""

import pytest
from django.test import override_settings

from api.checks import (INSECURE_SECRET_KEY, check_optional_integrations,
                        check_production_configuration, check_required_configuration)

def _ids(messages) -> list[str]:
    return [message.id for message in messages]


class TestRequiredConfiguration:
    def test_a_complete_configuration_reports_nothing(self):
        assert check_required_configuration(None) == []

    @pytest.mark.parametrize("name", ["JWT_SECRET_KEY", "MONGODB_URI",
                                      "MONGODB_DB_NAME", "ENCRYPTION_KEY"])
    def test_a_missing_required_setting_is_an_error(self, name):
        with override_settings(**{name: ""}):
            problems = check_required_configuration(None)
        assert _ids(problems) == [f"api.E001.{name}"]
        assert problems[0].level >= 40, "must block startup"

    def test_whitespace_counts_as_missing(self):
        with override_settings(MONGODB_URI="   "):
            assert _ids(check_required_configuration(None)) == ["api.E001.MONGODB_URI"]

    def test_an_unusable_encryption_key_is_an_error(self):
        with override_settings(ENCRYPTION_KEY="not-a-fernet-key"):
            assert "api.E002" in _ids(check_required_configuration(None))

    def test_a_usable_encryption_key_passes(self):
        from cryptography.fernet import Fernet

        with override_settings(ENCRYPTION_KEY=Fernet.generate_key().decode()):
            assert check_required_configuration(None) == []

    def test_no_message_repeats_a_configured_value(self):
        """A check must name the setting, never leak what it holds."""
        with override_settings(ENCRYPTION_KEY="super-secret-but-invalid"):
            text = " ".join(str(problem) for problem in check_required_configuration(None))
        assert "super-secret" not in text


class TestProductionConfiguration:
    def test_nothing_is_enforced_while_debugging(self):
        with override_settings(DEBUG=True, SECRET_KEY=INSECURE_SECRET_KEY, ALLOWED_HOSTS=["*"]):
            assert check_production_configuration(None) == []

    def test_the_placeholder_secret_key_is_refused_in_production(self):
        with override_settings(DEBUG=False, SECRET_KEY=INSECURE_SECRET_KEY):
            assert "api.E003" in _ids(check_production_configuration(None))

    def test_a_wildcard_allowed_host_is_refused_in_production(self):
        with override_settings(DEBUG=False, ALLOWED_HOSTS=["*"]):
            assert "api.E004" in _ids(check_production_configuration(None))

    def test_a_shared_jwt_secret_is_only_a_warning(self):
        with override_settings(DEBUG=False, SECRET_KEY="shared", JWT_SECRET_KEY="shared"):
            problems = [p for p in check_production_configuration(None) if p.id == "api.W001"]
        assert problems and problems[0].level < 40, "must not block startup"

    def test_a_production_configuration_passes(self):
        with override_settings(DEBUG=False, SECRET_KEY="a-real-key",
                               JWT_SECRET_KEY="another-real-key",
                               ALLOWED_HOSTS=["mail.example.com"]):
            assert check_production_configuration(None) == []


class TestOptionalIntegrations:
    def test_a_missing_optional_key_warns_and_says_what_is_lost(self):
        with override_settings(OPENAI_API_KEY=""):
            problems = [p for p in check_optional_integrations(None)
                        if p.id == "api.W002.OPENAI_API_KEY"]
        assert problems and "unavailable" in str(problems[0])
        assert problems[0].level < 40

    def test_half_configured_google_oauth_warns(self):
        with override_settings(GOOGLE_CLIENT_ID="client-id", GOOGLE_CLIENT_SECRET="",
                               GOOGLE_REDIRECT_URI=""):
            messages = [p for p in check_optional_integrations(None) if p.id == "api.W003"]
        assert messages and "GOOGLE_CLIENT_SECRET" in str(messages[0])

    def test_google_oauth_left_entirely_unconfigured_is_not_flagged(self):
        with override_settings(GOOGLE_CLIENT_ID="", GOOGLE_CLIENT_SECRET="",
                               GOOGLE_REDIRECT_URI=""):
            assert "api.W003" not in _ids(check_optional_integrations(None))


class TestEnvExample:
    """The example file must list every setting that is read, with no real values."""

    def _example(self) -> dict[str, str]:
        from pathlib import Path

        from django.conf import settings

        path = Path(settings.BASE_DIR).parent / ".env.example"
        lines = path.read_text(encoding="utf-8").splitlines()
        pairs = (line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))
        return {key.strip(): value.strip() for key, value in pairs}

    def test_it_lists_every_setting_the_code_reads(self):
        import re
        from pathlib import Path

        from django.conf import settings

        source = (Path(settings.BASE_DIR) / "email_assistant" / "settings.py").read_text(encoding="utf-8")
        read = set(re.findall(r'os\.getenv\("([A-Z_]+)"', source))
        read |= set(re.findall(r'_env_list\("([A-Z_]+)"', source))
        assert read - set(self._example()) == set()

    def test_it_contains_no_real_credentials(self):
        secrets = ("sk-", "mongodb+srv://", "GOCSPX-", "AIza")
        for key, value in self._example().items():
            assert not any(marker in value for marker in secrets), f"{key} looks real"
