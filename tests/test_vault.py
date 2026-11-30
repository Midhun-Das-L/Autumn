"""Secret handling: masking, precedence, redaction, admin token."""
import logging

from app.vault import RedactingFilter, Secret, check_admin, load_secret, redact


def test_secret_never_prints_its_value():
    s = Secret("sk-ant-api03-abcdefghijklmnopqrstuvwxyz-1234", "ANTHROPIC_API_KEY", "environment")
    assert "abcdefghijklmnop" not in repr(s) and "abcdefghijklmnop" not in str(s) and "abcdefghijklmnop" not in f"{s}"
    assert s.get().startswith("sk-ant-") and bool(s)
    assert not Secret("", "X")


def test_secret_precedence_env_then_file_then_dotenv(tmp_path, monkeypatch):
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    monkeypatch.setenv("AUTUMN_SECRETS_DIR", str(tmp_path))
    assert load_secret("VOYAGE_API_KEY", dotenv={"VOYAGE_API_KEY": "from-dotenv"}).source == ".env"
    (tmp_path / "VOYAGE_API_KEY").write_text("from-file\n")
    s = load_secret("VOYAGE_API_KEY", dotenv={"VOYAGE_API_KEY": "from-dotenv"})
    assert s.get() == "from-file" and s.source.startswith("file:")
    monkeypatch.setenv("VOYAGE_API_KEY", "from-env")
    assert load_secret("VOYAGE_API_KEY", dotenv={}).get() == "from-env"


def test_redaction_of_keys_in_text_and_logs(caplog):
    text = "calling with sk-ant-api03-SECRETSECRETSECRET and Authorization: Bearer pa-abcdefghijklmnopqrstu"
    clean = redact(text)
    assert "SECRETSECRET" not in clean and "abcdefghijklmnop" not in clean and clean.count("[REDACTED]") == 2
    logger = logging.getLogger("autumn.test")
    logger.addFilter(RedactingFilter())
    with caplog.at_level(logging.INFO, logger="autumn.test"):
        logger.info("key=%s", "sk-ant-api03-SECRETSECRETSECRET")
    assert "SECRETSECRET" not in caplog.text and "[REDACTED]" in caplog.text


def test_admin_token_check_is_exact():
    admin = Secret("correct-horse-battery-staple", "AUTUMN_ADMIN_TOKEN")
    assert check_admin("Bearer correct-horse-battery-staple", admin)
    assert not check_admin("Bearer correct-horse", admin)
    assert not check_admin(None, admin)
    assert not check_admin("Bearer anything", Secret("", "AUTUMN_ADMIN_TOKEN"))
