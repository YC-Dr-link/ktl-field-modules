import ctypes
import os
import subprocess
import sys
from ctypes import wintypes
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

from b3_controller import ExamController, api_keys
from b3_cropper.contracts import B3Error


@pytest.fixture
def controller():
    component = Mock()
    return ExamController(cropper=component, ocr=component, repo=component,
                          masker=component, vision=component, exporter=component)


@pytest.mark.parametrize("provider", ["", "gpt", "unknown", [], None])
def test_reject_provider_before_vault_lookup(controller, monkeypatch, provider):
    vault = Mock()
    monkeypatch.setattr(api_keys, "_vault", vault)
    for operation in (lambda: controller.save_api_key(provider, "synthetic-token"),
                      lambda: controller.has_api_key(provider)):
        with pytest.raises(B3Error) as exc:
            operation()
        assert exc.value.code == "INVALID_API_PROVIDER"
    vault.assert_not_called()


@pytest.mark.parametrize("key", ["", "  ", "a b", "a\nb", "a\0b", "x" * 1281, None])
def test_invalid_key_does_not_replace_registration(controller, monkeypatch, key):
    vault = Mock()
    monkeypatch.setattr(api_keys, "_vault", vault)
    with pytest.raises(B3Error) as exc:
        controller.save_api_key("gemini", key)
    assert exc.value.code == "INVALID_API_KEY"
    vault.assert_not_called()


def test_write_error_does_not_expose_input(controller, monkeypatch):
    vault = Mock()
    vault.CredWriteW.return_value = False
    monkeypatch.setattr(api_keys, "_vault", lambda: vault)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: 5, raising=False)
    with pytest.raises(B3Error) as exc:
        controller.save_api_key("openai", "synthetic-private-token")
    assert exc.value.code == "CREDENTIAL_STORE_ERROR"
    assert "synthetic-private-token" not in str(exc.value)


@pytest.mark.skipif(sys.platform != "win32" or os.environ.get("B3_TEST_WINDOWS_VAULT") != "1",
                    reason="requires an interactive Windows credential store; set B3_TEST_WINDOWS_VAULT=1")
def test_windows_persistence_and_provider_isolation(controller, monkeypatch):
    # Use unique targets, never the app's actual credentials.
    prefix = "KTL/B3Desktop/Test/" + uuid4().hex
    targets = {p: f"{prefix}/{p}" for p in ("openai", "gemini")}
    monkeypatch.setattr(api_keys, "_TARGETS", targets)
    api = api_keys._vault()
    delete = api.CredDeleteW
    delete.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
    delete.restype = wintypes.BOOL
    assert not any(controller.has_api_key(p) for p in targets)
    try:
        assert api_keys.read_api_key("gemini") is None
        assert controller.save_api_key("gemini", "  synthetic-first  ") is None
        assert api_keys.read_api_key("gemini") == "synthetic-first"
        assert not controller.has_api_key("openai")
        controller.save_api_key("openai", "synthetic-second")
        controller.save_api_key("gemini", "synthetic-replacement")
        script = (
            "import sys\nfrom b3_controller import api_keys as k\n"
            "k._TARGETS = {p: sys.argv[1] + '/' + p for p in ('openai', 'gemini')}\n"
            "assert k.has_api_key('gemini') and k.has_api_key('openai')\n"
            "assert k.read_api_key('gemini') == 'synthetic-replacement'\n"
            "assert k.read_api_key('openai') == 'synthetic-second'\n"
        )
        subprocess.run([sys.executable, "-B", "-c", script, prefix],
                       cwd=Path(__file__).resolve().parents[1], check=True)
    finally:
        for target in targets.values():
            if not delete(target, 1, 0) and ctypes.get_last_error() != 1168:
                raise OSError("Could not remove synthetic test credential")
    assert not any(controller.has_api_key(p) for p in targets)
