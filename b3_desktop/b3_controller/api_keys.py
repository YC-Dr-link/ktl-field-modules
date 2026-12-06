"""Current-user Windows credentials owned by the B-3 desktop application."""

import ctypes
import sys
from contextlib import contextmanager
from ctypes import wintypes
from functools import lru_cache
from typing import Literal

from b3_cropper.contracts import B3Error

ApiKeyProvider = Literal["gemini", "openai"]
_TARGETS = {
    "gemini": "KTL/B3Desktop/API/gemini",
    "openai": "KTL/B3Desktop/API/openai",
}
_GENERIC = 1
_PERSIST_LOCAL_MACHINE = 2  # Same Windows user, across logon sessions on this machine.
_NOT_FOUND = 1168
_MAX_BLOB_BYTES = 2560


class _Credential(ctypes.Structure):
    """CREDENTIALW from wincred.h; attributes are unused for generic secrets."""

    _fields_ = [
        ("Flags", wintypes.DWORD), ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR), ("Comment", wintypes.LPWSTR),
        ("LastWritten", wintypes.FILETIME), ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.c_void_p), ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD), ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR), ("UserName", wintypes.LPWSTR),
    ]


def _target(provider: ApiKeyProvider) -> str:
    if not isinstance(provider, str) or provider not in _TARGETS:
        raise B3Error("INVALID_API_PROVIDER", "gemini 또는 openai를 선택해 주세요.")
    return _TARGETS[provider]


@lru_cache(maxsize=1)
def _vault():
    if sys.platform != "win32":
        raise B3Error("CREDENTIAL_STORE_UNAVAILABLE", "Windows 자격 증명 저장소가 필요합니다.")
    try:
        api = ctypes.WinDLL("Advapi32.dll", use_last_error=True, winmode=0x800)
        ptr = ctypes.POINTER(_Credential)
        api.CredWriteW.argtypes = [ptr, wintypes.DWORD]
        api.CredWriteW.restype = wintypes.BOOL
        api.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ptr)]
        api.CredReadW.restype = wintypes.BOOL
        api.CredFree.argtypes = [ctypes.c_void_p]
        api.CredFree.restype = None
    except (OSError, AttributeError):
        raise B3Error("CREDENTIAL_STORE_UNAVAILABLE", "Windows 자격 증명 저장소를 열 수 없습니다.") from None
    return api


def _store_error(code: int) -> B3Error:
    return B3Error("CREDENTIAL_STORE_ERROR", f"Windows 자격 증명 저장소 작업에 실패했습니다 ({code}).")


def save_api_key(provider: ApiKeyProvider, api_key: str) -> None:
    """Create or replace this provider's key without contacting the provider."""
    target = _target(provider)
    key = api_key.strip() if isinstance(api_key, str) else ""
    if (not key or len(key) > _MAX_BLOB_BYTES // 2 or not key.isascii()
            or not key.isprintable() or " " in key):
        raise B3Error("INVALID_API_KEY", "공백이 없는 유효한 API 키를 입력해 주세요.")
    api = _vault()
    encoded = key.encode("utf-16-le")
    buffer = ctypes.create_string_buffer(encoded)
    entry = _Credential(Type=_GENERIC, TargetName=target, CredentialBlobSize=len(encoded),
                        CredentialBlob=ctypes.addressof(buffer), Persist=_PERSIST_LOCAL_MACHINE,
                        UserName=provider)
    try:
        if not api.CredWriteW(ctypes.byref(entry), 0):
            raise _store_error(ctypes.get_last_error())
    finally:
        ctypes.memset(ctypes.addressof(buffer), 0, ctypes.sizeof(buffer))


@contextmanager
def _entry(provider: ApiKeyProvider):
    target = _target(provider)
    api = _vault()
    ptr = ctypes.POINTER(_Credential)()
    if not api.CredReadW(target, _GENERIC, 0, ctypes.byref(ptr)):
        error = ctypes.get_last_error()
        if error != _NOT_FOUND:
            raise _store_error(error)
        yield None
        return
    try:
        yield ptr.contents
    finally:
        api.CredFree(ptr)


def has_api_key(provider: ApiKeyProvider) -> bool:
    """Return registration status only, suitable for a settings screen."""
    with _entry(provider) as entry:
        return entry is not None


def read_api_key(provider: ApiKeyProvider) -> str | None:
    """Read the application-owned key for a backend transport; absent keys return None."""
    with _entry(provider) as entry:
        if entry is None:
            return None
        raw = ctypes.string_at(entry.CredentialBlob, entry.CredentialBlobSize)
        try:
            return raw.decode("utf-16-le")
        except UnicodeDecodeError:
            raise B3Error("INVALID_STORED_API_KEY", "등록된 키를 다시 저장해 주세요.") from None
