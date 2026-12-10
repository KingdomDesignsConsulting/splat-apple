"""CPU-only identity boundary for the saturated-key SH0 research trainer."""
import re

BACKEND = "deterministic-sh0-keyfix-v2"
_PREFIX = BACKEND + ":"
_SHA256 = re.compile(r"[0-9a-f]{64}")


def checkpoint_identity(descriptor_sha256):
    """Bind an authenticated training descriptor digest to this backend."""
    if type(descriptor_sha256) is not str or _SHA256.fullmatch(descriptor_sha256) is None:
        raise ValueError("Expected the lowercase SHA-256 of the training descriptor")
    return _PREFIX + descriptor_sha256


def require_identity(identity):
    if (type(identity) is not str or not identity.startswith(_PREFIX)
            or _SHA256.fullmatch(identity[len(_PREFIX):]) is None):
        raise ValueError("Wrong checkpoint identity for the saturated-key trainer")
