"""API key management. Priority: env vars > .env file > config file."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Tuple, Union
from urllib.parse import quote

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

try:
    import yaml
except ImportError:
    yaml = None


def _format_param(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        # Binance rejects exponent notation such as 1e-05.
        text = f"{value:.15f}".rstrip("0").rstrip(".")
        return text or "0"
    return str(value)


class CredentialManager:
    """API key management. Priority: env vars > .env file > config file."""

    _ENV_KEYS: dict[str, Tuple[str, str]] = {
        "binance": ("BINANCE_API_KEY", "BINANCE_SECRET"),
        "ibkr": ("IBKR_HOST", "IBKR_PORT"),
    }

    def __init__(self, config_path: str | Path = "config/credentials.yaml") -> None:
        self._config_path = Path(config_path)
        if load_dotenv:
            load_dotenv()

    def load(self, exchange: str) -> Tuple[str, str]:
        keys = self._ENV_KEYS.get(exchange)
        if not keys:
            raise ValueError(f"Unknown exchange: {exchange}")
        key1, key2 = keys
        v1 = os.environ.get(key1)
        v2 = os.environ.get(key2)
        if v1 and v2:
            return v1.strip(), v2.strip()
        if self._config_path.exists() and yaml:
            with open(self._config_path) as f:
                cfg = yaml.safe_load(f) or {}
            exc_cfg = cfg.get(exchange, {})
            cfg_keys = {"binance": ("api_key", "secret"), "ibkr": ("host", "port")}
            ck1, ck2 = cfg_keys.get(exchange, ("api_key", "secret"))
            v1 = v1 or exc_cfg.get(ck1, "")
            v2 = v2 if v2 is not None else exc_cfg.get(ck2, "")
        return (v1 or "").strip(), str(v2 or "").strip()

    @staticmethod
    def encode_params(params: Mapping[str, Any]) -> str:
        """URL-encode params in insertion order (the string that goes on the wire)."""
        return "&".join(
            f"{quote(str(k), safe='')}={quote(_format_param(v), safe='')}"
            for k, v in params.items()
        )

    def sign_request(self, params: Union[Mapping[str, Any], str], secret: str) -> str:
        """Binance HMAC-SHA256 signature.

        Binance verifies the HMAC over the exact ``totalParams`` string it
        receives (query string + body), so the signed string must be the one
        that is sent. A mapping is encoded with :meth:`encode_params`
        (insertion order); pass that same string to the HTTP request.
        """
        import hmac
        import hashlib
        payload = params if isinstance(params, str) else self.encode_params(params)
        return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()
