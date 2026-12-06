import hmac

from fastapi import Header, HTTPException
from pydantic import BaseModel

from app.config import settings

ROLES = {"analyst", "supervisor", "admin"}


class Actor(BaseModel):
    user: str
    role: str


def _keys() -> dict[str, tuple[str, str]]:
    out = {}
    for part in filter(None, (p.strip() for p in settings.api_keys.split(","))):
        key, role, *user = part.split(":")
        out[key] = (role, user[0] if user else role)
    return out


def get_actor(x_api_key: str | None = Header(None), x_user: str = Header("anonymous"), x_role: str = Header("analyst")) -> Actor:
    """If INCIDEX_API_KEYS is set, the key decides identity and role. Otherwise demo headers are trusted (local use only)."""
    keys = _keys()
    if keys:
        for k, (role, user) in keys.items():
            if x_api_key and hmac.compare_digest(k, x_api_key):
                return Actor(user=user, role=role)
        raise HTTPException(401, "Missing or invalid X-API-Key")
    if x_role not in ROLES:
        raise HTTPException(400, f"X-Role must be one of {sorted(ROLES)}")
    return Actor(user=x_user, role=x_role)


def require(actor: Actor, *roles: str) -> None:
    if actor.role not in roles:
        raise HTTPException(403, f"Requires role: {' or '.join(roles)}")
