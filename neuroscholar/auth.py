"""Google sign-in through Streamlit's built-in OpenID Connect support (st.login).

Sign-in is optional: with no [auth] section in the secrets the app runs in guest mode and saves nothing.
"""
from __future__ import annotations


def is_configured(st) -> bool:
    try:
        return "auth" in st.secrets
    except Exception:       # no secrets file at all
        return False


def current_user(st) -> dict | None:
    """The signed-in user as {"id", "email", "name"}, or None for guests."""
    local = st.session_state.get("password_user")     # set only after the password was verified
    if local:
        return local
    if not is_configured(st):
        return None
    try:
        user = st.user
        logged = getattr(user, "is_logged_in", None)
        if logged is None:
            logged = user.get("is_logged_in")
        if not logged:
            return None
        uid = str(user.get("sub") or user.get("email") or "").strip()
        return {"id": uid, "email": user.get("email") or "", "name": user.get("name") or user.get("email") or ""} if uid else None
    except Exception:
        return None
