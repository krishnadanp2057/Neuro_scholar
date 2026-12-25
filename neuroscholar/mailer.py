"""Sends verification and password-reset codes by email (SMTP)."""
from __future__ import annotations

import os
import smtplib
import ssl
from email.message import EmailMessage

from .config import clean_secret


def is_configured() -> bool:
    return bool(clean_secret(os.getenv("SMTP_USER")) and clean_secret(os.getenv("SMTP_PASSWORD")))


def send_code(to: str, code: str, purpose: str) -> None:
    host = os.getenv("SMTP_HOST") or "smtp.gmail.com"
    port = int(os.getenv("SMTP_PORT") or 587)
    user = clean_secret(os.getenv("SMTP_USER"))
    password = clean_secret(os.getenv("SMTP_PASSWORD")).replace(" ", "")   # Google shows app passwords in groups
    what = "verify your email" if purpose == "signup" else "reset your password"
    msg = EmailMessage()
    msg["Subject"] = f"NeuroScholar code to {what}"
    msg["From"] = os.getenv("SMTP_FROM") or user
    msg["To"] = to
    msg.set_content(f"Your code to {what} is {code}\n\nIt expires in 15 minutes. "
                    "If you did not ask for it, ignore this email.\n")
    context = ssl.create_default_context()
    if port == 465:
        server = smtplib.SMTP_SSL(host, port, timeout=15, context=context)
    else:
        server = smtplib.SMTP(host, port, timeout=15)
    with server:
        if port != 465 and host not in ("localhost", "127.0.0.1"):
            server.starttls(context=context)          # never send the password unencrypted
        server.ehlo_or_helo_if_needed()
        if server.has_extn("auth"):
            server.login(user, password)
        server.send_message(msg)
