"""Outbox + optional SMTP delivery. Without INCIDEX_SMTP_HOST, messages stay in the outbox as 'not_configured'."""
import asyncio
import smtplib
from email.message import EmailMessage

from app import db
from app.config import settings


def _smtp_send(msg: EmailMessage) -> None:
    with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=15) as s:
        if settings.smtp_tls:
            s.starttls()
        if settings.smtp_user:
            s.login(settings.smtp_user, settings.smtp_password)
        s.send_message(msg)


async def send(to: str, subject: str, body: str, case_id: str | None = None) -> dict:
    oid = db.add_outbox(to, subject, body, case_id)
    if not settings.smtp_host:
        db.mark_outbox(oid, "not_configured", "SMTP not configured; message kept in outbox")
    else:
        msg = EmailMessage()
        msg["From"], msg["To"], msg["Subject"] = settings.smtp_from, to, subject
        msg.set_content(body)
        try:
            await asyncio.to_thread(_smtp_send, msg)
            db.mark_outbox(oid, "sent")
        except Exception as e:  # noqa: BLE001
            db.mark_outbox(oid, "failed", str(e)[:300])
    return db.get_outbox(oid)
