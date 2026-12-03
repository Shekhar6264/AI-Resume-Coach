"""JWT cookie authentication, SQLite users and email OTP recovery for NextHire."""

import base64
import hashlib
import hmac
import json
import os
import secrets
import smtplib
import sqlite3
import time
from contextlib import contextmanager
from email.message import EmailMessage
from functools import wraps
from pathlib import Path

from flask import Blueprint, current_app, g, jsonify, request, session

auth_bp = Blueprint("auth", __name__)
DB_PATH = Path(__file__).resolve().parent / "auth.sqlite3"
TOKEN_COOKIE = "nexthire_token"
TOKEN_TTL_SECONDS = 60 * 60 * 24 * 7
OTP_TTL_SECONDS = 10 * 60
OTP_PEPPER = os.environ.get("OTP_PEPPER") or os.environ.get("JWT_SECRET_KEY") or os.environ.get("FLASK_SECRET_KEY", "nexthire-development-only")


@contextmanager
def _connect():
    db = sqlite3.connect(DB_PATH, timeout=10)
    db.row_factory = sqlite3.Row
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def init_auth_db():
    with _connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            token_version INTEGER NOT NULL DEFAULT 0,
            created_at INTEGER NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS password_otps (
            email TEXT PRIMARY KEY,
            otp_hash TEXT NOT NULL,
            password_hash TEXT,
            expires_at INTEGER NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0
        )""")
        password_otp_columns = {row[1] for row in db.execute("PRAGMA table_info(password_otps)")}
        if "password_hash" not in password_otp_columns:
            db.execute("ALTER TABLE password_otps ADD COLUMN password_hash TEXT")
        db.execute("""CREATE TABLE IF NOT EXISTS workspace_state (
            email TEXT PRIMARY KEY REFERENCES users(email) ON DELETE CASCADE,
            role_plan_json TEXT,
            updated_at INTEGER NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS pending_registrations (
            email TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            otp_hash TEXT NOT NULL,
            expires_at INTEGER NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            updated_at INTEGER NOT NULL
        )""")


def save_role_plan(email, plan):
    with _connect() as db:
        db.execute("INSERT INTO workspace_state(email, role_plan_json, updated_at) VALUES (?, ?, ?) "
                   "ON CONFLICT(email) DO UPDATE SET role_plan_json = excluded.role_plan_json, updated_at = excluded.updated_at",
                   (email, json.dumps(plan), int(time.time())))


def load_role_plan(email):
    with _connect() as db:
        row = db.execute("SELECT role_plan_json FROM workspace_state WHERE email = ?", (email,)).fetchone()
    if not row or not row["role_plan_json"]:
        return None
    try:
        return json.loads(row["role_plan_json"])
    except json.JSONDecodeError:
        return None


def _bind_browser_session(email):
    previous_email = session.get("auth_email")
    if previous_email and previous_email != email:
        session.clear()
    session["auth_email"] = email


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _jwt_secret() -> bytes:
    value = os.environ.get("JWT_SECRET_KEY") or os.environ.get("FLASK_SECRET_KEY")
    if not value:
        raise RuntimeError("Set JWT_SECRET_KEY in the environment before using authentication.")
    return value.encode("utf-8")


def _issue_token(user):
    now = int(time.time())
    header = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _b64(json.dumps({
        "sub": user["email"], "ver": user["token_version"],
        "iat": now, "exp": now + TOKEN_TTL_SECONDS,
    }, separators=(",", ":")).encode())
    message = f"{header}.{payload}".encode("ascii")
    signature = _b64(hmac.new(_jwt_secret(), message, hashlib.sha256).digest())
    return f"{header}.{payload}.{signature}"


def _decode_token(token):
    try:
        header, payload, signature = token.split(".")
        message = f"{header}.{payload}".encode("ascii")
        expected = _b64(hmac.new(_jwt_secret(), message, hashlib.sha256).digest())
        if not hmac.compare_digest(signature, expected):
            return None
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        if claims.get("exp", 0) <= int(time.time()) or not claims.get("sub"):
            return None
        with _connect() as db:
            user = db.execute("SELECT email, token_version FROM users WHERE email = ?", (claims["sub"],)).fetchone()
        if not user or user["token_version"] != claims.get("ver"):
            return None
        return {"email": user["email"]}
    except (ValueError, TypeError, KeyError, json.JSONDecodeError, RuntimeError):
        return None


def current_user():
    if getattr(g, "auth_user", None) is not None:
        return g.auth_user
    g.auth_user = _decode_token(request.cookies.get(TOKEN_COOKIE, ""))
    return g.auth_user


def _set_auth_cookie(response, token):
    response.set_cookie(
        TOKEN_COOKIE, token, max_age=TOKEN_TTL_SECONDS,
        httponly=True, secure=os.environ.get("AUTH_COOKIE_SECURE", "0") == "1",
        samesite="Lax", path="/",
    )
    return response


def _password_hash(password, salt=None):
    salt = salt or secrets.token_bytes(16)
    value = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
    return f"scrypt${_b64(salt)}${_b64(value)}"


def _password_matches(password, encoded):
    try:
        _, salt, expected = encoded.split("$")
        actual = _password_hash(password, base64.urlsafe_b64decode(salt + "=" * (-len(salt) % 4))).split("$")[-1]
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def _send_otp_email(email, otp, purpose):
    host = os.environ.get("SMTP_HOST")
    username = os.environ.get("SMTP_USERNAME")
    password = os.environ.get("SMTP_PASSWORD")
    sender = os.environ.get("SMTP_FROM_EMAIL") or username
    if not host or not sender:
        raise RuntimeError("Email delivery is not configured. Set SMTP_HOST, SMTP_FROM_EMAIL, and the SMTP credentials.")
    message = EmailMessage()
    is_signup = purpose == "verify"
    message["Subject"] = "Verify your email for NextHire" if is_signup else "Your NextHire password reset code"
    message["From"] = sender
    message["To"] = email
    action = "verify your email" if is_signup else "reset your password"
    heading = "Verify your email" if is_signup else "Reset your password"
    message.set_content(
        f"NEXTHIRE | CAREER INTELLIGENCE\n\n{heading}\n\n"
        f"Use this one-time code to {action}: {otp}\n\n"
        "This code expires in 10 minutes. Never share this code with anyone. "
        "If you did not request it, you can ignore this email.\n\n"
        "✦ Your next move starts here\nNextHire Career Intelligence"
    )
    message.add_alternative(f"""\
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    @media only screen and (max-width: 600px) {{ .email-shell {{ padding: 16px !important; }} .email-card {{ padding: 27px 21px !important; }} }}
  </style>
</head>
<body style="margin:0;padding:0;background:#f1f4ef;font-family:Arial,Helvetica,sans-serif;color:#18231b;">
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="background:#f1f4ef;">
    <tr><td align="center" class="email-shell" style="padding:38px 18px;">
      <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="max-width:560px;background:#ffffff;border:1px solid #e4e9e1;border-radius:18px;overflow:hidden;">
        <tr><td style="height:5px;background:#b9e967;font-size:0;line-height:0;">&nbsp;</td></tr>
        <tr><td class="email-card" style="padding:36px 42px 32px;">
          <table role="presentation" cellspacing="0" cellpadding="0" border="0"><tr>
            <td align="center" valign="middle" style="width:42px;height:42px;border-radius:12px;background:#c9f36f;color:#17210d;font-size:21px;font-weight:bold;">✦</td>
            <td style="padding-left:11px;">
              <div style="font-size:20px;font-weight:700;letter-spacing:-.7px;color:#17231a;">nexthire<span style="color:#8abf36;">.</span></div>
              <div style="padding-top:3px;font-size:9px;letter-spacing:1.6px;color:#829083;">CAREER INTELLIGENCE</div>
            </td>
          </tr></table>
          <div style="margin-top:33px;font-size:11px;font-weight:700;letter-spacing:1.2px;text-transform:uppercase;color:#6d9141;">✦ &nbsp; Secure account access</div>
          <h1 style="margin:12px 0 9px;font-size:27px;line-height:1.2;letter-spacing:-.8px;color:#17231a;">{heading}</h1>
          <p style="margin:0;color:#5e6d61;font-size:14px;line-height:1.7;">Use this one-time code to {action} and continue to your NextHire workspace.</p>
          <table role="presentation" width="100%" cellspacing="0" cellpadding="0" border="0" style="margin:25px 0 20px;background:#f4f8ee;border:1px solid #e4edda;border-radius:12px;">
            <tr><td align="center" style="padding:19px 12px 17px;">
              <div style="font-size:9px;font-weight:700;letter-spacing:1.4px;text-transform:uppercase;color:#708064;">YOUR ONE-TIME CODE</div>
              <div style="padding-top:9px;font-family:Consolas,Menlo,monospace;font-size:34px;font-weight:700;letter-spacing:9px;color:#20301b;">{otp}</div>
            </td></tr>
          </table>
          <p style="margin:0;color:#647264;font-size:12px;line-height:1.7;">⏱ &nbsp;This code expires in <strong style="color:#253426;">10 minutes</strong>.</p>
          <p style="margin:8px 0 0;color:#647264;font-size:12px;line-height:1.7;">🔒 &nbsp;For your security, never share this code with anyone.</p>
          <div style="height:1px;margin:26px 0 17px;background:#e9ede7;"></div>
          <p style="margin:0;color:#899489;font-size:11px;line-height:1.7;">If you didn’t request this, you can safely ignore this email. Your account remains secure.</p>
        </td></tr>
        <tr><td style="padding:16px 24px;background:#f8faf7;text-align:center;color:#879286;font-size:10px;line-height:1.7;">
          <span style="color:#88ad50;font-weight:bold;">✦</span> &nbsp;Your next move starts here<br>NextHire Career Intelligence
        </td></tr>
      </table>
      <div style="padding-top:16px;color:#9aa49a;font-size:10px;">Automated message · Please do not reply</div>
    </td></tr>
  </table>
</body>
</html>
""", subtype="html")
    port = int(os.environ.get("SMTP_PORT", "587"))
    with smtplib.SMTP(host, port, timeout=15) as smtp:
        smtp.ehlo()
        if os.environ.get("SMTP_USE_TLS", "1") == "1":
            smtp.starttls()
            smtp.ehlo()
        if username and password:
            smtp.login(username, password)
        smtp.send_message(message)


def _otp_hash(email, otp):
    pepper = os.environ.get("OTP_PEPPER") or os.environ.get("JWT_SECRET_KEY") or os.environ.get("FLASK_SECRET_KEY", "nexthire-development-only")
    return hmac.new(pepper.encode(), f"{email}:{otp}".encode(), hashlib.sha256).hexdigest()


def login_required(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        user = current_user()
        if not user:
            return jsonify({"error": "Please sign in to continue."}), 401
        g.auth_user = user
        return fn(*args, **kwargs)
    return wrapped


@auth_bp.get("/api/auth/me")
def me():
    user = current_user()
    if user:
        _bind_browser_session(user["email"])
    return jsonify({"authenticated": bool(user), "user": user})


@auth_bp.post("/api/auth/register")
def register():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))
    if "@" not in email or len(email) > 254:
        return jsonify({"error": "Enter a valid email address."}), 400
    if len(password) < 10 or not any(ch.isalpha() for ch in password) or not any(ch.isdigit() for ch in password):
        return jsonify({"error": "Use at least 10 characters with a letter and a number."}), 400
    if not os.environ.get("SMTP_HOST") or not (os.environ.get("SMTP_FROM_EMAIL") or os.environ.get("SMTP_USERNAME")):
        return jsonify({"error": "Email verification is not configured. Add the SMTP settings and restart the backend."}), 503
    with _connect() as db:
        existing_user = db.execute("SELECT email FROM users WHERE email = ?", (email,)).fetchone()
        if existing_user:
            return jsonify({"error": "An account with this email already exists. Sign in instead."}), 409
        pending = db.execute("SELECT updated_at FROM pending_registrations WHERE email = ?", (email,)).fetchone()
        now = int(time.time())
        if pending and now - pending["updated_at"] < 60:
            return jsonify({"error": "A verification code was just sent. Check your inbox or wait a minute before requesting another."}), 429
        otp = f"{secrets.randbelow(1_000_000):06d}"
        db.execute("INSERT INTO pending_registrations(email, password_hash, otp_hash, expires_at, attempts, updated_at) "
                   "VALUES (?, ?, ?, ?, 0, ?) ON CONFLICT(email) DO UPDATE SET "
                   "password_hash=excluded.password_hash, otp_hash=excluded.otp_hash, expires_at=excluded.expires_at, "
                   "attempts=0, updated_at=excluded.updated_at",
                   (email, _password_hash(password), _otp_hash(email, otp), now + OTP_TTL_SECONDS, now))
    try:
        _send_otp_email(email, otp, "verify")
    except Exception:
        current_app.logger.exception("Sign-up verification email could not be delivered")
        with _connect() as db:
            db.execute("DELETE FROM pending_registrations WHERE email = ?", (email,))
        return jsonify({"error": "Could not send the verification code. Check the SMTP settings and try again."}), 503
    return jsonify({
        "verification_required": True,
        "message": "We sent a 6-digit verification code to your email. Enter it here to finish creating your account.",
    }), 200


@auth_bp.post("/api/auth/resend-registration-code")
def resend_registration_code():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    if "@" not in email:
        return jsonify({"error": "Enter a valid email address."}), 400
    now = int(time.time())
    with _connect() as db:
        pending = db.execute("SELECT updated_at FROM pending_registrations WHERE email = ?", (email,)).fetchone()
        if not pending:
            return jsonify({"error": "No pending sign-up was found. Start the sign-up process again."}), 404
        if now - pending["updated_at"] < 60:
            return jsonify({"error": "Wait one minute before requesting another code."}), 429
        otp = f"{secrets.randbelow(1_000_000):06d}"
        db.execute("UPDATE pending_registrations SET otp_hash=?, expires_at=?, attempts=0, updated_at=? WHERE email=?",
                   (_otp_hash(email, otp), now + OTP_TTL_SECONDS, now, email))
    try:
        _send_otp_email(email, otp, "verify")
    except Exception:
        current_app.logger.exception("Sign-up verification email could not be resent")
        return jsonify({"error": "Could not resend the verification code. Check the SMTP settings and try again."}), 503
    return jsonify({"message": "A new verification code has been sent. It expires in 10 minutes."})


@auth_bp.post("/api/auth/verify-email")
def verify_email():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    otp = str(data.get("otp", "")).strip()
    if not ("@" in email and otp.isdigit() and len(otp) == 6):
        return jsonify({"error": "Enter the email and 6-digit verification code."}), 400
    with _connect() as db:
        pending = db.execute("SELECT password_hash, otp_hash, expires_at, attempts FROM pending_registrations WHERE email = ?", (email,)).fetchone()
        if not pending or pending["expires_at"] < int(time.time()) or pending["attempts"] >= 5:
            db.execute("DELETE FROM pending_registrations WHERE email = ?", (email,))
            return jsonify({"error": "That verification code expired. Start sign-up again to get a new one."}), 400
        if not hmac.compare_digest(pending["otp_hash"], _otp_hash(email, otp)):
            db.execute("UPDATE pending_registrations SET attempts=attempts+1 WHERE email=?", (email,))
            return jsonify({"error": "That verification code is incorrect."}), 400
        try:
            db.execute("INSERT INTO users(email, password_hash, created_at) VALUES (?, ?, ?)",
                       (email, pending["password_hash"], int(time.time())))
        except sqlite3.IntegrityError:
            db.execute("DELETE FROM pending_registrations WHERE email = ?", (email,))
            return jsonify({"error": "An account with this email already exists. Sign in instead."}), 409
        user = db.execute("SELECT email, token_version FROM users WHERE email = ?", (email,)).fetchone()
        db.execute("DELETE FROM pending_registrations WHERE email = ?", (email,))
    _bind_browser_session(email)
    return _set_auth_cookie(jsonify({"authenticated": True, "user": {"email": email}}), _issue_token(user))


@auth_bp.post("/api/auth/login")
def login():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))
    with _connect() as db:
        user = db.execute("SELECT email, password_hash, token_version FROM users WHERE email = ?", (email,)).fetchone()
    if not user or not _password_matches(password, user["password_hash"]):
        return jsonify({"error": "Email or password is incorrect."}), 401
    _bind_browser_session(email)
    return _set_auth_cookie(jsonify({"authenticated": True, "user": {"email": email}}), _issue_token(user))


@auth_bp.post("/api/auth/logout")
def logout():
    session.clear()
    response = jsonify({"authenticated": False})
    response.delete_cookie(TOKEN_COOKIE, path="/", httponly=True, samesite="Lax")
    return response


@auth_bp.post("/api/auth/forgot-password")
def forgot_password():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    password = str(data.get("password", ""))
    if "@" not in email:
        return jsonify({"error": "Enter the email address for your account."}), 400
    if len(password) < 10 or not any(ch.isalpha() for ch in password) or not any(ch.isdigit() for ch in password):
        return jsonify({"error": "Use at least 10 characters with a letter and a number."}), 400
    if not os.environ.get("SMTP_HOST") or not (os.environ.get("SMTP_FROM_EMAIL") or os.environ.get("SMTP_USERNAME")):
        return jsonify({"error": "Email delivery is not configured yet. Add the SMTP settings from the setup guide."}), 503
    with _connect() as db:
        user = db.execute("SELECT email FROM users WHERE email = ?", (email,)).fetchone()
        if not user:
            return jsonify({"message": "If that account exists, a reset code has been sent."})
        otp = f"{secrets.randbelow(1_000_000):06d}"
        db.execute("INSERT OR REPLACE INTO password_otps(email, otp_hash, password_hash, expires_at, attempts) VALUES (?, ?, ?, ?, 0)",
                   (email, _otp_hash(email, otp), _password_hash(password), int(time.time()) + OTP_TTL_SECONDS))
    try:
        _send_otp_email(email, otp, "reset")
    except Exception:
        current_app.logger.exception("Password reset email could not be delivered")
        with _connect() as db:
            db.execute("DELETE FROM password_otps WHERE email = ?", (email,))
        return jsonify({"error": "Could not send the reset code. Check the SMTP settings and try again."}), 503
    return jsonify({"message": "A 6-digit reset code has been sent to your email. It expires in 10 minutes."})


@auth_bp.post("/api/auth/reset-password")
def reset_password():
    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    otp = str(data.get("otp", "")).strip()
    if not (email and otp.isdigit() and len(otp) == 6):
        return jsonify({"error": "Enter the email and 6-digit code from your inbox."}), 400
    with _connect() as db:
        row = db.execute("SELECT otp_hash, password_hash, expires_at, attempts FROM password_otps WHERE email = ?", (email,)).fetchone()
        if not row or row["expires_at"] < int(time.time()) or row["attempts"] >= 5:
            db.execute("DELETE FROM password_otps WHERE email = ?", (email,))
            return jsonify({"error": "That code has expired. Request a new one."}), 400
        if not hmac.compare_digest(row["otp_hash"], _otp_hash(email, otp)):
            db.execute("UPDATE password_otps SET attempts = attempts + 1 WHERE email = ?", (email,))
            return jsonify({"error": "That reset code is incorrect."}), 400
        if not row["password_hash"]:
            return jsonify({"error": "This reset request is out of date. Request a new code and try again."}), 400
        db.execute("UPDATE users SET password_hash = ?, token_version = token_version + 1 WHERE email = ?",
                   (row["password_hash"], email))
        db.execute("DELETE FROM password_otps WHERE email = ?", (email,))
    return jsonify({"message": "Password updated. Sign in with your new password."})


init_auth_db()
