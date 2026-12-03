# NextHire

The primary interface is a React + Vite application. FastAPI serves the built React bundle and exposes the existing career services through a WSGI bridge, preserving the Flask session cookie and the current resume, job, company, coach, and interview workflows.

## Development

From the repository root, start the API in one terminal:

```powershell
.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Start the React development server in a second terminal:

```powershell
npm --prefix frontend run dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/backend/*` to FastAPI, which mounts the established Flask service at `/backend`.

## Accounts and integrations

Copy `.env.example` to `.env` and set unique random values for `FLASK_SECRET_KEY`, `JWT_SECRET_KEY`, and `OTP_PEPPER` before creating accounts. New sign-ups receive a one-time email code and the account is created only after the code is verified. The React workspace requires sign-in. JWTs are signed on the server and kept in an HttpOnly, SameSite cookie; the browser does not store the token in local storage. Set `AUTH_COOKIE_SECURE=1` when serving over HTTPS.

Sign-up verification and forgot-password codes are random, expire after 10 minutes, are limited to five verification attempts, and are sent through SMTP. For Gmail, enable 2-Step Verification and create a Google App Password, then set `SMTP_USERNAME`, `SMTP_PASSWORD`, and `SMTP_FROM_EMAIL`. Configure a real SMTP provider to enable email delivery; the app will show a setup error until this is done.

The role match page compares resume evidence with skills from the selected job description and role baseline. DSA gaps expand into a practice sequence, including direct Binary Search problems. Core-subject gaps link to GeeksforGeeks and TutorialsPoint. To show live YouTube videos from Take U Forward, Neso Academy, TutorialsPoint, Apna College, GeeksforGeeks, and Sudhakar Atchala, enable YouTube Data API v3 and add `YOUTUBE_API_KEY` to `.env`. The key stays on the backend. Without it, curated channel search links still work.

The Focus Studio provides 25-minute and 50-minute focus sessions with short and long breaks. Music choices open YouTube searches separately; they do not play audio inside the app.

## Production-style local run

Build the React app and start FastAPI:

```powershell
npm --prefix frontend run build
.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The resume analysis and skill-gap result are saved beside the session's uploaded PDF so the React workspace can restore them after a refresh. Interview progress remains in the existing signed Flask session.

Install Python packages with `.venv\Scripts\python.exe -m pip install -r requirements.txt` and frontend packages with `npm --prefix frontend install`.
