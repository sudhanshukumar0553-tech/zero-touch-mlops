# Zero-Touch MLOps Sentiment Analysis Service

[![Zero-Touch MLOps & DevSecOps Pipeline](https://github.com/sudhanshukumar0553-tech/zero-touch-mlops/actions/workflows/mlops-pipeline.yml/badge.svg?branch=main)](https://github.com/sudhanshukumar0553-tech/zero-touch-mlops/actions/workflows/mlops-pipeline.yml)

A production-ready, **100% free-tier** MLOps & DevSecOps reference project serving a fast baseline **VADER** sentiment engine and an interactive **3-Agent Gemini LLM pipeline** with **FastAPI**, **Docker**, **GitHub Actions**, **Trivy**, **Vercel**, and **Render**.

---

## Live Demo

- **Web UI**: [https://zero-touch-mlops.vercel.app](https://zero-touch-mlops.vercel.app)
- **Interactive API Docs**: [https://zero-touch-mlops.vercel.app/docs](https://zero-touch-mlops.vercel.app/docs)
- **Health Endpoint**: [https://zero-touch-mlops.vercel.app/health](https://zero-touch-mlops.vercel.app/health)

---

## Security & DevSecOps Highlights

- **Static Security Analysis (Bandit)**: `bandit -r app/ api/` passes with `0` issues and runs in CI on every push to `main`.
- **28 Automated API & Security Tests**: Full `pytest` coverage across [`tests/test_api.py`](tests/test_api.py) and [`tests/test_security.py`](tests/test_security.py) (baseline ML, `< 2s` latency, 3-agent fallback/retries, XSS/SQLi/prompt-injection handling, `413`/`422` payload limits, `429` rate limiting, and API-key redaction).
- **Zero-Vulnerability Container Gate (Trivy)**: Multi-stage `python:3.11-slim` image runs as non-root `appuser`, removes bundled `ensurepip` (`CVE-2025-47273`), and passes `aquasecurity/trivy-action` with `0` fixable `HIGH` or `CRITICAL` CVEs.
- **HTTP Security Hardening**: FastAPI middleware attaches `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Permissions-Policy`, paired with `32 KB` request body caps, `60 req/min` per-IP rate limiting, and XSS-safe DOM rendering (`textContent`).
- **Vercel Serverless Deployment**: Ready for 100% free serverless hosting via [`api/index.py`](api/index.py) and [`vercel.json`](vercel.json) (`@vercel/python`, ~29 MB runtime bundle) with automated CI deploy-hook support for both Vercel and Render.

---

## Architecture Overview

```text
  git push origin main
          │
          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ GitHub Actions (.github/workflows/mlops-pipeline.yml)                   │
│                                                                         │
│  ┌──────────────────────────────┐    ┌───────────────────────────────┐  │
│  │ Job 1: Code Quality & Tests  │───▶│ Job 2: Build & Security Scan  │  │
│  │  • Python 3.11 + pip cache   │    │  • Multi-stage Docker build   │  │
│  │  • flake8 lint check         │    │  • Trivy image CVE scan       │  │
│  │  • pytest unit & latency (<2s)│   │    (fails on HIGH/CRITICAL)   │  │
│  └──────────────────────────────┘    └──────────────┬────────────────┘  │
│                                                     │ (only if 1 & 2    │
│                                                     ▼  both pass)       │
│                                      ┌───────────────────────────────┐  │
│                                      │ Job 3: Deploy to Render       │  │
│                                      │  • POST $RENDER_DEPLOY_HOOK   │  │
│                                      └──────────────┬────────────────┘  │
└─────────────────────────────────────────────────────┼───────────────────┘
                                                      ▼
                                       ┌─────────────────────────────────┐
                                       │ Render Free Web Service (Docker)│
                                       │  • 512 MB RAM / non-root user   │
                                       │  • FastAPI + VADER (~40–55 MB)  │
                                       │  • GET /, GET /health,          │
                                       │    POST /predict                │
                                       └─────────────────────────────────┘
```

### Engineering & Free-Tier Design Choices

- **Why `vaderSentiment` (`vader-sentiment-3.3.2`)?**
  - **Memory footprint**: Uses ~40–55 MB RSS total alongside FastAPI and Uvicorn, leaving ~90% headroom inside Render's 512 MB free-tier RAM limit.
  - **Cold-start speed**: Loads its bundled lexicon offline in milliseconds (no external network downloads or multi-hundred-MB PyTorch weights on container spin-up).
  - **Sub-millisecond inference**: Typical predictions complete in `< 1 ms`, well below the 2-second SLA enforced by automated tests.
- **DevSecOps Container Hardening (`Dockerfile`)**:
  - Multi-stage `python:3.11-slim` build isolates dependency installation into `/opt/venv`.
  - Runs `apt-get upgrade` and updates packaging tools (`pip`, `setuptools`) in the runtime stage to eliminate known fixable CVEs before Trivy scans.
  - Runs as an unprivileged non-root user (`appuser`, UID `10001`).
  - Uses Python's standard library `urllib.request` in `HEALTHCHECK` (no `curl` package needed, shrinking image size and attack surface).
  - Dynamically binds to `${PORT:-8000}` so the container runs identically locally on port `8000` and on Render's injected `$PORT`.

---

## Project Structure

```text
.
├── .github/
│   └── workflows/
│       └── mlops-pipeline.yml   # Zero-Touch CI/CD & Trivy security gate
├── api/
│   ├── __init__.py
│   └── index.py                 # Vercel serverless ASGI entrypoint & path normalizer
├── app/
│   ├── __init__.py
│   ├── agents.py                # 3-step sequential Gemini pipeline + rule-based fallback
│   ├── main.py                  # FastAPI endpoints, security headers & rate limiter
│   ├── model.py                 # VADER sentiment wrapper & latency timing
│   └── static/
│       └── index.html           # Interactive Dark/Light UI, agent trace & history
├── tests/
│   ├── __init__.py
│   ├── test_api.py              # pytest functional, agent & latency tests
│   └── test_security.py         # pytest security headers, XSS, size & rate-limit tests
├── .dockerignore
├── .flake8
├── .gitignore
├── .vercelignore
├── Dockerfile
├── README.md
├── requirements.txt             # Slim production dependencies
├── requirements-dev.txt         # Linting, security & testing dependencies
└── vercel.json                  # Vercel @vercel/python routing & bundling config
```

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive HTML/CSS/JS UI (Dark/Light theme, Mode Switch, Agent Trace, History) |
| `GET` | `/health` | Returns `status` (`"healthy"`), `model_version`, `uptime_seconds`, `gemini_model`, and `gemini_configured` |
| `POST` | `/predict` | Fast ML Mode: accepts `{"text": "..."}` and returns VADER sentiment, confidence, and latency |
| `POST` | `/agent-analyze` | Multi-Agent Mode: runs VADER baseline + 3 sequential AI agents (live Gemini or smart `demo_fallback`) |
| `GET` | `/docs` | Interactive OpenAPI (Swagger) documentation |

### Optional Gemini Environment Variables

- `GEMINI_API_KEY`: Optional server-side Gemini API key (or supply a session-only key in the UI via `X-Gemini-Api-Key`). Without a key, `/agent-analyze` automatically runs in `demo_fallback` mode.
- `GEMINI_MODEL`: Optional primary Gemini model override. By default, the pipeline runs all 3 agent stages in a single structured Gemini call (30s timeout, 1s retry on 503/504) trying `gemini-2.5-flash`, then `gemini-2.5-flash-lite`, `gemini-3.5-flash-lite`, and `gemini-3.8-flash`.

### Example `POST /predict` Request & Response

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Zero-Touch MLOps pipelines make deployments effortless!"}'
```

```json
{
  "text": "Zero-Touch MLOps pipelines make deployments effortless!",
  "sentiment": "positive",
  "confidence": 0.72,
  "compound_score": 0.4404,
  "scores": {
    "positive": 0.367,
    "neutral": 0.633,
    "negative": 0.0
  },
  "model_version": "vader-sentiment-3.3.2",
  "latency_ms": 0.312
}
```

---

## Running Locally

### 1. Using a Python Virtual Environment

```bash
# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows PowerShell

# Install application + dev/test dependencies
pip install --upgrade pip
pip install -r requirements-dev.txt

# Run linter and automated test suite
flake8 app tests
pytest -v

# Start the FastAPI server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

### 2. Using Docker Locally

```bash
# Build the production image
docker build -t zero-touch-mlops:local .

# Run the container on port 8000
docker run --rm -p 8000:8000 --name mlops-api zero-touch-mlops:local

# Verify health and prediction endpoints
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Dockerized FastAPI inference is blazingly fast!"}'
```

---

## Zero-Touch Deployment Setup (GitHub + Render Free Tier)

Follow these steps once to enable fully automated **test -> security scan -> deploy** workflows whenever you push to `main`.

### Step 1: Push Your Repository to GitHub

```bash
git init
git add .
git commit -m "Initial Zero-Touch MLOps service"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

### Step 2: Create a Free Docker Web Service on Render

1. Sign in to [Render Dashboard](https://dashboard.render.com/) (free plan, no credit card required).
2. Click **New +** -> **Web Service**.
3. Connect your GitHub account and select your repository.
4. Configure the service settings:
   - **Name**: `zero-touch-mlops` (or any unique name)
   - **Branch**: `main`
   - **Language / Runtime**: **Docker** (Render auto-detects the `Dockerfile` in the repo root)
   - **Instance Type**: **Free** (`512 MB` RAM, `0.1` CPU)
   - **Health Check Path**: `/health`
5. Click **Create Web Service** to finish the initial setup.

### Step 3: Disable Render Auto-Deploy (Critical DevSecOps Gate)

By default, Render deploys every push to `main` immediately—bypassing your CI tests and Trivy vulnerability scan. Disable that so **only** passing GitHub Actions pipelines trigger production deployments:

1. Open your service in the **Render Dashboard**.
2. Go to **Settings** -> **Build & Deploy**.
3. Set **Auto-Deploy** to **No** and save changes.

### Step 4: Copy the Render Deploy Hook URL

1. While still in **Settings** -> **Build & Deploy**, scroll to **Deploy Hook**.
2. Copy the generated webhook URL (it looks like `https://api.render.com/deploy/srv-xxxxxxxxxxxx?key=xxxxxxxxxxxx`).
3. Treat this URL as a secret—anyone with it can trigger a deployment.

### Step 5: Store `RENDER_DEPLOY_HOOK` in GitHub Secrets

1. Open your GitHub repository -> **Settings** -> **Secrets and variables** -> **Actions**.
2. Click **New repository secret**.
3. Set **Name** to `RENDER_DEPLOY_HOOK`.
4. Paste your Render Deploy Hook URL into **Secret** and click **Add secret**.

### Step 6: Verify Zero-Touch CI/CD

Make any commit to `main` and push:

```bash
git commit --allow-empty -m "Trigger Zero-Touch MLOps pipeline"
git push origin main
```

In your repository's **Actions** tab, verify that:
1. **Code Quality & Model Test** passes `flake8` and `pytest`.
2. **Build & Security Scan** builds the Docker image and passes `aquasecurity/trivy-action` with zero fixable `HIGH`/`CRITICAL` vulnerabilities.
3. **Deploy to Render** calls `$RENDER_DEPLOY_HOOK` and triggers a live Render rollout automatically.

---

## Live Deployment Note

- **Zero-Touch Rollouts (Vercel & Render)**: Every push to `main` runs `flake8`, `bandit`, `pytest`, Docker image build, and Trivy `HIGH`/`CRITICAL` scanning before triggering `VERCEL_DEPLOY_HOOK` (or falling back to `RENDER_DEPLOY_HOOK` if configured).
- **Vercel Serverless Deployment (100% Free Hobby Tier)**:
  1. Import your GitHub repository in [Vercel Dashboard](https://vercel.com/new). Vercel automatically reads [`vercel.json`](vercel.json) and [`api/index.py`](api/index.py), bundling `app/**` and installing `requirements.txt` (~29 MB unpacked).
  2. *(Optional)* Add `GEMINI_API_KEY` and `GEMINI_MODEL` in **Project Settings → Environment Variables**.
  3. *(Zero-Touch CI Gate)* Under **Project Settings → Git → Deploy Hooks**, create a hook on `main` and store its URL as `VERCEL_DEPLOY_HOOK` in GitHub Repository Secrets (optionally configure **Ignored Build Step** to `exit 0` if you only want CI-gated deploys via the hook).
- **Render Environment Variables (Optional)**: Add `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`) under Render **Environment** to enable server-side live LLM responses, or enter a session key directly in the UI's **API Key Settings** drawer. Without a key, `/agent-analyze` runs safely in `demo_fallback` mode.
- **Free-Tier Cold Starts**: Render free instances spin down after inactivity; the first request after sleep may take ~30–50 seconds while the container wakes, after which VADER inference responds in milliseconds (`GET /health` verifies readiness).
