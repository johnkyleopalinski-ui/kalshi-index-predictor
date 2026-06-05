# 🚀 Deployment Guide — GitHub → Streamlit Community Cloud

This walks you through publishing the Kalshi Index Predictor to **GitHub**,
then deploying it for free on **Streamlit Community Cloud**.

---

## Part 1 — Put the project on GitHub

### Prerequisites (one-time)
- A free **GitHub account** → https://github.com/join
- **Git** installed → https://git-scm.com/downloads
  - Verify in a terminal: `git --version`

### Step 1 — Create an empty repository on GitHub
1. Go to https://github.com/new
2. **Repository name:** `kalshi-index-predictor`
3. Visibility: **Public** (required for the *free* Streamlit tier) or **Private**
4. **Do NOT** check "Add a README / .gitignore / license" — the project already
   includes those.
5. Click **Create repository**. Leave the page open; you'll need the URL it shows.

### Step 2 — Push your local project
Open a terminal, `cd` into the unzipped `kalshi-index-predictor` folder, then run
the commands below. **Replace `YOUR-USERNAME`** with your GitHub username.

```bash
cd kalshi-index-predictor

git init
git add .
git commit -m "Initial commit: Kalshi Index Predictor"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/kalshi-index-predictor.git
git push -u origin main
```

- If prompted for a password, use a **Personal Access Token** (not your account
  password). Create one at: GitHub → Settings → Developer settings →
  Personal access tokens → **Tokens (classic)** → Generate new token →
  check the **`repo`** scope → copy it and paste it as the password.

### Step 3 — Confirm
Refresh your GitHub repo page. You should see `app.py`, `src/`, `requirements.txt`,
`README.md`, etc. ✅

> The `data/predictions_log.csv` file is intentionally **not** uploaded (it's in
> `.gitignore`) — it's generated at runtime. The empty `data/` folder is kept via
> `data/.gitkeep`.

---

## Part 2 — Deploy on Streamlit Community Cloud

### Prerequisites (one-time)
- The GitHub repo from Part 1
- A free Streamlit account (sign in **with GitHub**) → https://share.streamlit.io

### Step 1 — Authorize Streamlit
1. Go to https://share.streamlit.io
2. Click **Continue with GitHub** and authorize access to your repositories.

### Step 2 — Create the app
1. Click **Create app** (or **New app**) → choose **"Deploy a public app from GitHub"**.
2. Fill in:
   - **Repository:** `YOUR-USERNAME/kalshi-index-predictor`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL** (optional): pick a custom subdomain, e.g. `kalshi-index-predictor`
3. Click **Deploy**.

Streamlit will read `requirements.txt`, install dependencies, and launch the app.
First build takes ~2–4 minutes. When it's done you'll get a public URL like:
`https://kalshi-index-predictor.streamlit.app`

### Step 3 — Use it
- Open the URL, go to **🎯 Predictions** each morning → **Log current predictions**.
- After 11 AM / 12 PM / 4 PM ET → **📊 Accuracy Tracker → Resolve now**.

---

## Updating the app later
Any time you change code, just push to GitHub and Streamlit auto-redeploys:

```bash
git add .
git commit -m "Describe your change"
git push
```

---

## Important notes

### Prediction log persistence
The accuracy log (`data/predictions_log.csv`) lives inside the Streamlit
container, so **it resets whenever the app reboots or redeploys**. For durable,
multi-day history you have two easy options:

1. **Google Sheets** (recommended, free): store rows in a sheet via
   `st.connection` / `gspread`. Put credentials in Streamlit **Secrets**
   (App → ⚙️ Settings → **Secrets**), never in the repo.
2. **Supabase / Postgres / S3:** point `tracker.PREDICTIONS_PATH` (and the
   read/write functions in `src/tracker.py`) at your store. The tracker
   functions are isolated to make this a small change.

### Demo data
`seed_demo.py` fills 10 days of synthetic predictions so the tracker isn't empty
on first view. To start clean on your deployed app, simply **don't run it** — the
log begins empty and fills with your real predictions. (It's safe to leave the
script in the repo; it only runs if you execute it manually.)

### Free-tier behavior
Community Cloud apps **sleep after inactivity**; the first visit after a nap
takes a few seconds to wake. That's normal.

### Secrets
Never commit API keys or credentials. Use the Streamlit **Secrets** manager
(App → Settings → Secrets). `.streamlit/secrets.toml` is already gitignored.
