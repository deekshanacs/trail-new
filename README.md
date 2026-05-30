# SHE-GUARD AI — Full Stack

## Deploy to Render in 3 steps

### Step 1 — Push this folder to GitHub
Create a new GitHub repo and push everything in this folder to the `main` branch.

### Step 2 — Render Blueprint (creates everything at once)
1. Go to https://dashboard.render.com
2. Click **New → Blueprint**
3. Connect your GitHub repo
4. Click **Apply** — Render creates 3 services automatically:
   - `sheguard-api`  (Python backend)
   - `sheguard-app`  (React frontend)
   - `sheguard-db`   (Postgres database)

### Step 3 — Set your Dashboard PIN
1. Render Dashboard → **sheguard-api** → **Environment**
2. Set `DASHBOARD_PIN` to any PIN you want
3. Click **Save Changes** → **Manual Deploy**

Done. Your app is live at `https://sheguard-app.onrender.com`

---

## Local development

```bash
# Terminal 1 — Frontend (port 8080)
npm install
npm run dev

# Terminal 2 — Backend (port 7860)
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 7860
```

No `.env` file needed. The Vite proxy handles `/api/*` → `localhost:7860` automatically.

---

## Environment variables (set on Render automatically via render.yaml)

| Service | Variable | Value |
|---|---|---|
| sheguard-api | `ALLOWED_ORIGINS` | `https://sheguard-app.onrender.com` |
| sheguard-api | `DATABASE_URL` | Auto-wired from sheguard-db |
| sheguard-api | `DASHBOARD_PIN` | Set this yourself after deploy |
| sheguard-app | `VITE_API_BASE_URL` | `https://sheguard-api.onrender.com` |
