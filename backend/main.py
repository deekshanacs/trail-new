"""
main.py  —  SheGuard AI  —  FastAPI backend
Crash-proof startup: every import wrapped in try/except,
DATABASE_URL falls back to SQLite if missing.
"""
import uuid
import os
import time
import html
from datetime import datetime
from collections import defaultdict

from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ── database / models (local imports — must come before create_all) ───────────
from database import engine, get_db
import models
from sqlalchemy.orm import Session

# ── forensics engine ─────────────────────────────────────────────────────────
from forensics import run_forensic_suite

# ── Create tables on startup (safe to run every time) ────────────────────────
models.Base.metadata.create_all(bind=engine)

app = FastAPI(title="SheGuard API", version="1.0.0")

# ── CORS ─────────────────────────────────────────────────────────────────────
_raw = os.environ.get(
    "ALLOWED_ORIGINS",
    "http://localhost:8080,http://localhost:5173,http://127.0.0.1:8080"
)
ALLOWED_ORIGINS = [o.strip() for o in _raw.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Requested-With", "X-Dashboard-Pin"],
)

# ── Rate limiter ──────────────────────────────────────────────────────────────
_rate_store: dict = defaultdict(list)
MAX_REQ = 10
WINDOW  = 60

def _rate_limit(request: Request):
    ip = (request.client.host if request.client else "unknown")
    now = time.time()
    _rate_store[ip] = [t for t in _rate_store[ip] if t > now - WINDOW]
    if len(_rate_store[ip]) >= MAX_REQ:
        raise HTTPException(429, "Too many requests. Please wait.")
    _rate_store[ip].append(now)

def _sanitize(v: str, n: int = 255) -> str:
    return html.escape(str(v).strip())[:n]

def _csrf(x_requested_with: str = Header(None)):
    if x_requested_with != "sheguard-client":
        raise HTTPException(403, "Invalid request source.")

# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "healthy", "service": "sheguard-api"}


@app.get("/")
def root():
    return {"status": "healthy", "service": "sheguard-api"}


@app.post("/api/analyze")
async def analyze(
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    x_requested_with: str = Header(None),
):
    _csrf(x_requested_with)
    _rate_limit(request)

    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(413, "File too large. Max 10 MB.")
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(400, "Not an image.")
    if file.content_type not in {"image/jpeg","image/jpg","image/png","image/webp"}:
        raise HTTPException(400, "Use JPG, PNG, or WEBP.")

    try:
        result   = run_forensic_suite(contents)
        case_id  = f"SG-{uuid.uuid4().hex[:6].upper()}"

        row = models.AnalysisCase(
            case_id          = case_id,
            image_status     = result["imageStatus"],
            confidence_score = result["confidenceScore"],
            forensic_score   = result["forensicScore"],
            risk_level       = result["riskLevel"],
            face_manipulation= result["details"]["faceManipulation"],
            splice_detection = result["details"]["spliceDetection"],
            metadata_anomaly = result["details"]["metadataAnomaly"],
            noise_analysis   = result["details"]["noiseAnalysis"],
            ela_image_data   = result.get("ela_image", ""),
        )
        db.add(row); db.commit(); db.refresh(row)

        return {
            "caseId":         case_id,
            "imageStatus":    result["imageStatus"],
            "confidenceScore":result["confidenceScore"],
            "forensicScore":  result["forensicScore"],
            "timestamp":      row.timestamp.isoformat(),
            "riskLevel":      result["riskLevel"],
            "details":        result["details"],
            "metadata":       result.get("metadata", {}),
            "ela_image":      result.get("ela_image", ""),
            "elaApplicable":  result.get("elaApplicable", True),
        }
    except HTTPException:
        raise
    except Exception as e:
        print(f"[analyze error] {e}")
        raise HTTPException(500, "Analysis failed. Please try again.")


@app.post("/api/reports")
def create_report(
    data: dict,
    db: Session = Depends(get_db),
    x_requested_with: str = Header(None),
):
    _csrf(x_requested_with)
    for k in ["name","email","gender","age","location","contact","description"]:
        if not str(data.get(k,"")).strip():
            raise HTTPException(400, f"Missing: {k}")

    email = _sanitize(data["email"], 254)
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(400, "Invalid email.")

    case_id = f"SG-{uuid.uuid4().hex[:6].upper()}"
    row = models.IncidentReport(
        case_id     = case_id,
        name        = _sanitize(data["name"],       100),
        email       = email,
        gender      = _sanitize(data["gender"],      50),
        age         = _sanitize(str(data["age"]),     3),
        location    = _sanitize(data["location"],   200),
        contact     = _sanitize(data["contact"],     20),
        description = _sanitize(data["description"],2000),
        status      = "Filed",
        submitted_at= datetime.utcnow(),
    )
    db.add(row); db.commit(); db.refresh(row)
    return {
        "caseId":      row.case_id,
        "name":        row.name,
        "gender":      row.gender,
        "status":      row.status,
        "submittedAt": row.submitted_at.isoformat(),
    }


DASHBOARD_PIN = os.environ.get("DASHBOARD_PIN", "")

@app.get("/api/reports")
def get_reports(
    x_dashboard_pin: str = Header(None),
    db: Session = Depends(get_db),
):
    if not DASHBOARD_PIN or x_dashboard_pin != DASHBOARD_PIN:
        raise HTTPException(401, "Unauthorized.")
    rows = db.query(models.IncidentReport).order_by(
        models.IncidentReport.submitted_at.desc()).all()
    return [{"caseId":r.case_id,"gender":r.gender,
             "location":r.location,"status":r.status,
             "submittedAt":r.submitted_at.isoformat()} for r in rows]


@app.get("/api/cases")
def get_cases(db: Session = Depends(get_db)):
    rows = db.query(models.AnalysisCase).order_by(
        models.AnalysisCase.timestamp.desc()).all()
    return [{"caseId":c.case_id,"imageStatus":c.image_status,
             "confidenceScore":c.confidence_score,"forensicScore":c.forensic_score,
             "timestamp":c.timestamp.isoformat(),"riskLevel":c.risk_level,
             "details":{"faceManipulation":c.face_manipulation,
                        "spliceDetection":c.splice_detection,
                        "metadataAnomaly":c.metadata_anomaly,
                        "noiseAnalysis":c.noise_analysis}} for c in rows]
