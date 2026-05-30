"""
forensics.py  —  Classical forensic analysis pipeline
All imports wrapped in try/except so the server starts even if
a library is missing on Render's free tier.
"""
import io
import os
import sys
import base64

# ── Optional heavy imports ───────────────────────────────────────────────────
try:
    from PIL import Image, ImageChops, ImageEnhance, ExifTags
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import cv2
    import numpy as np
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

# ── Deep-learning engine (optional, needs checkpoints) ───────────────────────
HAS_AI = False
try:
    _ai_path = os.path.join(os.path.dirname(__file__), "forensic_ai")
    if os.path.exists(_ai_path):
        sys.path.insert(0, _ai_path)
        from src.inference.pipeline import ForensicEngine as _FE
        HAS_AI = True
except Exception:
    pass

_ai_engine = None
def _get_engine():
    global _ai_engine
    if _ai_engine is None and HAS_AI:
        try:
            ckpt = os.path.join(os.path.dirname(__file__),
                                "forensic_ai","outputs","checkpoints")
            os.makedirs(ckpt, exist_ok=True)
            _ai_engine = _FE(checkpoint_dir=ckpt)
            _ai_engine.warmup()
        except Exception as e:
            print(f"[AI engine] warmup failed: {e}")
    return _ai_engine


# ── ELA ───────────────────────────────────────────────────────────────────────
def _ela(image_bytes, quality=95):
    """Returns (score, base64_str, diff_image, ela_applicable)."""
    if not HAS_PIL:
        return 0.0, "", None, False

    try:
        original = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        fmt = Image.open(io.BytesIO(image_bytes)).format
        is_jpeg = fmt in ("JPEG", "MPO")
        if not is_jpeg:
            return 0.0, "", original, False   # ELA meaningless on lossless

        buf = io.BytesIO()
        original.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        resaved = Image.open(buf)

        diff = ImageChops.difference(original, resaved)
        extrema = diff.getextrema()
        max_d = max(ex[1] for ex in extrema) or 1
        enhanced = ImageEnhance.Brightness(diff).enhance(255.0 / max_d)

        if HAS_CV2:
            arr   = np.array(diff.convert("L"))
            orig_a= np.array(original.convert("L"))
            sx    = cv2.Sobel(orig_a, cv2.CV_64F, 1, 0, ksize=3)
            sy    = cv2.Sobel(orig_a, cv2.CV_64F, 0, 1, ksize=3)
            grad  = cv2.magnitude(sx, sy)
            h, w  = arr.shape
            bs    = 16
            blocks= []
            for y in range(0, h-bs+1, bs):
                for x in range(0, w-bs+1, bs):
                    blocks.append((np.mean(grad[y:y+bs,x:x+bs]),
                                   np.mean(arr[y:y+bs,x:x+bs])))
            if len(blocks) < 4:
                return 0.0, "", diff, True
            blocks.sort(key=lambda b: b[0])
            flat  = blocks[:max(4, len(blocks)//3)]
            elas  = [b[1] for b in flat]
            med, mx = float(np.median(elas)), float(np.max(elas))
            ratio = (mx - med) / (med + 2.0)
            if ratio < 0.8:   score = ratio * 15.0
            elif ratio < 2.0: score = 12.0 + (ratio-0.8)*25.0
            else:             score = min(100.0, 42.0+(ratio-2.0)*15.0)
            score *= min(1.0, mx/6.0)
        else:
            # PIL-only fallback
            arr   = list(diff.getdata())
            vals  = [sum(p)/3 for p in arr]
            med   = sorted(vals)[len(vals)//2]
            mx    = max(vals) if vals else 0
            ratio = (mx - med) / (med + 2.0) if med > 0 else 0
            score = min(100.0, ratio * 20.0)

        out = io.BytesIO()
        enhanced.save(out, format="JPEG")
        b64 = base64.b64encode(out.getvalue()).decode()
        return round(score, 1), b64, diff, True
    except Exception as e:
        print(f"[ELA error] {e}")
        return 0.0, "", None, False


# ── Metadata ─────────────────────────────────────────────────────────────────
_BAD_SW = ["photoshop","gimp","canva","adobe","pixelmator","lightroom",
           "picsart","snapseed","stable diffusion","midjourney","dall-e",
           "comfyui","invokeai","faceapp"]

def _metadata(image_bytes):
    if not HAS_PIL:
        return 0.0, {}, None
    try:
        img  = Image.open(io.BytesIO(image_bytes))
        exif = img.getexif()
        info = {}
        if exif:
            for tag, val in exif.items():
                info[str(ExifTags.TAGS.get(tag, tag))] = str(val)

        software = info.get("Software","") or info.get("ProcessingSoftware","")
        if any(s in software.lower() for s in _BAD_SW):
            return 95.0, info, software
        if "Make" not in info and "Model" not in info:
            return 20.0, info, None
        return 0.0, info, None
    except Exception as e:
        print(f"[metadata error] {e}")
        return 0.0, {}, None


# ── Noise ─────────────────────────────────────────────────────────────────────
def _noise(image_bytes):
    if not HAS_CV2:
        return 0.0
    try:
        arr   = np.frombuffer(image_bytes, np.uint8)
        img   = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None: return 0.0

        denoised = cv2.medianBlur(img, 3)
        noise    = cv2.absdiff(img, denoised)
        sx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        grad = cv2.magnitude(sx, sy)
        h, w = img.shape
        bs   = 32
        blocks = []
        for y in range(0, h-bs+1, bs):
            for x in range(0, w-bs+1, bs):
                blocks.append((np.mean(grad[y:y+bs,x:x+bs]),
                                float(np.var(noise[y:y+bs,x:x+bs]))))
        if len(blocks) < 4: return 0.0
        blocks.sort(key=lambda b: b[0])
        flat   = blocks[:max(4, len(blocks)//3)]
        nvars  = [b[1] for b in flat]
        med    = float(np.median(nvars))
        mx     = float(np.max(nvars))
        ratio  = (mx+2.0)/(med+2.0)
        ag     = float(np.mean([b[0] for b in flat]))
        rel    = max(0.1, 1.0-(ag-20.0)/30.0) if ag>20 else 1.0
        ns     = min(1.0, mx/4.0)
        if ratio<1.8:  score=ratio*10.0
        elif ratio<3.0:score=18.0+(ratio-1.8)*20.0
        else:          score=min(100.0,42.0+(ratio-3.0)*10.0)
        return round(score*rel*ns, 1)
    except Exception as e:
        print(f"[noise error] {e}")
        return 0.0


# ── Face ──────────────────────────────────────────────────────────────────────
def _face(image_bytes, diff_img):
    if not HAS_CV2 or diff_img is None:
        return 0.0, 0
    try:
        arr     = np.frombuffer(image_bytes, np.uint8)
        bgr     = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None: return 0.0, 0
        gray    = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        casc    = cv2.data.haarcascades+"haarcascade_frontalface_default.xml"
        fc      = cv2.CascadeClassifier(casc)
        faces   = fc.detectMultiScale(gray, 1.1, 4)
        if len(faces)==0: return 0.0, 0

        d = np.array(diff_img.convert("L"))
        ov= float(np.mean(d))
        scores=[]
        for (x,y,w,h) in faces:
            scores.append(float(np.mean(d[y:y+h,x:x+w])))
        mx=max(scores)
        ratio=(mx+2.0)/(ov+2.0)
        if ratio<=1.3:  score=ratio*10.0
        elif ratio<=2.2:score=13.0+(ratio-1.3)*35.0
        else:           score=min(100.0,44.5+(ratio-2.2)*12.0)
        return round(score,1), len(faces)
    except Exception as e:
        print(f"[face error] {e}")
        return 0.0, 0


# ── Confidence ────────────────────────────────────────────────────────────────
def _confidence(ela, noise, face, meta, nfaces, ela_ok, pixels):
    signals=0
    if ela_ok and ela>15:  signals+=1
    if noise>15:           signals+=1
    if nfaces>0 and face>15: signals+=1
    if meta>20:            signals+=1
    max_sig = 3 if nfaces>0 else 2
    base    = 55.0 + (signals/max(1,max_sig))*35.0
    rpen    = 15.0 if pixels<100_000 else 5.0 if pixels<400_000 else 0.0
    fpen    = 10.0 if not ela_ok else 0.0
    return round(min(97.0, max(42.0, base-rpen-fpen)), 1)


# ── Main entry point ─────────────────────────────────────────────────────────
def run_forensic_suite(image_bytes: bytes) -> dict:
    """
    Run all forensic layers and return a structured result dict.
    Falls back gracefully when libraries are missing.
    """
    # Try AI engine first
    engine = _get_engine()
    if HAS_AI and engine is not None:
        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            r   = engine.analyze_image(img)
            status = "Manipulated" if r.get("status")=="MANIPULATED" else \
                     "Suspicious"  if r.get("risk_level","").lower()=="medium" else "Safe"
            risk   = "red" if status=="Manipulated" else \
                     "yellow" if status=="Suspicious" else "green"
            fs = round(max(r.get("deepfake_score",0)*100,
                           r.get("manipulation_score",0)*100,
                           r.get("noise_score",0)*100,
                           r.get("ela_score",0)*100), 1)
            _, ela_b64, _, ela_ok = _ela(image_bytes)
            return {
                "imageStatus": status, "riskLevel": risk,
                "confidenceScore": round(min(97.0,r.get("confidence",0.75)*100),1),
                "forensicScore": fs, "elaApplicable": ela_ok,
                "details": {
                    "faceManipulation": round(r.get("deepfake_score",0)*100,1),
                    "spliceDetection":  round(r.get("manipulation_score",0)*100,1),
                    "metadataAnomaly":  round(r.get("metadata_score",0)*100,1),
                    "noiseAnalysis":    round(r.get("noise_score",0)*100,1),
                },
                "metadata": {"software": None, "has_exif": False, "details": {}},
                "ela_image": ela_b64,
            }
        except Exception as e:
            print(f"[AI engine] inference failed, using classical: {e}")

    # ── Classical pipeline ────────────────────────────────────────────────────
    ela_score, ela_b64, diff, ela_ok = _ela(image_bytes)
    meta_score, meta_info, software  = _metadata(image_bytes)
    noise_score                      = _noise(image_bytes)
    face_score, nfaces               = _face(image_bytes, diff)

    # pixel count for resolution penalty
    pixels = 0
    if HAS_PIL:
        try:
            img = Image.open(io.BytesIO(image_bytes))
            pixels = img.width * img.height
            if pixels < 120_000:
                f = max(0.2, pixels/120_000)
                ela_score   = round(ela_score*f, 1)
                noise_score = round(noise_score*f, 1)
                if nfaces>0: face_score=round(face_score*f, 1)
        except Exception:
            pass

    splice = round(min(100.0, ela_score*0.65 + noise_score*0.35), 1)

    manipulated = (splice>=45 or (nfaces>0 and face_score>=45) or
                   (software and (ela_score>=20 or noise_score>=20)))
    suspicious  = (not manipulated and
                   (splice>=25 or (nfaces>0 and face_score>=25) or
                    (software is not None)))

    if manipulated:
        status="Manipulated"; risk="red"
        fs = round(max(ela_score, noise_score, face_score if nfaces>0 else 0), 1)
    elif suspicious:
        status="Suspicious"; risk="yellow"
        fs = round(max(ela_score, noise_score, face_score if nfaces>0 else 0), 1)
    else:
        status="Safe"; risk="green"
        fs = round(max(1.0, min(15.0, (ela_score+noise_score)*0.5)), 1)

    conf = _confidence(ela_score, noise_score, face_score,
                       meta_score, nfaces, ela_ok, pixels)

    return {
        "imageStatus": status, "riskLevel": risk,
        "confidenceScore": conf, "forensicScore": fs,
        "elaApplicable": ela_ok,
        "details": {
            "faceManipulation": face_score,
            "spliceDetection":  splice,
            "metadataAnomaly":  meta_score,
            "noiseAnalysis":    noise_score,
        },
        "metadata": {
            "software": software,
            "has_exif": len(meta_info)>0,
            "details":  meta_info,
        },
        "ela_image": ela_b64,
    }
