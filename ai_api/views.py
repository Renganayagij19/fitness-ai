# ai_api/views.py
import os
import json
import joblib
import traceback
from pathlib import Path

from django.http import JsonResponse, HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth import authenticate
from django.core.files.storage import default_storage

# DRF helpers (used for one view)
from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status

# Local models & helpers
from .models import AppUser, UserProfile, InbodyReport
# ml_engine.predict_all is optional — try import
try:
    from .ml_engine import predict_all as ml_predict_all, preprocess_input as ml_preprocess_input
except Exception:
    ml_predict_all = None
    ml_preprocess_input = None

# safe/supplement engines (expected to exist)
try:
    from .safe_engine import combine_ml_and_safe
except Exception:
    combine_ml_and_safe = None

try:
    from .supplement_engine import normalized_model_to_safe
except Exception:
    normalized_model_to_safe = None

# ocr extractor
try:
    from .ocr_engine import extract_inbody
except Exception:
    extract_inbody = None

# Root paths
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
FEATURE_META_PATH = MODELS_DIR / "feature_metadata.json"

# Try to load feature metadata & models dictionary for predict_supplements
FEATURE_META = {}
MODELS = {}

def _load_feature_meta():
    global FEATURE_META
    try:
        if FEATURE_META_PATH.exists():
            with open(FEATURE_META_PATH, "r", encoding="utf-8") as f:
                FEATURE_META = json.load(f)
        else:
            FEATURE_META = {}
    except Exception:
        FEATURE_META = {}

def _load_models_from_models_dir():
    """Load model pkl files from models/ as joblib if they match naming pattern.
    This is best-effort: missing files won't raise."""
    global MODELS
    MODELS = {}
    if not MODELS_DIR.exists():
        return
    # list files
    for p in MODELS_DIR.iterdir():
        if p.suffix.lower() in (".pkl", ".joblib"):
            name = p.stem  # e.g. supplement_whey_g_model
            try:
                # joblib.load is more robust
                m = joblib.load(p)
                MODELS[name] = m
            except Exception:
                # fallback: try pickle.load
                try:
                    import pickle
                    with open(p, "rb") as fh:
                        MODELS[name] = pickle.load(fh)
                except Exception:
                    MODELS[name] = None

# initial loads
_load_feature_meta()
_load_models_from_models_dir()


# ----------------------------
# Utils
# ----------------------------
def _json_body(request):
    try:
        return json.loads(request.body)
    except Exception:
        return None

def _safe_cast_float(x, default=0.0):
    try:
        if x is None:
            return default
        if isinstance(x, str):
            x = x.replace(",", "").strip()
        return float(x)
    except Exception:
        return default

# ----------------------------
# REGISTER
# ----------------------------
@csrf_exempt
def register_user(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=400)

    try:
        data = _json_body(request)
        if data is None:
            return JsonResponse({"error": "invalid json body"}, status=400)

        username = data.get("username")
        email = data.get("email")
        password = data.get("password")

        if not username or not email or not password:
            return JsonResponse({"error": "username,email,password required"}, status=400)

        if AppUser.objects.filter(email=email).exists():
            return JsonResponse({"error": "Email already exists"}, status=400)

        if AppUser.objects.filter(username=username).exists():
            return JsonResponse({"error": "Username already exists"}, status=400)

        user = AppUser.objects.create_user(username=username, email=email, password=password)
        UserProfile.objects.create(user=user)

        return JsonResponse({"status": "ok", "user_id": user.id}, status=201)
    except Exception as e:
        return JsonResponse({"error": str(e), "trace": traceback.format_exc()}, status=500)


# ----------------------------
# LOGIN
# ----------------------------
@csrf_exempt
def login_user(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=400)
    try:
        data = _json_body(request)
        if data is None:
            return JsonResponse({"error": "invalid json body"}, status=400)

        email = data.get("email")
        password = data.get("password")

        if not email or not password:
            return JsonResponse({"error": "email and password required"}, status=400)

        user = authenticate(username=email, password=password)

        if not user:
            return JsonResponse({"error": "Invalid credentials"}, status=400)

        return JsonResponse({
            "status": "ok",
            "username": user.username,
            "user_id": user.id
        })
    except Exception as e:
        return JsonResponse({"error": str(e), "trace": traceback.format_exc()}, status=500)


# ----------------------------
# SAVE PROFILE
# ----------------------------
@csrf_exempt
def save_profile(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=400)
    try:
        data = _json_body(request)
        if data is None:
            return JsonResponse({"error": "invalid json body"}, status=400)

        user_id = data.get("user_id")
        if not user_id:
            return JsonResponse({"error": "user_id required"}, status=400)

        user = AppUser.objects.get(id=user_id)
        profile, _ = UserProfile.objects.get_or_create(user=user)

        # update only existing profile attrs
        for key, value in data.items():
            if hasattr(profile, key):
                setattr(profile, key, value)

        profile.save()
        return JsonResponse({"status": "saved"})
    except AppUser.DoesNotExist:
        return JsonResponse({"error": "user not found"}, status=404)
    except Exception as e:
        return JsonResponse({"error": str(e), "trace": traceback.format_exc()}, status=500)


# ----------------------------
# GET PROFILE
# ----------------------------
def get_profile(request):
    try:
        uid = request.GET.get("user_id")
        if not uid:
            return JsonResponse({"error": "user_id required"}, status=400)

        profile = UserProfile.objects.get(user_id=uid)

        return JsonResponse({
            "age": profile.age,
            "gender": profile.gender,
            "height": profile.height,
            "weight": profile.weight,
            "activity_level": profile.activity_level,
            "workouts_per_week": profile.workouts_per_week,
            "goal": profile.goal,
            "supplements_used": profile.supplements_used,
        })
    except UserProfile.DoesNotExist:
        return JsonResponse({"error": "profile not found"}, status=404)
    except Exception as e:
        return JsonResponse({"error": str(e), "trace": traceback.format_exc()}, status=500)


# ----------------------------
# UPLOAD INBODY (single endpoint - robust)
# ----------------------------
@csrf_exempt
def upload_inbody(request):
    """
    Accepts multipart/form-data:
      - file (required)
      - user_id (required)
    Returns extracted JSON (if OCR works) and stores InbodyReport.raw_json.
    Compatible with models that only have raw_json field.
    """
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=400)

    try:
        user_id = request.POST.get("user_id")
        file = request.FILES.get("file")
        if not user_id or not file:
            return JsonResponse({"error": "user_id and file required"}, status=400)

        # Save file to storage (path returned) - safe name
        save_path = default_storage.save(f"inbody/{file.name}", file)
        absolute_saved = str(save_path)

        # Read bytes for OCR
        file.seek(0)
        file_bytes = file.read()

        extracted = None
        if extract_inbody:
            try:
                extracted = extract_inbody(file_bytes)
            except Exception as e:
                extracted = {"error": f"OCR extraction failed: {str(e)}"}

        # Create InbodyReport - use raw_json field (your model defines raw_json)
        try:
            report = InbodyReport.objects.create(
                user_id=user_id,
                raw_json=extracted or {"path": absolute_saved}
            )
        except TypeError:
            # Model may not accept raw_json param (older schema). Try raw_file fallback field name.
            try:
                report = InbodyReport.objects.create(
                    user_id=user_id,
                    raw_file=absolute_saved
                )
            except Exception as e:
                return JsonResponse({"error": "cannot create InbodyReport", "detail": str(e)}, status=500)

        return JsonResponse({
            "status": "ok",
            "report_id": report.id,
            "data": extracted or {}
        }, status=201)

    except Exception as e:
        return JsonResponse({"error": str(e), "trace": traceback.format_exc()}, status=500)


# ----------------------------
# LIST INBODY REPORTS (for a user)
# ----------------------------
def get_inbody(request):
    try:
        uid = request.GET.get("user_id")
        if not uid:
            return JsonResponse({"error": "user_id required"}, status=400)

        qs = InbodyReport.objects.filter(user_id=uid).order_by("-created_at")
        reports = list(qs.values("id", "user_id", "raw_json", "created_at"))
        return JsonResponse({"reports": reports})
    except Exception as e:
        return JsonResponse({"error": str(e), "trace": traceback.format_exc()}, status=500)


# ----------------------------
# GET LATEST INBODY REPORT
# ----------------------------
def get_latest_inbody(request, user_id):
    try:
        report = InbodyReport.objects.filter(user_id=user_id).order_by("-created_at").first()
        if not report:
            return JsonResponse({"error": "No InBody report found for this user"}, status=404)

        data = report.raw_json
        return JsonResponse({"status": "ok", "report_id": report.id, "data": data}, status=200)
    except Exception as e:
        return JsonResponse({"error": str(e), "trace": traceback.format_exc()}, status=500)


# ----------------------------
# SHAP endpoints (global/local)
# ----------------------------
def shap_global(request):
    try:
        png = MODELS_DIR / "shap_dosage_summary.png"
        if png.exists():
            return HttpResponse(open(png, "rb").read(), content_type="image/png")
        return JsonResponse({"error": "No global shap found"}, status=404)
    except Exception as e:
        return JsonResponse({"error": str(e), "trace": traceback.format_exc()}, status=500)


@csrf_exempt
def shap_local(request):
    # Basic placeholder: local SHAP may be expensive; invoke ml_engine or shap compute if you have it.
    return JsonResponse({"error": "Local SHAP endpoint disabled or not implemented"}, status=501)


# ----------------------------
# Unified PREDICT API (merged + robust)
# ----------------------------
@csrf_exempt
def predict_api(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=400)

    try:
        data = json.loads(request.body)
    except:
        return JsonResponse({"error": "Invalid JSON"}, status=400)

    # ML prediction (if model exists)
    ml_out = {}
    if ml_predict_all:
        try:
            ml_raw = ml_predict_all(data)
            ml_out = ml_raw.get("dosage", {})
        except:
            ml_out = {}

    # Combine with safe engine
    try:
        combined = combine_ml_and_safe(ml_out, data)
    except Exception as e:
        return JsonResponse({"error": "safe engine failed", "detail": str(e)}, status=500)

    return JsonResponse(combined, status=200)


# ----------------------------
# DRF: Predict supplements using saved models (predict_supplements)
# ----------------------------
@api_view(["POST"])
def predict_supplements(request):
    """
    POST (DRF): expects a data dict with keys similar to FEATURE_META['features'] or fallback names.
    This view attempts to assemble a feature row and call loaded models (from MODELS dict).
    Returns normalized safe recommendations via normalized_model_to_safe if available.
    """
    try:
        data = request.data or {}
        # ensure FEATURE_META loaded
        if not FEATURE_META:
            _load_feature_meta()

        feature_cols = FEATURE_META.get("features", [])
        if not feature_cols:
            # cannot proceed without feature meta
            return Response({"error": "feature metadata missing"}, status=status.HTTP_400_BAD_REQUEST)

        # Build feature row with fallback keys
        X_row = {}
        for col in feature_cols:
            v = data.get(col)
            if v is None:
                # try common fallbacks
                key_lower = col.lower()
                if "age" in key_lower:
                    v = data.get("age") or data.get("Age")
                elif "gender" in key_lower:
                    v = data.get("gender") or data.get("Gender")
                elif "height" in key_lower:
                    v = data.get("height_cm") or data.get("Height (cm)") or data.get("Height")
                elif "weight" in key_lower:
                    v = data.get("weight_kg") or data.get("Weight (kg)") or data.get("Weight")
                elif "muscle" in key_lower:
                    v = data.get("smm_kg") or data.get("Muscle Mass (kg)")
                elif "body fat" in key_lower or "pbf" in key_lower:
                    v = data.get("body_fat_pct") or data.get("Body Fat %")
                else:
                    v = data.get(col, 0)
            X_row[col] = v

        # Try to predict with each model in MODELS (keys expected like "supplement_whey_g_model" etc.)
        # If not loaded, attempt to load now from MODELS_DIR
        if not MODELS:
            _load_models_from_models_dir()

        raw_preds = {}
        # We will try names found in MODELS keys
        for model_name, model in MODELS.items():
            # map model_name to a short key (try to detect 'whey', 'creatine', etc.)
            short = None
            lname = model_name.lower()
            if "whey" in lname:
                short = "whey"
            elif "creatine" in lname:
                short = "creatine"
            elif "bcaa" in lname:
                short = "bcaa"
            elif "multivitamin" in lname:
                short = "multivitamin"
            elif "water" in lname or "water_intake" in lname:
                short = "water"
            else:
                # skip unknown models
                continue

            if model is None:
                raw_preds[short] = 0.0
                continue

            try:
                import pandas as pd
                X_df = pd.DataFrame([X_row])
                # some pipelines expect specific feature order; safe fallback: try model.predict(X_df)
                pred = model.predict(X_df)
                # pred may be array or nested
                val = float(pred[0]) if hasattr(pred, "__len__") else float(pred)
                raw_preds[short] = val
            except Exception:
                # If prediction fails, set to 0 and record in notes
                raw_preds[short] = 0.0

        # Compose minimal user_info for normalization
        user_info = {
            "age": data.get("age") or data.get("Age"),
            "gender": data.get("gender") or data.get("Gender"),
            "weight_kg": data.get("weight_kg") or data.get("Weight (kg)"),
            "smm_kg": data.get("smm_kg") or data.get("Muscle Mass (kg)"),
            "goal": data.get("goal") or data.get("Goal"),
            "activity_level": data.get("activity_level") or data.get("Activity Level") or data.get("activity_level")
        }

        # Normalize to safe recommendations
        if normalized_model_to_safe:
            try:
                safe = normalized_model_to_safe(raw_preds, user_info)
            except Exception as e:
                return Response({"error": "normalization failed", "detail": str(e)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
        else:
            # fallback: return raw_preds as safe
            safe = {"raw": raw_preds, "safe": raw_preds, "notes": {"warning": "normalized_model_to_safe not available"}}

        return Response(safe, status=status.HTTP_200_OK)

    except Exception as e:
        return Response({"error": str(e), "trace": traceback.format_exc()}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
