# hrms_api/face_service.py
import os
import io
import time
import sys
import traceback
from datetime import datetime, timedelta
from typing import Optional, Dict, Any

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

# use the same JWT implementation the main API uses (python-jose)
from jose import jwt, JWTError

import face_recognition
import psycopg2
from psycopg2 import pool
from PIL import Image
import numpy as np

# import main app secret + algorithm so tokens are interoperable
from hrms_api.hrms_api import SECRET_KEY, ALGORITHM

# JWT config (expiration only — signing uses SECRET_KEY/ALGORITHM)
JWT_EXP_SECONDS = int(os.getenv("JWT_EXP_SECONDS", 3600))

# FastAPI app
app = FastAPI(title="HRMS Face Service")

# ----------------------------------------------------
# CORS: allow your frontend apps to call the API
# ----------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
        "*",  # dev only — restrict later for production
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# single auth scheme used everywhere
auth_scheme = HTTPBearer(auto_error=False)

# Connection pool placeholder
pg_pool: pool.ThreadedConnectionPool = None

# -------------------------
# Utility: robust encodings
# -------------------------
def get_face_encodings_from_image(fr_image) -> list:
    """
    Robust wrapper that attempts multiple strategies to produce a list of face encodings:
    1. Try face_recognition.face_encodings(fr_image) directly.
    2. Coerce numpy arrays to contiguous uint8 RGB and retry.
    3. Re-encode to in-memory JPEG via PIL and reload with face_recognition.load_image_file (fixes odd JPEGs).
    Returns a list (may be empty) — caller handles 'no face detected'.
    """
    # Fast path: direct call
    try:
        encs = face_recognition.face_encodings(fr_image)
        return encs
    except Exception as e_direct:
        print("DBG: direct face_encodings failed:", type(e_direct).__name__, e_direct, file=sys.stderr)

    arr = None
    try:
        if isinstance(fr_image, np.ndarray):
            arr = fr_image
        else:
            # if bytes/bytearray -> try to convert to numpy after PIL
            if isinstance(fr_image, (bytes, bytearray)):
                try:
                    pil = Image.open(io.BytesIO(fr_image)).convert("RGB")
                    arr = np.asarray(pil)
                except Exception as e:
                    print("DBG: PIL-from-bytes failed:", type(e).__name__, e, file=sys.stderr)
            else:
                # attempt to coerce (e.g. PIL.Image)
                try:
                    if hasattr(fr_image, "dtype"):
                        arr = np.asarray(fr_image)
                    else:
                        # fallback: try PIL conversion
                        pil = fr_image.convert("RGB") if isinstance(fr_image, Image.Image) else None
                        if pil is not None:
                            arr = np.asarray(pil)
                except Exception as e:
                    print("DBG: coercion to numpy failed:", type(e).__name__, e, file=sys.stderr)
    except Exception as e:
        print("DBG: unexpected conversion error:", type(e).__name__, e, file=sys.stderr)

    # Try coercion path if we have arr
    if arr is not None:
        try:
            # drop alpha channel if present
            if arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[:, :, :3]
            # if grayscale convert to RGB
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            # ensure uint8
            if arr.dtype != np.uint8:
                # cast carefully
                if np.issubdtype(arr.dtype, np.floating):
                    amax = float(arr.max()) if arr.size > 0 else 1.0
                    if amax <= 1.0:
                        arr = (255.0 * arr).astype(np.uint8)
                    else:
                        arr = (255.0 * (arr / amax)).astype(np.uint8)
                else:
                    arr = arr.astype(np.uint8)
            arr = np.ascontiguousarray(arr)
            try:
                encs = face_recognition.face_encodings(arr)
                return encs
            except Exception as e2:
                print("DBG: face_encodings after coercion failed:", type(e2).__name__, e2, file=sys.stderr)
        except Exception as e:
            print("DBG: coercion step raised:", type(e).__name__, e, file=sys.stderr)

    # Final fallback: re-encode via PIL to in-memory JPEG and reload through face_recognition loader
    try:
        if arr is not None and isinstance(arr, np.ndarray):
            pil = Image.fromarray(arr.astype("uint8")).convert("RGB")
        elif isinstance(fr_image, Image.Image):
            pil = fr_image.convert("RGB")
        elif isinstance(fr_image, (bytes, bytearray)):
            pil = Image.open(io.BytesIO(fr_image)).convert("RGB")
        else:
            # try generic conversion
            pil = Image.fromarray(np.asarray(fr_image)).convert("RGB")

        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=95)
        buf.seek(0)
        fr2 = face_recognition.load_image_file(buf)
        encs = face_recognition.face_encodings(fr2)
        return encs
    except Exception as e3:
        print("DBG: re-encode/load fallback failed:", type(e3).__name__, e3, file=sys.stderr)

    # Give up gracefully
    return []


# -------------------------
# JWT helpers (dev-mode)
# -------------------------
def create_token(payload: Dict[str, Any], expires_seconds: int = JWT_EXP_SECONDS) -> str:
    now = datetime.utcnow()
    body = payload.copy()
    body.setdefault("iat", int(now.timestamp()))
    body.setdefault("exp", int((now + timedelta(seconds=expires_seconds)).timestamp()))
    body.setdefault("iss", "hrms-face-service")
    return jwt.encode(body, SECRET_KEY, algorithm=ALGORITHM)


def verify_token(token: str) -> Dict[str, Any]:
    """
    Decode JWT from main HRMS API.
    For dev (version A) we ignore 'exp' validation to avoid time drift issues.
    """
    try:
        data = jwt.decode(
            token,
            SECRET_KEY,
            algorithms=[ALGORITHM],
            options={"verify_exp": False},  # dev: ignore expiry
        )
        return data
    except JWTError as e:
        # debug print (optional)
        print(f"DEBUG verify_token: decode failed: {type(e).__name__} {e}", file=sys.stderr)
        raise HTTPException(status_code=401, detail="Invalid token")


def require_auth(creds: Optional[HTTPAuthorizationCredentials] = Depends(auth_scheme)):
    """
    Dependency for routes that require authentication.
    Returns decoded token data on success, raises HTTPException on failure.
    """
    if not creds or not creds.credentials:
        raise HTTPException(status_code=401, detail="Missing credentials")
    token = creds.credentials
    return verify_token(token)


# -------------------------
# Database + image helpers
# -------------------------
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "hrmsdb")
DB_USER = os.getenv("DB_USER", "hrms")
DB_PASS = os.getenv("DB_PASS", "hrmspass")

MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", 4 * 1024 * 1024))  # 4MB default
RECOGNITION_THRESHOLD = float(os.getenv("RECOGNITION_THRESHOLD", 0.6))


@app.on_event("startup")
def startup():
    global pg_pool
    pg_pool = pool.ThreadedConnectionPool(
        minconn=1, maxconn=10, host=DB_HOST, port=DB_PORT, database=DB_NAME, user=DB_USER, password=DB_PASS
    )


@app.on_event("shutdown")
def shutdown():
    global pg_pool
    if pg_pool:
        pg_pool.closeall()


def get_conn():
    conn = pg_pool.getconn()
    return conn


def put_conn(conn):
    pg_pool.putconn(conn)


def encoding_to_vector_literal(enc):
    # ensure plain floats (JSON-like vector literal)
    return "[" + ",".join(map(lambda x: repr(float(x)), enc)) + "]"


def validate_image_file(file: UploadFile):
    # check content type and size
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file is not an image")
    # Read into memory and check size
    contents = file.file.read()
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail=f"File too large (max {MAX_FILE_SIZE} bytes)")
    # Rewind file for later usage
    file.file.seek(0)
    return contents


def load_image_as_rgb(file: UploadFile):
    """
    Robust loader: return HxWx3 uint8 RGB numpy array suitable for dlib/face_recognition.
    Also forces C-contiguity and returns clear HTTP 400 on decode errors.
    """
    try:
        file.file.seek(0)
        img_bytes = file.file.read()
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")  # ensure RGB
        arr = np.asarray(pil_img)

        # Force contiguous uint8 HxWx3
        if arr.dtype != np.uint8:
            # handle integer/float -> uint8 conservatively
            if np.issubdtype(arr.dtype, np.integer):
                if arr.dtype == np.uint16:
                    arr = (arr >> 8).astype(np.uint8)
                else:
                    info_max = np.iinfo(arr.dtype).max
                    if info_max > 255:
                        arr = (255.0 * (arr.astype("float32") / float(info_max))).astype(np.uint8)
                    else:
                        arr = arr.astype(np.uint8)
            elif np.issubdtype(arr.dtype, np.floating):
                amax = float(arr.max()) if arr.size > 0 else 1.0
                if amax <= 1.0:
                    arr = (255.0 * arr).astype(np.uint8)
                else:
                    arr = (255.0 * (arr / amax)).astype(np.uint8)
            else:
                arr = arr.astype(np.uint8)

        # ensure contiguous C-order
        arr = np.ascontiguousarray(arr)

        # final validation
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Unexpected image shape {arr.shape}, expected HxWx3")
        if arr.dtype != np.uint8:
            raise ValueError(f"Unexpected image dtype {arr.dtype}, expected uint8")

        file.file.seek(0)
        return arr

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot decode/coerce image: {e}")


# -------------------------
# Routes
# -------------------------
@app.post('/auth/login')
def login(username: str = Form(...), password: str = Form(...)):
    # TODO: replace with real user check against employees or users table
    if username == 'admin' and password == 'adminpass':
        token = create_token({"sub": username, "role": "admin"})
        return {"access_token": token, "token_type": "bearer"}
    raise HTTPException(status_code=401, detail='Invalid credentials')


@app.post("/faces/register", status_code=201)
def register_face(
    employee_id: str = Form(...),
    name: Optional[str] = Form(None),
    file: UploadFile = File(...),
    _: Any = Depends(require_auth),
):
    # 1) validate
    _ = validate_image_file(file)

    # 2) load safe uint8 RGB image (we prefer face_recognition.load_image_file because it's known-good)
    try:
        file.file.seek(0)
        img_bytes = file.file.read()
        # load via face_recognition loader first (it often handles many cases)
        try:
            fr_image = face_recognition.load_image_file(io.BytesIO(img_bytes))
        except Exception:
            # fallback to our robust loader
            file.file.seek(0)
            fr_image = load_image_as_rgb(file)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=f"face_recognition error: {e}")

    # 3) compute encodings using the robust helper
    try:
        encs = get_face_encodings_from_image(fr_image)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=400, detail=f"face_recognition error: {e}")

    if not encs:
        raise HTTPException(status_code=400, detail="No face detected in image")
    if len(encs) > 1:
        raise HTTPException(status_code=400, detail="Multiple faces detected; send single-face image")

    enc = encs[0]
    enc_literal = encoding_to_vector_literal(enc)

    # 4) insert into DB correctly
    conn = get_conn()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO face_persons (employee_id, name) VALUES (%s, %s) RETURNING id",
                    (employee_id, name),
                )
                person_id = cur.fetchone()[0]
                cur.execute(
                    "INSERT INTO face_encodings (person_id, encoding) VALUES (%s, %s::vector)",
                    (person_id, enc_literal),
                )
        return {"status": "ok", "person_id": person_id}
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Database error: {e}")
    finally:
        put_conn(conn)


@app.post("/faces/recognize")
def recognize_face(
    file: UploadFile = File(...),
    threshold: float = Form(RECOGNITION_THRESHOLD),
    _: Any = Depends(require_auth),
):
    _ = validate_image_file(file)

    # prefer face_recognition.load_image_file (reliable formatting)
    file.file.seek(0)
    img_bytes = file.file.read()
    try:
        fr_image = face_recognition.load_image_file(io.BytesIO(img_bytes))
    except Exception:
        # fallback to robust loader
        file.file.seek(0)
        fr_image = load_image_as_rgb(file)

    # debug prints to stderr (optional)
    try:
        print("DBG:recognize fr_image type", type(fr_image), "dtype", getattr(fr_image, "dtype", None), "shape", getattr(fr_image, "shape", None), file=sys.stderr)
    except Exception:
        pass

    try:
        encs = get_face_encodings_from_image(fr_image)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"face_recognition error: {e}")

    if not encs:
        raise HTTPException(status_code=400, detail="No face detected")
    probe = encs[0]
    probe_literal = encoding_to_vector_literal(probe)

    conn = get_conn()
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT fe.person_id, fe.id AS encoding_id, (fe.encoding <=> %s::vector) AS distance
                    FROM face_encodings fe
                    ORDER BY distance ASC
                    LIMIT 1
                    """,
                    (probe_literal,),
                )
                row = cur.fetchone()
                if not row:
                    return JSONResponse(status_code=200, content={"match": None, "distance": None})
                person_id, encoding_id, distance = row
                distance = float(distance) if distance is not None else None
                if distance is None or distance > float(threshold):
                    return {"match": None, "distance": distance}
                # fetch person details
                cur.execute("SELECT employee_id, name FROM face_persons WHERE id = %s", (person_id,))
                person = cur.fetchone()
                return {
                    "match": {"person_id": person_id, "employee_id": person[0], "name": person[1]},
                    "distance": distance,
                }
    except psycopg2.Error as e:
        msg = e.pgerror or str(e)
        raise HTTPException(status_code=500, detail=f"Database error: {msg}")
    finally:
        put_conn(conn)


@app.post("/auth/face-login")
def face_login(
    file: UploadFile = File(...),
    threshold: float = Form(RECOGNITION_THRESHOLD),
):
    """
    Accept image file, run recognition. If a person matched within threshold,
    issue a JWT containing employee numeric id (employees.id) and name.
    """
    # validate and load image
    _ = validate_image_file(file)
    # load robustly
    file.file.seek(0)
    img_bytes = file.file.read()
    try:
        # try face_recognition loader first
        try:
            image = face_recognition.load_image_file(io.BytesIO(img_bytes))
        except Exception:
            # fallback
            file.file.seek(0)
            image = load_image_as_rgb(file)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"face_recognition error: {e}")

    # get face encoding / probe
    try:
        encs = get_face_encodings_from_image(image)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"face_recognition error: {e}")

    if not encs:
        raise HTTPException(status_code=400, detail="No face detected")
    probe = encs[0]
    probe_literal = encoding_to_vector_literal(probe)

    conn = get_conn()
    cur = None
    try:
        with conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT fe.person_id, fe.id AS encoding_id, (fe.encoding <=> %s::vector) AS distance
                    FROM face_encodings fe
                    ORDER BY distance ASC
                    LIMIT 1
                    """,
                    (probe_literal,),
                )
                row = cur.fetchone()
                if not row:
                    return JSONResponse(status_code=401, content={"detail": "No match"})
                person_id, encoding_id, distance = row
                distance = float(distance) if distance is not None else None
                if distance is None or distance > float(threshold):
                    return JSONResponse(status_code=401, content={"detail": "No match or distance too large", "distance": distance})

                # fetch employee mapping (face_persons.employee_id stores numeric employees.id)
                cur.execute("SELECT employee_id, name FROM face_persons WHERE id = %s", (person_id,))
                person = cur.fetchone()
                if not person:
                    return JSONResponse(status_code=500, content={"detail": "Matched person record not found"})
                employee_numeric_id, name = person[0], person[1]

                # build JWT
                now = datetime.utcnow()
                payload = {
                    "sub": str(employee_numeric_id),
                    "name": name,
                    "iat": int(now.timestamp()),
                    "exp": int((now + timedelta(seconds=JWT_EXP_SECONDS)).timestamp()),
                    "iss": "hrms-face-service",
                }
                token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
                return {
                    "access_token": token,
                    "token_type": "bearer",
                    "employee_id": employee_numeric_id,
                    "name": name,
                    "distance": distance,
                }
    except psycopg2.Error as e:
        raise HTTPException(
            status_code=500,
            detail=f"Database error: {e.pgerror or e}",
        )
    finally:
        try:
            if cur:
                cur.close()
        except Exception:
            pass
        try:
            if conn:
                put_conn(conn)
        except Exception:
            pass


# Health endpoint
@app.get("/health")
def health():
    return {"status": "ok", "timestamp": time.time()}
