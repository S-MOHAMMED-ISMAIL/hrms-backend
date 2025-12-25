# hrms_api.py
"""
Production-ready HRMS Face Recognition API with JWT auth (single file).
Drop into your project and run with:
  conda activate hrms_conda
  uvicorn hrms_api:app --reload --host 0.0.0.0 --port 8000
"""
import os
import time
import io
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends, status
from fastapi.security import OAuth2PasswordRequestForm, OAuth2PasswordBearer
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import psycopg2
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
from psycopg2.extras import RealDictCursor
from pgvector.psycopg2 import register_vector
from pgvector import Vector
import face_recognition
import numpy as np
from PIL import Image

# Authentication libs
from passlib.context import CryptContext
from jose import JWTError, jwt

# ---------------- Configuration ---------------- #
# DB defaults - override via env
DB_HOST = os.getenv("DB_HOST", "host.docker.internal")
DB_USER = os.getenv("DB_USER", "hrms")
DB_PASS = os.getenv("DB_PASS", "hrmspass")
DB_NAME = os.getenv("DB_NAME", "hrmsdb")
DB_PORT = os.getenv("DB_PORT", "5432")
DATABASE_URL = os.getenv("DATABASE_URL", f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}")

# JWT config
SECRET_KEY = os.getenv("SECRET_KEY", "change-me-to-a-secure-random-string")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))

# ---------------- App + DB ---------------- #
app = FastAPI(title="HRMS Face Recognition + Auth")
conn = None

# CORS (for your local UI)
origins = [
    "http://localhost:5500",
    "http://127.0.0.1:5500",
    "http://localhost:3000",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# password hashing
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

# ---------------- Startup / Shutdown ---------------- #
@app.on_event("startup")
def startup_event():
    global conn
    last_exc = None
    for attempt in range(1, 6):
        try:
            conn = psycopg2.connect(DATABASE_URL)
            conn.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
            register_vector(conn)
            # ensure extension exists
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            print("DB Connected Successfully!")
            return
        except Exception as e:
            last_exc = e
            print(f"DB connection failed, retry {attempt}/5: {e}")
            time.sleep(1)
    raise RuntimeError(f"Could not connect to DB: {last_exc}")

@app.on_event("shutdown")
def shutdown_event():
    global conn
    if conn:
        conn.close()
        conn = None

# ---------------- Helpers ---------------- #
def _get_cursor(dict_cursor: bool = False):
    if conn is None:
        raise HTTPException(status_code=500, detail="DB not initialized")
    if dict_cursor:
        return conn.cursor(cursor_factory=RealDictCursor)
    return conn.cursor()

def _image_bytes_to_np(image_bytes: bytes):
    try:
        img = face_recognition.load_image_file(io.BytesIO(image_bytes))
        return img
    except Exception:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return np.array(img)

def _encoding_from_uploadfile(upload_file: UploadFile):
    image_bytes = upload_file.file.read()
    upload_file.file.close()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded")
    img = _image_bytes_to_np(image_bytes)
    encs = face_recognition.face_encodings(img)
    if not encs:
        raise HTTPException(status_code=400, detail="No face found in image")
    if len(encs) > 1:
        print("Warning: multiple faces detected; using the first face.")
    return encs[0].tolist()

# ---------------- Auth utils ---------------- #
def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password: str) -> str:
    return pwd_context.hash(password)

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    expire = datetime.utcnow() + (expires_delta if expires_delta else timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

def get_user_by_username(username: str) -> Optional[Dict[str, Any]]:
    cur = _get_cursor(dict_cursor=True)
    try:
        cur.execute("SELECT id, employee_id, username, password_hash, role, name FROM employees WHERE username = %s", (username,))
        return cur.fetchone()
    finally:
        cur.close()

def get_user_by_employee_id(employee_id: str) -> Optional[Dict[str, Any]]:
    cur = _get_cursor(dict_cursor=True)
    try:
        cur.execute("SELECT id, employee_id, username, password_hash, role, name FROM employees WHERE employee_id = %s", (employee_id,))
        return cur.fetchone()
    finally:
        cur.close()

async def get_current_user(token: str = Depends(oauth2_scheme)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials (token invalid/expired).",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    user = get_user_by_username(username)
    if not user:
        raise credentials_exception
    return user

def require_role(user: Dict[str, Any], allowed_roles: List[str]):
    if user.get("role") not in allowed_roles:
        raise HTTPException(status_code=403, detail="Forbidden: insufficient role")

# ---------------- Models ---------------- #
class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    employee_id: Optional[str] = None
    role: Optional[str] = None

# ---------------- Routes / Auth ---------------- #
@app.get("/health")
def health():
    return {"status": "ok"}

# Auth: login (username + password). Use OAuth2PasswordRequestForm for compatibility.
@app.post("/auth/login", response_model=TokenResponse)
def login(form_data: OAuth2PasswordRequestForm = Depends()):
    # OAuth2PasswordRequestForm fields: username, password
    user = get_user_by_username(form_data.username)
    if not user:
        raise HTTPException(status_code=400, detail="Incorrect username or password")
    if not verify_password(form_data.password, user["password_hash"]):
        raise HTTPException(status_code=400, detail="Incorrect username or password")
    access_token = create_access_token({"sub": user["username"], "role": user["role"], "employee_id": user["employee_id"]})
    return {"access_token": access_token, "token_type": "bearer", "employee_id": user["employee_id"], "role": user["role"]}

@app.get("/auth/me")
def me(current_user: Dict[str, Any] = Depends(get_current_user)):
    # return safe user info
    return {"employee_id": current_user["employee_id"], "username": current_user["username"], "role": current_user["role"], "name": current_user["name"]}

# Admin route to create user (only admin can call)
@app.post("/auth/create_user")
def create_user(employee_id: str = Form(...), username: str = Form(...), password: str = Form(...), role: str = Form("employee"), name: str = Form(""), current_user: Dict[str, Any] = Depends(get_current_user)):
    require_role(current_user, ["admin"])
    pw_hash = get_password_hash(password)
    cur = _get_cursor()
    try:
        cur.execute("""
            INSERT INTO employees (employee_id, username, password_hash, role, name, created_at)
            VALUES (%s, %s, %s, %s, %s, now())
            ON CONFLICT (employee_id) DO UPDATE SET username = EXCLUDED.username, password_hash = EXCLUDED.password_hash, role = EXCLUDED.role, name = EXCLUDED.name;
        """, (employee_id, username, pw_hash, role, name))
        try:
            conn.commit()
        except Exception:
            pass
        return {"status": "ok", "employee_id": employee_id}
    except Exception as e:
        try: conn.rollback()
        except: pass
        raise HTTPException(status_code=500, detail=f"DB error: {e}")
    finally:
        cur.close()

# ---------------- Face endpoints ---------------- #
# Register face: require admin
@app.post("/register_face")
async def register_face_file(
    employee_id: str = Form(...),
    name: str = Form(...),
    file: UploadFile = File(...),
    current_user: Dict[str, Any] = Depends(get_current_user)
):
    require_role(current_user, ["admin"])
    try:
        encoding = _encoding_from_uploadfile(file)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Encoding error: {e}")

    cur = _get_cursor()
    try:
        # Upsert employee (requires UNIQUE(employee_id) on employees)
        cur.execute("""
            INSERT INTO employees (employee_id, name, username, created_at)
            VALUES (%s, %s, %s, now())
            ON CONFLICT (employee_id) DO UPDATE SET name = EXCLUDED.name
            RETURNING id;
        """, (employee_id, name, employee_id))
        row = cur.fetchone()
        emp_id = row[0] if row else None

        # create face_person
        cur.execute("INSERT INTO face_persons (employee_id, name, created_at) VALUES (%s, %s, now()) RETURNING id",
                    (emp_id, name))
        person_id = cur.fetchone()[0]

        # insert vector using pgvector.Vector
        vec = Vector(encoding)
        cur.execute("INSERT INTO face_encodings (person_id, encoding, created_at) VALUES (%s, %s, now())",
                    (person_id, vec))
        try:
            conn.commit()
        except Exception:
            pass
        return {"status": "registered", "employee_id": employee_id}
    except Exception as e:
        try: conn.rollback()
        except: pass
        raise HTTPException(status_code=500, detail=f"DB error: {e}")
    finally:
        cur.close()

# Recognize: allow anonymous (for cameras). Returns matches and optionally marks attendance.
@app.post("/recognize")
async def recognize_file(
    file: UploadFile = File(...),
    top_k: int = Form(3),
    threshold: float = Form(0.6)
):
    try:
        encoding = _encoding_from_uploadfile(file)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Encoding error: {e}")

    cur = _get_cursor(dict_cursor=True)
    try:
        cur.execute("""
            WITH target AS (SELECT %s::vector AS enc)
            SELECT fe.id AS encoding_id, fp.id AS person_id, e.employee_id, e.name,
                   (fe.encoding <-> target.enc) AS distance
            FROM face_encodings fe
            JOIN face_persons fp ON fp.id = fe.person_id
            JOIN employees e ON e.id = fp.employee_id
            CROSS JOIN target
            ORDER BY distance
            LIMIT %s;
        """, (Vector(encoding), top_k))
        rows = cur.fetchall()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"DB/search error: {e}")
    finally:
        cur.close()

    matches = [r for r in rows if (threshold is None or r["distance"] <= threshold)]
    if not matches:
        return {"matched": False, "matches": []}

    best = matches[0]
    # mark attendance (simple insert) - table name attendance_logs assumed
    try:
        c2 = _get_cursor()
        try:
            c2.execute("SELECT id FROM employees WHERE employee_id = %s", (best["employee_id"],))
            rr = c2.fetchone()
            if rr:
                emp_id = rr[0]
                c2.execute("INSERT INTO attendance_logs (employee_id, in_time, created_at, status) VALUES (%s, now(), now(), %s)",
                           (emp_id, "present"))
                try: conn.commit()
                except: pass
        finally:
            c2.close()
    except Exception as e:
        print("Warning: attendance marking failed:", e)
        try: conn.rollback()
        except: pass

    simple_matches = []
    for m in matches:
        simple_matches.append({
            "employee_id": m["employee_id"],
            "name": m["name"],
            "distance": float(m["distance"])
        })

    return {"matched": True, "matches": simple_matches}

# ---------------- Protected Admin endpoints ---------------- #
@app.get("/employees")
def list_employees(current_user: Dict[str, Any] = Depends(get_current_user)):
    require_role(current_user, ["admin"])
    cur = _get_cursor(dict_cursor=True)
    try:
        cur.execute("SELECT employee_id, username, name, role FROM employees ORDER BY id")
        return cur.fetchall()
    finally:
        cur.close()

# Simple attendance query example (admin)
@app.get("/attendance/today")
def attendance_today(current_user: Dict[str, Any] = Depends(get_current_user)):
    require_role(current_user, ["admin"])
    cur = _get_cursor(dict_cursor=True)
    try:
        cur.execute("SELECT * FROM attendance_logs WHERE date(created_at) = CURRENT_DATE ORDER BY created_at DESC LIMIT 500")
        return cur.fetchall()
    finally:
        cur.close()
