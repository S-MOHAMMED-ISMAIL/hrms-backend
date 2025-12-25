# auth_login.py
from datetime import datetime, timedelta
from fastapi import APIRouter, HTTPException, Depends, Request
from pydantic import BaseModel
import os
import jwt
import psycopg2
from psycopg2.extras import RealDictCursor

# Config - prefer to set via env in production
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_NAME = os.getenv("DB_NAME", "hrmsdb")
DB_USER = os.getenv("DB_USER", "hrms")
DB_PASS = os.getenv("DB_PASS", "hrmspass")
JWT_SECRET = os.getenv("JWT_SECRET", "change_this_to_a_secret")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24  # 24 hours

router = APIRouter()

class LoginRequest(BaseModel):
    username: str
    password: str

def get_db_conn():
    return psycopg2.connect(
        host=DB_HOST,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASS
    )

@router.post("/auth/login")
def login(data: LoginRequest):
    """
    Check username + password against employees table using pgcrypto crypt() check.
    Returns JWT on success.
    """
    conn = get_db_conn()
    try:
        cur = conn.cursor(cursor_factory=RealDictCursor)
        cur.execute(
            """
            SELECT id, name, employee_id, role
            FROM employees
            WHERE username = %s AND password_hash = crypt(%s, password_hash)
            LIMIT 1
            """,
            (data.username, data.password)
        )
        user = cur.fetchone()
    finally:
        conn.close()

    if not user:
        raise HTTPException(status_code=401, detail="Invalid username or password")

    now = datetime.utcnow()
    payload = {
        "sub": str(user["id"]),
        "name": user["name"],
        "employee_id": user["employee_id"],
        "role": user["role"],
        "iat": now,
        "exp": now + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES),
        "iss": "hrms-backend"
    }
    token = jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)

    return {"access_token": token, "token_type": "bearer", "user": {"id": user["id"], "name": user["name"], "role": user["role"]}}


# Optional helper dependency to protect routes
from fastapi import Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

security = HTTPBearer()

def get_current_user(credentials: HTTPAuthorizationCredentials = Security(security)):
    token = credentials.credentials
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return payload  # payload has user info (sub, name, employee_id, role)
