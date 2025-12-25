# auth_utils.py
import os
from datetime import datetime, timedelta
import jwt
from fastapi import HTTPException


JWT_SECRET = os.getenv("JWT_SECRET", "change-me-now")
JWT_ALGO = os.getenv("JWT_ALGO", "HS256")
JWT_EXP_SECONDS = int(os.getenv("JWT_EXP_SECONDS", "3600"))


def create_token(payload: dict, exp_seconds: int = None) -> str:
exp = datetime.utcnow() + timedelta(seconds=(exp_seconds or JWT_EXP_SECONDS))
data = payload.copy()
data.update({"exp": exp})
token = jwt.encode(data, JWT_SECRET, algorithm=JWT_ALGO)
# pyjwt returns str in v2+; ensure string
if isinstance(token, bytes):
token = token.decode()
return token


def verify_token(token: str) -> dict:
try:
data = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGO])
return data
except jwt.ExpiredSignatureError:
raise HTTPException(status_code=401, detail="Token expired")
except jwt.InvalidTokenError:
raise HTTPException(status_code=401, detail="Invalid token")