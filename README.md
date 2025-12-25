# HRMS Face Recognition Service

This service handles:
- Face registration
- Face recognition
- Face-based login

## Tech Stack
- FastAPI
- face_recognition
- PostgreSQL + pgvector

## Run Locally
```bash
python -m uvicorn hrms_api.face_service:app --reload --host 0.0.0.0 --port 8000
