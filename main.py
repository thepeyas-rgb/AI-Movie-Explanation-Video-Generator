import os
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

APP_DIR = Path(os.getenv("SH_STORAGE_DIR", "./storage")).resolve()
PROJECTS_DIR = APP_DIR / "projects"
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

MAX_MOVIE_BYTES = int(os.getenv("MAX_MOVIE_BYTES", str(20 * 1024**3)))
MAX_AUDIO_BYTES = int(os.getenv("MAX_AUDIO_BYTES", str(500 * 1024**2)))
CHUNK_SIZE = 1024 * 1024

app = FastAPI(title="SH Film Hub AI Studio API", version="0.2.0")

origins = os.getenv("CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in origins],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

def safe_suffix(filename: str, fallback: str) -> str:
    suffix = Path(filename or "").suffix.lower()
    if not suffix or len(suffix) > 12:
        return fallback
    return suffix

async def save_upload(upload: UploadFile, destination: Path, limit: int):
    total = 0
    try:
        with destination.open("wb") as output:
            while True:
                chunk = await upload.read(CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    output.close()
                    destination.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail=f"{upload.filename} exceeds the configured upload limit.")
                output.write(chunk)
    finally:
        await upload.close()
    if total == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"{upload.filename} is empty.")
    return total

@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "SH Film Hub AI Studio API"}

@app.post("/api/projects")
async def create_project(
    movie: UploadFile = File(...),
    narration: UploadFile = File(...)
):
    movie_type = (movie.content_type or "").lower()
    audio_type = (narration.content_type or "").lower()
    if not (movie_type.startswith("video/") or Path(movie.filename or "").suffix.lower() in {".mkv", ".mp4", ".mov", ".avi", ".webm"}):
        raise HTTPException(status_code=415, detail="Movie must be a supported video file.")
    if not (audio_type.startswith("audio/") or Path(narration.filename or "").suffix.lower() in {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}):
        raise HTTPException(status_code=415, detail="Narration must be a supported audio file.")

    project_id = str(uuid.uuid4())
    project_dir = PROJECTS_DIR / project_id
    project_dir.mkdir(parents=True, exist_ok=False)

    movie_path = project_dir / ("movie" + safe_suffix(movie.filename, ".video"))
    audio_path = project_dir / ("narration" + safe_suffix(narration.filename, ".audio"))

    try:
        movie_size = await save_upload(movie, movie_path, MAX_MOVIE_BYTES)
        audio_size = await save_upload(narration, audio_path, MAX_AUDIO_BYTES)
    except Exception:
        for item in project_dir.glob("*"):
            item.unlink(missing_ok=True)
        project_dir.rmdir()
        raise

    record = {
        "project_id": project_id,
        "status": "uploaded",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "movie": {"filename": movie.filename, "bytes": movie_size, "stored_as": movie_path.name},
        "narration": {"filename": narration.filename, "bytes": audio_size, "stored_as": audio_path.name},
        "settings": {
            "resolution": "1080p",
            "workflow": "review_before_export",
            "normal_scene_max_seconds": 3,
            "slow_motion_exception_seconds": [3, 4]
        }
    }
    (project_dir / "project.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record

@app.get("/api/projects/{project_id}")
async def get_project(project_id: str):
    # UUID validation prevents path traversal.
    try:
        uuid.UUID(project_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid project ID.")
    metadata = PROJECTS_DIR / project_id / "project.json"
    if not metadata.exists():
        raise HTTPException(status_code=404, detail="Project not found.")
    return json.loads(metadata.read_text(encoding="utf-8"))
