import os
import json
import uuid
import secrets
import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from boto3.s3.transfer import TransferConfig

from fastapi import FastAPI, UploadFile, File, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


# =====================================
# CONFIGURATION
# =====================================

MAX_MOVIE_BYTES = int(os.getenv(
    "MAX_MOVIE_BYTES", str(20 * 1024**3)
))
MAX_AUDIO_BYTES = int(os.getenv(
    "MAX_AUDIO_BYTES", str(500 * 1024**2)
))

CHUNK_SIZE = 64 * 1024 * 1024

BUCKET_NAME = os.getenv("S3_BUCKET_NAME")
ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL")
REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-005")

app = FastAPI(
    title="SH Film Hub AI Studio API",
    version="0.6.0"
)

origins = os.getenv(
    "CORS_ORIGINS",
    "https://thepeyas-rgb.github.io"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[x.strip() for x in origins],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# =====================================
# B2 CONNECTION
# =====================================

def get_s3_client():

    access_key = os.getenv("AWS_ACCESS_KEY_ID")
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")

    if not all([
        access_key,
        secret_key,
        BUCKET_NAME,
        ENDPOINT_URL
    ]):
        raise RuntimeError("B2 environment variables missing.")

    return boto3.client(
        "s3",
        endpoint_url=ENDPOINT_URL,
        region_name=REGION,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            max_pool_connections=4
        )
    )


TRANSFER_CONFIG = TransferConfig(
    multipart_threshold=CHUNK_SIZE,
    multipart_chunksize=CHUNK_SIZE,
    max_concurrency=2,
    use_threads=True
)


# =====================================
# GENERAL HELPERS
# =====================================

def now():
    return datetime.now(timezone.utc).isoformat()


def safe_suffix(filename, fallback):

    suffix = Path(filename or "").suffix.lower()

    if not suffix or len(suffix) > 12:
        return fallback

    return suffix


def save_json(key, data):

    body = json.dumps(data, indent=2).encode("utf-8")

    get_s3_client().put_object(
        Bucket=BUCKET_NAME,
        Key=key,
        Body=body,
        ContentType="application/json"
    )


def read_json(key):

    try:
        response = get_s3_client().get_object(
            Bucket=BUCKET_NAME,
            Key=key
        )

        return json.loads(
            response["Body"].read().decode("utf-8")
        )

    except ClientError as error:

        code = error.response.get(
            "Error", {}
        ).get("Code", "")

        if code in ("NoSuchKey", "404", "NotFound"):
            raise HTTPException(404, "Record not found.")

        raise


def save_project_metadata(record):

    save_json(
        f"projects/{record['project_id']}/project.json",
        record
    )


def read_project_metadata(project_id):

    return read_json(
        f"projects/{project_id}/project.json"
    )


def get_upload_session(session_id):

    try:
        uuid.UUID(session_id)
    except ValueError:
        raise HTTPException(400, "Invalid upload session ID.")

    return read_json(
        f"upload-sessions/{session_id}.json"
    )


def delete_b2_object(key):

    try:
        get_s3_client().delete_object(
            Bucket=BUCKET_NAME,
            Key=key
        )
    except Exception:
        pass


# =====================================
# REQUEST MODELS
# =====================================

class InitiateRequest(BaseModel):
    project_id: Optional[str] = None
    file_type: str
    filename: str
    content_type: str = "application/octet-stream"
    file_size: int


class PartURLRequest(BaseModel):
    part_number: int


class CompletedPart(BaseModel):
    PartNumber: int
    ETag: str


class CompleteUploadRequest(BaseModel):
    parts: List[CompletedPart]


class FinalizeProjectRequest(BaseModel):
    movie_upload_id: str
    narration_upload_id: str


# =====================================
# HEALTH CHECK
# =====================================

@app.get("/api/health")
async def health():

    return {
        "status": "ok",
        "service": "SH Film Hub AI Studio API",
        "storage": "Backblaze B2",
        "version": "0.6.0"
    }


# =====================================
# INITIATE MULTIPART UPLOAD
# =====================================

@app.post("/api/uploads/initiate")
async def initiate_upload(data: InitiateRequest):

    if data.file_type not in ("movie", "narration"):
        raise HTTPException(400, "Invalid file type.")

    if data.file_size <= 0:
        raise HTTPException(400, "File is empty.")

    if data.file_type == "movie":
        if data.file_size > MAX_MOVIE_BYTES:
            raise HTTPException(413, "Movie is too large.")

        allowed = {
            ".mkv", ".mp4", ".mov",
            ".avi", ".webm"
        }

        fallback = ".video"

    else:
        if data.file_size > MAX_AUDIO_BYTES:
            raise HTTPException(413, "Narration is too large.")

        allowed = {
            ".mp3", ".wav", ".m4a",
            ".aac", ".ogg", ".flac"
        }

        fallback = ".audio"

    suffix = safe_suffix(data.filename, fallback)

    if suffix not in allowed and suffix != fallback:
        raise HTTPException(415, "Unsupported file format.")

    if data.project_id:

        try:
            project_id = str(uuid.UUID(data.project_id))
        except ValueError:
            raise HTTPException(400, "Invalid project ID.")

    else:
        project_id = str(uuid.uuid4())

    session_id = str(uuid.uuid4())

    object_key = (
        f"projects/{project_id}/"
        f"{data.file_type}{suffix}"
    )

    total_parts = (
        data.file_size + CHUNK_SIZE - 1
    ) // CHUNK_SIZE

    if total_parts > 10000:
        raise HTTPException(413, "Too many upload parts.")

    client = get_s3_client()

    try:

        result = await asyncio.to_thread(
            client.create_multipart_upload,
            Bucket=BUCKET_NAME,
            Key=object_key,
            ContentType=data.content_type
        )

        session = {
            "session_id": session_id,
            "project_id": project_id,
            "file_type": data.file_type,
            "filename": data.filename,
            "content_type": data.content_type,
            "file_size": data.file_size,
            "object_key": object_key,
            "s3_upload_id": result["UploadId"],
            "total_parts": total_parts,
            "status": "initiated",
            "created_at": now()
        }

        await asyncio.to_thread(
            save_json,
            f"upload-sessions/{session_id}.json",
            session
        )

        return {
            "project_id": project_id,
            "session_id": session_id,
            "part_size": CHUNK_SIZE,
            "total_parts": total_parts,
            "status": "initiated"
        }

    except Exception as error:

        raise HTTPException(
            502,
            f"Could not initiate B2 upload: {type(error).__name__}"
        )


# =====================================
# GET PRESIGNED URL FOR EACH PART
# =====================================

@app.post("/api/uploads/{session_id}/part-url")
async def get_part_url(
    session_id: str,
    data: PartURLRequest
):

    session = await asyncio.to_thread(
        get_upload_session,
        session_id
    )

    if session["status"] != "initiated":
        raise HTTPException(409, "Upload is not active.")

    part_number = data.part_number

    if not 1 <= part_number <= session["total_parts"]:
        raise HTTPException(400, "Invalid part number.")

    client = get_s3_client()

    try:

        url = await asyncio.to_thread(
            client.generate_presigned_url,
            "upload_part",
            Params={
                "Bucket": BUCKET_NAME,
                "Key": session["object_key"],
                "UploadId": session["s3_upload_id"],
                "PartNumber": part_number
            },
            ExpiresIn=3600
        )

        return {
            "part_number": part_number,
            "url": url,
            "expires_in": 3600
        }

    except Exception as error:

        raise HTTPException(
            502,
            f"Could not create upload URL: {type(error).__name__}"
        )


# =====================================
# COMPLETE ONE FILE UPLOAD
# =====================================

@app.post("/api/uploads/{session_id}/complete")
async def complete_upload(
    session_id: str,
    data: CompleteUploadRequest
):

    session = await asyncio.to_thread(
        get_upload_session,
        session_id
    )

    if session["status"] == "completed":
        return {"status": "completed"}

    if session["status"] != "initiated":
        raise HTTPException(409, "Upload is not active.")

    if len(data.parts) != session["total_parts"]:
        raise HTTPException(400, "Missing upload parts.")

    numbers = [p.PartNumber for p in data.parts]

    if sorted(numbers) != list(
        range(1, session["total_parts"] + 1)
    ):
        raise HTTPException(400, "Invalid part sequence.")

    parts = [
        {
            "PartNumber": p.PartNumber,
            "ETag": p.ETag
        }
        for p in sorted(data.parts, key=lambda p: p.PartNumber)
    ]

    client = get_s3_client()

    try:

        await asyncio.to_thread(
            client.complete_multipart_upload,
            Bucket=BUCKET_NAME,
            Key=session["object_key"],
            UploadId=session["s3_upload_id"],
            MultipartUpload={"Parts": parts}
        )

        session["status"] = "completed"
        session["completed_at"] = now()

        await asyncio.to_thread(
            save_json,
            f"upload-sessions/{session_id}.json",
            session
        )

        return {
            "status": "completed",
            "session_id": session_id,
            "project_id": session["project_id"]
        }

    except Exception as error:

        raise HTTPException(
            502,
            f"Could not complete upload: {type(error).__name__}"
        )


# =====================================
# FINALIZE PROJECT
# =====================================

@app.post("/api/projects/{project_id}/finalize")
async def finalize_project(
    project_id: str,
    data: FinalizeProjectRequest
):

    try:
        project_id = str(uuid.UUID(project_id))
    except ValueError:
        raise HTTPException(400, "Invalid project ID.")

    movie = await asyncio.to_thread(
        get_upload_session,
        data.movie_upload_id
    )

    narration = await asyncio.to_thread(
        get_upload_session,
        data.narration_upload_id
    )

    if movie["project_id"] != project_id:
        raise HTTPException(400, "Movie project mismatch.")

    if narration["project_id"] != project_id:
        raise HTTPException(400, "Narration project mismatch.")

    if movie["file_type"] != "movie":
        raise HTTPException(400, "Invalid movie upload.")

    if narration["file_type"] != "narration":
        raise HTTPException(400, "Invalid narration upload.")

    if movie["status"] != "completed":
        raise HTTPException(409, "Movie upload is incomplete.")

    if narration["status"] != "completed":
        raise HTTPException(409, "Narration upload is incomplete.")

    record = {
        "project_id": project_id,
        "status": "uploaded",
        "created_at": now(),
        "storage": "backblaze_b2",

        "movie": {
            "filename": movie["filename"],
            "bytes": movie["file_size"],
            "stored_as": Path(movie["object_key"]).name,
            "storage_key": movie["object_key"]
        },

        "narration": {
            "filename": narration["filename"],
            "bytes": narration["file_size"],
            "stored_as": Path(narration["object_key"]).name,
            "storage_key": narration["object_key"]
        },

        "settings": {
            "resolution": "1080p",
            "workflow": "review_before_export",
            "normal_scene_max_seconds": 3,
            "slow_motion_exception_seconds": [3, 4],
            "original_movie_audio": "removed",
            "final_audio": "narration_only"
        }
    }

    try:

        await asyncio.to_thread(
            save_project_metadata,
            record
        )

        return record

    except Exception as error:

        raise HTTPException(
            502,
            f"Could not finalize project: {type(error).__name__}"
        )


# =====================================
# ABORT UPLOAD
# =====================================

@app.post("/api/uploads/{session_id}/abort")
async def abort_upload(session_id: str):

    session = await asyncio.to_thread(
        get_upload_session,
        session_id
    )

    if session["status"] == "completed":
        raise HTTPException(409, "Upload already completed.")

    client = get_s3_client()

    try:

        await asyncio.to_thread(
            client.abort_multipart_upload,
            Bucket=BUCKET_NAME,
            Key=session["object_key"],
            UploadId=session["s3_upload_id"]
        )

        session["status"] = "aborted"

        await asyncio.to_thread(
            save_json,
            f"upload-sessions/{session_id}.json",
            session
        )

        return {"status": "aborted"}

    except Exception as error:

        raise HTTPException(
            502,
            f"Could not abort upload: {type(error).__name__}"
        )


# =====================================
# OLD UPLOAD API (BACKWARD COMPATIBILITY)
# =====================================

@app.post("/api/projects")
async def create_project(
    movie: UploadFile = File(...),
    narration: UploadFile = File(...)
):

    movie_type = (movie.content_type or "").lower()
    audio_type = (narration.content_type or "").lower()

    allowed_video = {
        ".mkv", ".mp4", ".mov", ".avi", ".webm"
    }

    allowed_audio = {
        ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"
    }

    movie_ext = Path(movie.filename or "").suffix.lower()
    audio_ext = Path(narration.filename or "").suffix.lower()

    if not (
        movie_type.startswith("video/")
        or movie_ext in allowed_video
    ):
        raise HTTPException(415, "Unsupported movie format.")

    if not (
        audio_type.startswith("audio/")
        or audio_ext in allowed_audio
    ):
        raise HTTPException(415, "Unsupported narration format.")

    project_id = str(uuid.uuid4())

    movie_key = (
        f"projects/{project_id}/movie"
        + safe_suffix(movie.filename, ".video")
    )

    audio_key = (
        f"projects/{project_id}/narration"
        + safe_suffix(narration.filename, ".audio")
    )

    uploaded = []

    try:

        movie.file.seek(0, os.SEEK_END)
        movie_size = movie.file.tell()
        movie.file.seek(0)

        narration.file.seek(0, os.SEEK_END)
        audio_size = narration.file.tell()
        narration.file.seek(0)

        if not movie_size or not audio_size:
            raise HTTPException(400, "An uploaded file is empty.")

        if movie_size > MAX_MOVIE_BYTES:
            raise HTTPException(413, "Movie is too large.")

        if audio_size > MAX_AUDIO_BYTES:
            raise HTTPException(413, "Narration is too large.")

        client = get_s3_client()

        await asyncio.to_thread(
            client.upload_fileobj,
            movie.file,
            BUCKET_NAME,
            movie_key,
            ExtraArgs={"ContentType": movie_type or "application/octet-stream"},
            Config=TRANSFER_CONFIG
        )

        uploaded.append(movie_key)

        await asyncio.to_thread(
            client.upload_fileobj,
            narration.file,
            BUCKET_NAME,
            audio_key,
            ExtraArgs={"ContentType": audio_type or "application/octet-stream"},
            Config=TRANSFER_CONFIG
        )

        uploaded.append(audio_key)

        record = {
            "project_id": project_id,
            "status": "uploaded",
            "created_at": now(),
            "storage": "backblaze_b2",

            "movie": {
                "filename": movie.filename,
                "bytes": movie_size,
                "stored_as": Path(movie_key).name,
                "storage_key": movie_key
            },

            "narration": {
                "filename": narration.filename,
                "bytes": audio_size,
                "stored_as": Path(audio_key).name,
                "storage_key": audio_key
            },

            "settings": {
                "resolution": "1080p",
                "workflow": "review_before_export",
                "normal_scene_max_seconds": 3,
                "slow_motion_exception_seconds": [3, 4],
                "original_movie_audio": "removed",
                "final_audio": "narration_only"
            }
        }

        await asyncio.to_thread(
            save_project_metadata,
            record
        )

        return record

    except HTTPException:
        for key in uploaded:
            await asyncio.to_thread(delete_b2_object, key)
        raise

    except Exception as error:
        for key in uploaded:
            await asyncio.to_thread(delete_b2_object, key)

        raise HTTPException(
            502,
            f"B2 upload failed: {type(error).__name__}"
        )

    finally:
        await movie.close()
        await narration.close()


# =====================================
# GET PROJECT
# =====================================

@app.get("/api/projects/{project_id}")
async def get_project(project_id: str):

    try:
        project_id = str(uuid.UUID(project_id))
    except ValueError:
        raise HTTPException(400, "Invalid project ID.")

    try:
        return await asyncio.to_thread(
            read_project_metadata,
            project_id
        )

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            502,
            f"Could not read project: {type(error).__name__}"
        )
# =====================================
# AI PROCESSING JOB API - VERSION 0.5.0
# =====================================

def read_job_metadata(job_id):
    return read_json(f"jobs/{job_id}/job.json")


@app.post("/api/projects/{project_id}/process")
async def start_processing(project_id: str):

    try:
        project_id = str(uuid.UUID(project_id))
    except ValueError:
        raise HTTPException(400, "Invalid project ID.")

    project = await asyncio.to_thread(
        read_project_metadata, project_id
    )

    if project.get("status") not in ("uploaded", "queued", "failed"):
        raise HTTPException(
            409, "Project is not ready for processing."
        )

    # Return existing active job instead of creating duplicates.
    existing_id = project.get("processing_job_id")

    if existing_id:
        try:
            existing_job = await asyncio.to_thread(
                read_job_metadata, existing_id
            )

            if existing_job.get("status") in (
                "queued", "processing"
            ):
                return existing_job

        except HTTPException:
            pass

    job_id = str(uuid.uuid4())
    timestamp = now()

    job = {
        "job_id": job_id,
        "project_id": project_id,
        "status": "queued",
        "stage": "waiting_for_worker",
        "progress": 0,
        "created_at": timestamp,
        "updated_at": timestamp,
        "attempts": 0,
        "inputs": {
            "movie": project["movie"]["storage_key"],
            "narration": project["narration"]["storage_key"]
        },
        "settings": project.get("settings", {}),
        "output": None,
        "error": None
    }

    try:
        await asyncio.to_thread(
            save_json,
            f"jobs/{job_id}/job.json",
            job
        )

        project["status"] = "queued"
        project["processing_job_id"] = job_id
        project["updated_at"] = timestamp

        await asyncio.to_thread(
            save_project_metadata, project
        )

        return job

    except Exception as error:
        raise HTTPException(
            502,
            f"Could not create processing job: {type(error).__name__}"
        )


@app.get("/api/jobs/{job_id}")
async def get_processing_job(job_id: str):

    try:
        job_id = str(uuid.UUID(job_id))
    except ValueError:
        raise HTTPException(400, "Invalid job ID.")

    return await asyncio.to_thread(
        read_job_metadata, job_id
    )
# =====================================
# SECURE WORKER API - VERSION 0.6.0
# =====================================

class WorkerStatusRequest(BaseModel):
    status: str
    stage: str
    progress: int
    error: Optional[str] = None
    output: Optional[dict] = None


def verify_worker_secret(secret):
    expected = os.getenv("WORKER_SECRET")

    if not expected or not secret:
        raise HTTPException(401, "Worker authentication required.")

    if not secrets.compare_digest(expected, secret):
        raise HTTPException(403, "Invalid worker secret.")


@app.post("/api/worker/jobs/{job_id}/claim")
async def worker_claim_job(
    job_id: str,
    x_worker_secret: Optional[str] = Header(None)
):
    verify_worker_secret(x_worker_secret)

    try:
        job_id = str(uuid.UUID(job_id))
    except ValueError:
        raise HTTPException(400, "Invalid job ID.")

    job = await asyncio.to_thread(read_job_metadata, job_id)

    if job["status"] != "queued":
        raise HTTPException(409, "Job is not available.")

    job["status"] = "processing"
    job["stage"] = "worker_started"
    job["progress"] = 1
    job["attempts"] = job.get("attempts", 0) + 1
    job["updated_at"] = now()

    await asyncio.to_thread(
        save_json,
        f"jobs/{job_id}/job.json",
        job
    )

    return job


@app.post("/api/worker/jobs/{job_id}/status")
async def worker_update_job(
    job_id: str,
    data: WorkerStatusRequest,
    x_worker_secret: Optional[str] = Header(None)
):
    verify_worker_secret(x_worker_secret)

    try:
        job_id = str(uuid.UUID(job_id))
    except ValueError:
        raise HTTPException(400, "Invalid job ID.")

    if data.status not in ("processing", "completed", "failed"):
        raise HTTPException(400, "Invalid job status.")

    if not 0 <= data.progress <= 100:
        raise HTTPException(400, "Progress must be between 0 and 100.")

    if not data.stage or len(data.stage) > 100:
        raise HTTPException(400, "Invalid processing stage.")

    job = await asyncio.to_thread(read_job_metadata, job_id)

    if job["status"] != "processing":
        raise HTTPException(409, "Job is not being processed.")

    job["status"] = data.status
    job["stage"] = data.stage
    job["progress"] = data.progress
    job["updated_at"] = now()

    if data.error:
        job["error"] = data.error

    if data.output is not None:
        job["output"] = data.output

    await asyncio.to_thread(
        save_json,
        f"jobs/{job_id}/job.json",
        job
    )

    project = await asyncio.to_thread(
        read_project_metadata,
        job["project_id"]
    )

    project["status"] = data.status
    project["updated_at"] = now()

    await asyncio.to_thread(
        save_project_metadata,
        project
    )

    return job
