
import os
import json
import uuid
import asyncio
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from boto3.s3.transfer import TransferConfig

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware


# ==============================
# CONFIGURATION
# ==============================

MAX_MOVIE_BYTES = int(
    os.getenv("MAX_MOVIE_BYTES", str(20 * 1024**3))
)

MAX_AUDIO_BYTES = int(
    os.getenv("MAX_AUDIO_BYTES", str(500 * 1024**2))
)

CHUNK_SIZE = 64 * 1024 * 1024

BUCKET_NAME = os.getenv("S3_BUCKET_NAME")
ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL")
REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-005")


app = FastAPI(
    title="SH Film Hub AI Studio API",
    version="0.3.0"
)


origins = os.getenv("CORS_ORIGINS", "*").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in origins],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ==============================
# BACKBLAZE B2 CONNECTION
# ==============================

def get_s3_client():

    access_key = os.getenv("AWS_ACCESS_KEY_ID")
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")

    if not all([
        access_key,
        secret_key,
        BUCKET_NAME,
        ENDPOINT_URL
    ]):
        raise RuntimeError(
            "Backblaze B2 environment variables are missing."
        )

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


# ==============================
# FILE HELPERS
# ==============================

def safe_suffix(filename: str, fallback: str) -> str:

    suffix = Path(filename or "").suffix.lower()

    if not suffix or len(suffix) > 12:
        return fallback

    return suffix


def get_upload_size(upload: UploadFile) -> int:

    upload.file.seek(0, os.SEEK_END)
    size = upload.file.tell()
    upload.file.seek(0)

    return size


def upload_to_b2(upload, object_key, content_type):

    client = get_s3_client()

    upload.seek(0)

    client.upload_fileobj(
        upload,
        BUCKET_NAME,
        object_key,
        ExtraArgs={
            "ContentType": content_type or "application/octet-stream"
        },
        Config=TRANSFER_CONFIG
    )


def save_project_metadata(record):

    client = get_s3_client()

    key = f"projects/{record['project_id']}/project.json"

    body = json.dumps(
        record,
        indent=2
    ).encode("utf-8")

    client.put_object(
        Bucket=BUCKET_NAME,
        Key=key,
        Body=body,
        ContentType="application/json"
    )


def read_project_metadata(project_id):

    client = get_s3_client()

    key = f"projects/{project_id}/project.json"

    try:
        response = client.get_object(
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
            raise HTTPException(
                status_code=404,
                detail="Project not found."
            )

        raise


def delete_b2_object(object_key):

    try:
        client = get_s3_client()

        client.delete_object(
            Bucket=BUCKET_NAME,
            Key=object_key
        )

    except Exception:
        pass


# ==============================
# HEALTH CHECK
# ==============================

@app.get("/api/health")
async def health():

    return {
        "status": "ok",
        "service": "SH Film Hub AI Studio API",
        "storage": "Backblaze B2"
    }


# ==============================
# CREATE PROJECT
# ==============================

@app.post("/api/projects")
async def create_project(
    movie: UploadFile = File(...),
    narration: UploadFile = File(...)
):

    movie_type = (
        movie.content_type or ""
    ).lower()

    audio_type = (
        narration.content_type or ""
    ).lower()

    movie_ext = Path(
        movie.filename or ""
    ).suffix.lower()

    audio_ext = Path(
        narration.filename or ""
    ).suffix.lower()

    allowed_video = {
        ".mkv", ".mp4", ".mov",
        ".avi", ".webm"
    }

    allowed_audio = {
        ".mp3", ".wav", ".m4a",
        ".aac", ".ogg", ".flac"
    }

    if not (
        movie_type.startswith("video/")
        or movie_ext in allowed_video
    ):
        await movie.close()
        await narration.close()

        raise HTTPException(
            status_code=415,
            detail="Movie must be a supported video file."
        )

    if not (
        audio_type.startswith("audio/")
        or audio_ext in allowed_audio
    ):
        await movie.close()
        await narration.close()

        raise HTTPException(
            status_code=415,
            detail="Narration must be a supported audio file."
        )

    project_id = str(uuid.uuid4())

    movie_key = (
        f"projects/{project_id}/movie"
        + safe_suffix(movie.filename, ".video")
    )

    audio_key = (
        f"projects/{project_id}/narration"
        + safe_suffix(narration.filename, ".audio")
    )

    uploaded_keys = []

    try:

        # Check file sizes without loading files into RAM.

        movie_size = get_upload_size(movie)
        audio_size = get_upload_size(narration)

        if movie_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Movie file is empty."
            )

        if audio_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Narration file is empty."
            )

        if movie_size > MAX_MOVIE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Movie exceeds the configured upload limit."
            )

        if audio_size > MAX_AUDIO_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Narration exceeds the configured upload limit."
            )

        # Upload movie to Backblaze B2.

        await asyncio.to_thread(
            upload_to_b2,
            movie.file,
            movie_key,
            movie_type
        )

        uploaded_keys.append(movie_key)

        # Upload narration to Backblaze B2.

        await asyncio.to_thread(
            upload_to_b2,
            narration.file,
            audio_key,
            audio_type
        )

        uploaded_keys.append(audio_key)

        # Project information.

        record = {
            "project_id": project_id,
            "status": "uploaded",
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),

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

        # Save project metadata in B2.

        await asyncio.to_thread(
            save_project_metadata,
            record
        )

        return record

    except HTTPException:
        for key in uploaded_keys:
            await asyncio.to_thread(
                delete_b2_object,
                key
            )
        raise

    except Exception as error:

        for key in uploaded_keys:
            await asyncio.to_thread(
                delete_b2_object,
                key
            )

        raise HTTPException(
            status_code=502,
            detail=(
                "Backblaze B2 upload failed. "
                "Check storage credentials and bucket permissions. "
                f"Error: {type(error).__name__}"
            )
        )

    finally:
        await movie.close()
        await narration.close()


# ==============================
# GET PROJECT
# ==============================

@app.get("/api/projects/{project_id}")
async def get_project(project_id: str):

    try:
        uuid.UUID(project_id)

    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid project ID."
        )

    try:

        return await asyncio.to_thread(
            read_project_metadata,
            project_id
        )

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=502,
            detail=(
                "Could not read project from Backblaze B2. "
                f"Error: {type(error).__name__}"
            )
        )
