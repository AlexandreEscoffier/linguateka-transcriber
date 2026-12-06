"""Railway fallback and outbound worker for public Instagram and YouTube media."""

import asyncio
import hmac
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from urllib.parse import parse_qs, urlsplit

import requests
from fastapi import APIRouter, Header, HTTPException, Request, Response

router = APIRouter()
jobs = {}
claimed_jobs = set()
MAX_BYTES = 64 * 1024 * 1024
WAIT_SECONDS = 40


def canonical_url(value):
    url = urlsplit(value.strip())
    if url.scheme != "https":
        return None
    parts = url.path.strip("/").split("/")
    if url.netloc in ("instagram.com", "www.instagram.com"):
        if len(parts) == 2 and parts[0] in ("reel", "p", "tv") and re.fullmatch(r"[\w-]{1,32}", parts[1]):
            return f"https://www.instagram.com/{parts[0]}/{parts[1]}/"
    if url.netloc in ("youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"):
        video_id = None
        if url.netloc == "youtu.be" and len(parts) == 1:
            video_id = parts[0]
        elif parts == ["watch"]:
            video_id = parse_qs(url.query).get("v", [""])[0]
        elif len(parts) == 2 and parts[0] == "shorts":
            video_id = parts[1]
        if video_id and re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
            return f"https://www.youtube.com/watch?v={video_id}"
    return None


async def recover_audio(url):
    if not os.getenv("HOME_RELAY_TOKEN") or len(jobs) >= 4:
        return None
    try:
        url = canonical_url(url)
    except ValueError:
        return None
    if not url:
        return None
    job_id = uuid.uuid4().hex
    future = asyncio.get_running_loop().create_future()
    directory = Path(mkdtemp(prefix="linguateka-relay-"))
    jobs[job_id] = (url, future, directory)
    try:
        if await asyncio.wait_for(future, WAIT_SECONDS):
            return directory / "audio.mp3"
    except TimeoutError:
        pass
    finally:
        jobs.pop(job_id, None)
        claimed_jobs.discard(job_id)
        if not future.done() or future.cancelled() or not future.result():
            (directory / "audio.mp3").unlink(missing_ok=True)
            directory.rmdir()
    return None


def authorize(authorization):
    token = os.getenv("HOME_RELAY_TOKEN")
    if not token or not hmac.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
        raise HTTPException(401)


@router.get("/home-relay/next")
async def next_job(authorization: str = Header(default="")):
    authorize(authorization)
    for job_id, (url, future, _) in jobs.items():
        if not future.done() and job_id not in claimed_jobs:
            claimed_jobs.add(job_id)
            return {"id": job_id, "url": url}
    return Response(status_code=204)


@router.put("/home-relay/{job_id}")
async def finish_job(job_id: str, request: Request, authorization: str = Header(default="")):
    authorize(authorization)
    job = jobs.get(job_id)
    if not job or job[1].done():
        raise HTTPException(404)
    _, future, directory = job
    if request.headers.get("content-type") == "application/octet-stream":
        with TemporaryDirectory(prefix="linguateka-upload-") as staging:
            path = Path(staging) / "audio.mp3"
            size = 0
            with path.open("wb") as file:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise HTTPException(413)
                    file.write(chunk)
            if future.done():
                raise HTTPException(404)
            if not size:
                raise HTTPException(422)
            path.replace(directory / "audio.mp3")
            future.set_result(True)
    else:
        future.set_result(False)
    return Response(status_code=204)


def worker(base_url, token):
    endpoint = base_url.rstrip("/") + "/home-relay"
    with requests.Session() as session:
        session.headers["Authorization"] = f"Bearer {token}"
        while True:
            try:
                response = session.get(endpoint + "/next", timeout=5)
                response.raise_for_status()
                if response.status_code != 204:
                    job = response.json()
                    result_url = endpoint + "/" + job["id"]
                    with TemporaryDirectory(prefix="linguateka-worker-") as directory:
                        audio = Path(directory) / "audio.mp3"
                        try:
                            subprocess.run(
                                ["yt-dlp", "--ignore-config", "--no-playlist", "--no-progress",
                                 "--socket-timeout", "6", "--retries", "0", "--max-filesize", "64M",
                                 "-f", "bestaudio/best/best*", "-x", "--audio-format", "mp3",
                                 "-o", str(audio.with_suffix(".%(ext)s")), "--", job["url"]],
                                check=True, timeout=28,
                            )
                            if not audio.is_file() or audio.stat().st_size > MAX_BYTES:
                                raise ValueError("Piste audio absente ou trop volumineuse")
                        except (OSError, ValueError, subprocess.SubprocessError) as error:
                            print(error, file=sys.stderr, flush=True)
                            session.put(result_url, timeout=5).raise_for_status()
                        else:
                            with audio.open("rb") as file:
                                session.put(result_url, data=file, timeout=8, headers={
                                    "Content-Type": "application/octet-stream",
                                }).raise_for_status()
            except requests.RequestException as error:
                print(error, file=sys.stderr, flush=True)
            time.sleep(2)


if __name__ == "__main__":
    worker(os.environ["HOME_RELAY_URL"], os.environ["HOME_RELAY_TOKEN"])
