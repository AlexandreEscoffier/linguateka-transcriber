import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

router = APIRouter(prefix="/community")
Platform = Literal["YouTube", "Instagram", "TikTok"]
Level = Literal["", "A1", "A2", "B1", "B2", "C1", "C2"]

class Publication(BaseModel):
    url: str = Field(max_length=400)
    platform: Platform
    language: str = Field(pattern=r"^[a-z]{2,3}$")
    level: Level = ""
    thumbnail: str | None = Field(default=None, max_length=2000)

@contextmanager
def database():
    mount = os.getenv("RAILWAY_VOLUME_MOUNT_PATH")
    path = os.getenv("COMMUNITY_DB_PATH") or (str(Path(mount) / "community.sqlite3") if mount else None)
    if not path:
        raise HTTPException(503, "Community storage unavailable")
    db = sqlite3.connect(path)
    try:
        db.row_factory = sqlite3.Row
        with db:
            db.execute('''CREATE TABLE IF NOT EXISTS publications (
                id INTEGER PRIMARY KEY, url TEXT UNIQUE NOT NULL, platform TEXT NOT NULL,
                language TEXT NOT NULL, level TEXT NOT NULL, topics TEXT NOT NULL, thumbnail TEXT
            )''')
            db.execute('''CREATE TABLE IF NOT EXISTS searchable_text (
                publication_id INTEGER PRIMARY KEY,
                transcript TEXT NOT NULL, translation TEXT NOT NULL
            )''')
            yield db
    finally:
        db.close()

@router.get("")
def list_publications(language: str = Query("", max_length=3), platform: str = Query("", max_length=10),
                      level: Level = "", q: str = Query("", max_length=100), before: int = Query(0, ge=0)):
    sql = '''SELECT p.id, p.url, p.platform, p.language, p.level, p.thumbnail, t.transcript, t.translation
        FROM publications p LEFT JOIN searchable_text t ON t.publication_id = p.id
        WHERE (? = '' OR language = ?) AND (? = '' OR platform = ?)
        AND (? = '' OR level = ?) AND (? = 0 OR id < ?)
        ORDER BY p.id DESC'''
    query = q.strip().casefold()
    with database() as db:
        rows = db.execute(sql, (language, language, platform, platform, level, level, before, before))
        result = []
        for row in rows:
            transcript = row["transcript"] or ""
            translation = row["translation"] or ""
            if query and not any(query in text.casefold() for text in (transcript, translation)):
                continue
            result.append({key: row[key] for key in ("id", "url", "platform", "language", "level", "thumbnail")})
            if len(result) == 60:
                break
        return result

@router.post("")
def publish(item: Publication):
    patterns = {
        "YouTube": r"https://www\.youtube\.com/watch\?v=[\w-]{11}",
        "Instagram": r"https://www\.instagram\.com/(?:reel|p)/[\w-]{1,32}/",
        "TikTok": r"https://www\.tiktok\.com/@[\w.-]+/video/[0-9]+",
    }
    if not re.fullmatch(patterns[item.platform], item.url, re.ASCII) or item.language == "und":
        raise HTTPException(422, "Invalid video or language")
    thumbnail = item.thumbnail
    if thumbnail:
        try:
            uri = urlsplit(thumbnail)
            host = uri.hostname or ""
            allowed = ("ytimg.com", "cdninstagram.com", "fbcdn.net", "tiktokcdn.com", "tiktokcdn-us.com", "tiktokv.com")
            if uri.scheme != "https" or uri.username or not any(host == domain or host.endswith("." + domain) for domain in allowed):
                thumbnail = None
        except ValueError:
            thumbnail = None
    with database() as db:
        db.execute('''INSERT INTO publications (url, platform, language, level, topics, thumbnail)
            VALUES (?, ?, ?, ?, '', ?) ON CONFLICT(url) DO NOTHING''',
            (item.url, item.platform, item.language, item.level, thumbnail))
    return {"ok": True}
