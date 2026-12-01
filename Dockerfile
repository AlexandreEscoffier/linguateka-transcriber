FROM python:3.12-slim-bookworm
COPY --from=denoland/deno:bin-2.9.8 /deno /usr/local/bin/deno

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && deno --version && python -c "from importlib.metadata import version; print('yt-dlp-ejs', version('yt-dlp-ejs'))"

COPY app.py lesson_vocabulary.py yt_dlp_journal.py ./
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port \"${PORT:-8000}\""]
