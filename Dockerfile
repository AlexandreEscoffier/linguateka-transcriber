FROM python:3.12-slim-bookworm
COPY --from=denoland/deno:bin-2.9.8 /deno /usr/local/bin/deno

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && deno --version && python -c "from importlib.metadata import version; print('yt-dlp-ejs', version('yt-dlp-ejs'))"

COPY app.py lesson_vocabulary.py yt_dlp_journal.py home_relay.py community.py start.sh ./
CMD ["sh", "/app/start.sh"]
