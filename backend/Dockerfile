FROM python:3.11-slim

WORKDIR /app

COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY core/ ./core/
COPY backend/ ./backend/

ENV PYTHONPATH=/app
EXPOSE 7861

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7861"]
