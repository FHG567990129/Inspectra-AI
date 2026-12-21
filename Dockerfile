
FROM python:3.12-slim


WORKDIR /app


ENV PYTHONDONTWRITEBYTECODE=1


ENV PYTHONUNBUFFERED=1


RUN pip install --no-cache-dir torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu


COPY requirements.txt .


RUN pip install --no-cache-dir -r requirements.txt


COPY app/ ./app/


COPY artifacts/ ./artifacts/


EXPOSE 8000


CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]


