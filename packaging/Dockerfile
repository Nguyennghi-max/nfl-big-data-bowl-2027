FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r /app/requirements.txt

COPY main.py /app/main.py
COPY src /app/src
COPY data /app/data
COPY packaging/verify_env.py /app/packaging/verify_env.py

RUN mkdir -p /app/artifacts/models /app/artifacts/figures /app/artifacts/reports

ENTRYPOINT ["python", "main.py"]
