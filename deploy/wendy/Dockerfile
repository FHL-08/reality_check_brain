# WendyOS edge container for UR12e + Robotiq 2F-140 + OAK-D Lite + Wrist Camera
# running the 3-loop SymSkill + VPP-VC AutonomousPipeline.
# Supports both amd64 (x86_64 workstation) and arm64 (NVIDIA Jetson Orin).
# Build from repository root:
#   docker build -f deploy/wendy/Dockerfile --build-arg HARDWARE_EXTRAS=1 -t reality-check-brain-ur12e .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    HARDWARE_MODE=mock \
    CONTROL_HZ=240 \
    PERCEPTION_HZ=25 \
    APRILTAGS_ALLOWED=0 \
    HTTP_PORT=8080 \
    TELEMETRY_DIR=/data/telemetry

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libusb-1.0-0 \
    v4l-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY deploy/wendy/requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

# Optional physical hardware drivers (enabled via --build-arg HARDWARE_EXTRAS=1)
ARG HARDWARE_EXTRAS=0
RUN if [ "$HARDWARE_EXTRAS" = "1" ]; then \
        pip install ur-rtde depthai pymodbus onnxruntime || true; \
    fi

COPY brain /app/brain
COPY sim/config.py /app/sim/config.py
COPY sim/__init__.py /app/sim/__init__.py
COPY assets/models /app/assets/models
COPY deploy /app/deploy

RUN mkdir -p /data/telemetry /data/goal_images

EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2)" || exit 1

CMD ["python3", "-m", "deploy.wendy.runner"]
