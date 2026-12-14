FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_AGENT_URL=/agent \
    FLASK_DASHBOARD_URL=/ \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    HOME=/home/user \
    TORCH_HOME=/home/user/.cache/torch \
    PATH="/home/user/.local/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    nginx \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /app

COPY --chown=user:user requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user:user . /app

RUN mkdir -p /app/static/uploads /home/user/.cache/torch /var/log/nginx /var/lib/nginx && \
    chown -R user:user /app /home/user /var/log/nginx /var/lib/nginx && \
    sed -i 's/\r$//' /app/start.sh /app/nginx.conf && \
    chmod +x /app/start.sh

USER user

# Pre-download torchvision weights so first inference is instant
RUN python -c "from torchvision import models; \
    models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT); \
    models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT); \
    models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)"

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:7860/health || exit 1

CMD ["/app/start.sh"]
