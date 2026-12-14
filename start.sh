#!/bin/bash
set -euo pipefail

mkdir -p /tmp/nginx_client_body /tmp/nginx_proxy /tmp/nginx_fastcgi /tmp/nginx_uwsgi /tmp/nginx_scgi
mkdir -p /app/static/uploads

cleanup() {
  kill "${FLASK_PID:-}" "${STREAMLIT_PID:-}" "${NGINX_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT TERM INT

# Start Flask Cyber Forensic Dashboard on internal port 5000
gunicorn --bind 127.0.0.1:5000 --workers 1 --threads 4 --timeout 120 flask_app:app &
FLASK_PID=$!

# Start Streamlit Multi-Agent Forensic Agent on internal port 8501 under /agent
streamlit run app.py \
  --server.port=8501 \
  --server.address=127.0.0.1 \
  --server.baseUrlPath=/agent \
  --server.headless=true \
  --server.enableCORS=false \
  --server.enableXsrfProtection=false \
  --browser.gatherUsageStats=false &
STREAMLIT_PID=$!

# Wait for Flask backend readiness before accepting proxy traffic
for _ in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:5000/health >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

# Start Nginx reverse proxy on Hugging Face Spaces port 7860
nginx -c /app/nginx.conf -g "daemon off;" &
NGINX_PID=$!

wait -n "$FLASK_PID" "$STREAMLIT_PID" "$NGINX_PID"
