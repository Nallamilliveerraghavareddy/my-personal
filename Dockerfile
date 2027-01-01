FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY upstox_breakout_bot.py ai_market_alert_bot.py ./
RUN mkdir -p /app/state

ENV PYTHONUNBUFFERED=1
CMD ["python", "ai_market_alert_bot.py"]
