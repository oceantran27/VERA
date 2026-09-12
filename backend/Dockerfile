FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch first (reduces download from ~2.5GB to ~150MB)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Copy riêng requirements để tận dụng Docker cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy toàn bộ source code sau khi đã cài dependencies
COPY . .

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]