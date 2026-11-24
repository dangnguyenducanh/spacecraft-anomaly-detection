# Training image: dependencies only. Code, data/ and runs/ are bind-mounted from the repo (see compose.yaml).
FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt  # image python is PEP 668-managed; fine in a container
# run as the host user: HOME and caches must be writable, caches live in the mounted data/ dir
ENV PYTHONUNBUFFERED=1 HOME=/tmp MPLCONFIGDIR=/tmp HF_HOME=/app/data/hf_home TORCH_HOME=/app/data/torch_home OMP_NUM_THREADS=4
