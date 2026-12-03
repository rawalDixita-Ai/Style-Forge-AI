FROM python:3.9-slim

WORKDIR /app

# System dependencies for PIL/Pillow and OpenCV-like image ops
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Application code
COPY NST_Code /app/NST_Code
COPY .gitignore .
COPY Procfile.txt .

# NOTE: Model weights (.pth) are gitignored due to size.
# After creating the Space, upload these two files via the HF web UI:
#   NST_Code/vgg_normalised.pth
#   NST_Code/experiment/final_exp/decoder_final.pth
# Without them the app will fail to start.

# Ensure uploads directory exists
RUN mkdir -p /app/NST_Code/static/uploads

# Hugging Face Spaces exposes port 7860
EXPOSE 7860
ENV PORT=7860

# Run the Flask app with gunicorn
CMD ["gunicorn", "--bind", "0.0.0.0:7860", "NST_Code.app:app"]