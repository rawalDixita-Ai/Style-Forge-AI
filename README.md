# AdaIN Neural Style Transfer

AdaIN (Adaptive Instance Normalization) Neural Style Transfer web app built with **Flask**, **PyTorch**, and a trained VGG encoder + decoder. Transfer artistic style from any image to your photos with adjustable strength, resolution, and presets.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.1.2-green.svg)](https://flask.palletsprojects.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2-orange.svg)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 🎨 Features

- **Style transfer** from any content + style image pair
- **Optimized for faces** — bilinear upsampling, float32 inference, aspect-ratio-preserving resize
- **Adjustable style strength** (alpha slider 0.0–1.0)
- **Output resolution presets** — 512, 768, 1024
- **Style presets** — Portrait, Balanced, Artistic
- **Flask + Bootstrap 5** UI with dark theme
- **Cached style features** for faster repeated transfers
- Docker-ready for **Hugging Face Spaces**

## 📦 Installation

### Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ai-nst-project.git
cd ai-nst-project
```

### Set up environment

```bash
# Create virtual environment
python -m venv venv

# Activate (Linux/macOS)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy environment example
cp .env.example .env
# Edit .env with your own SECRET_KEY
```

### Download model weights

The trained model weights are **not included** in the repository due to size. You need to place them manually:

| File | Destination | Source |
|------|-------------|--------|
| `vgg_normalised.pth` | `NST_Code/vgg_normalised.pth` | Pretrained VGG encoder |
| `decoder_final.pth` | `NST_Code/experiment/final_exp/decoder_final.pth` | Trained AdaIN decoder |
.

## 🚀 Usage

### Run locally

```bash
cd NST_Code
python app.py
```

Open your browser at `http://localhost:7860` (or the port set in `.env`).


## 🔧 Environment Variables

Copy `.env.example` to `.env` and adjust:

| Variable | Description | Default |
|----------|-------------|---------|

## 📁 Project Structure

```
ai-nst-project/
├── .env.example              # Example environment variables
├ .gitignore                  # Git ignore rules
├── Dockerfile                # HF Spaces Docker build
├── Procfile.txt              # Procfile for deployment
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── code.ipynb                # Training/experiment notebook
├── NST_Code/
│   ├── app.py                # Flask app (entry point)
│   ├── train.py              # Decoder training script
│   ├── vgg_normalised.pth    # Pretrained VGG (not in git — download separately)
│   ├── experiment/
│   │   └── final_exp/
│   │       └── decoder_final.pth  # Trained decoder (not in git — download separately)
│   ├── utils/
│   │   ├── models.py         # VGGEncoder + Decoder architectures
│   │   └── utils.py          # AdaIN, mean/std, sharpening, dataset
│   ├── templates/
│   │   └── index.html        # UI with alpha slider, resolution, presets
│   ├── static/
│   │   ├── uploads/          # User uploads + results (gitignored)
│   │   └── examples/         # Example images
│   ├── content_data/         # Content training images (gitignored)
│   └── style_data/           # Style training images (gitignored)
└── Demo_IO_Images/           # Demo input/output samples
```

## 🛠️ Training (Optional)

To train or fine-tune the decoder:

```bash
cd NST_Code
python train.py \
  --content_dir ./content_data \
  --style_dir ./style_data \
  --vgg ./vgg_normalised.pth \
  --experiment final_exp \
  --epochs 1 \
  --batch_size 4 \
  --lr 1e-4
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add feature'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [AdaIN: Arbitrary Style Transfer in Real-time](https://arxiv.org/abs/1703.06868) — Xun Huang & Serge Belongie
- PyTorch, Flask, Bootstrap 5