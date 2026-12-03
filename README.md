# ai-nst-project

AdaIN (Adaptive Instance Normalization) Neural Style Transfer web app built with Flask, PyTorch, and a trained VGG encoder + decoder.

## 🎨 Features
- Style transfer from any content + style image
- Tuned for clearer facial results (bilinear upsampling, float32 inference, aspect-ratio-preserving resize)
- Adjustable style strength (alpha), output resolution, and presets (Portrait / Balanced / Artistic)
- Flask + Bootstrap UI

## 🚀 Deploy on Hugging Face Spaces (Docker)

1. Create a new **Docker Space** at https://huggingface.co/spaces/new
2. Select **Docker** as the SDK
3. Push this repository to your Space:
   ```bash
   git remote add origin https://huggingface.co/spaces/YOUR_USERNAME/YOUR_SPACE_NAME
   git push -u origin main
   ```
4. **Upload model weights** (required — excluded from git due to size):
   - `NST_Code/vgg_normalised.pth`
   - `NST_Code/experiment/final_exp/decoder_final.pth`
   Use the Space's "Add files" → "Upload" option in the HF web UI.
5. The Space will build and run automatically on port 7860.

## 🖥️ Run locally

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Place model weights in:
#   NST_Code/vgg_normalised.pth
#   NST_Code/experiment/final_exp/decoder_final.pth

# Run
cd NST_Code
python app.py
```

## 📁 Project structure
```
NST_Code/
  app.py              # Flask app (entry point)
  utils/
    models.py         # VGGEncoder + Decoder
    utils.py          # AdaIN, sharpening helpers
  templates/
    index.html        # UI with alpha slider, resolution, presets
  experiment/
    final_exp/
      decoder_final.pth   # Trained decoder (upload to HF manually)
  vgg_normalised.pth          # Pretrained VGG (upload to HF manually)
requirements.txt
Dockerfile            # HF Spaces Docker build
```