import os
import uuid
import torch
from flask import Flask, render_template, request, redirect, url_for, send_from_directory
from flask_wtf import FlaskForm
from flask_bootstrap import Bootstrap
from werkzeug.utils import secure_filename
from wtforms import FileField, SubmitField, FloatField, HiddenField, SelectField
from wtforms.validators import InputRequired
from PIL import Image
from torchvision import transforms
import io

# Import your existing AdaIN code
from utils.models import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization, calc_mean_std, sharpen_image


app = Flask(__name__)
app.config['SECRET_KEY'] = 'supersecretkey'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}
Bootstrap(app)

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

class UploadForm(FlaskForm):
    content = FileField('Content Image')
    style = FileField('Style Image')
    content_path = HiddenField()
    style_path = HiddenField()
    alpha = FloatField('Alpha', default=0.8)
    image_size = SelectField('Image Size', choices=[('512', '512'), ('768', '768'), ('1024', '1024')], default='512')
    submit = SubmitField('Transfer Style')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if device.type == 'cpu':
    torch.set_num_threads(os.cpu_count())

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MAX_IMAGE_SIZE = 1024   # largest allowed side for uploaded images

encoder = VGGEncoder(os.path.join(BASE_DIR, 'vgg_normalised.pth')).to(device)
decoder = Decoder().to(device)
decoder.load_state_dict(torch.load(os.path.join(BASE_DIR, 'experiment', 'final_exp', 'decoder_final.pth'),
                                   map_location=device))

encoder.eval()
decoder.eval()

# Cache for pre-computed style features: key -> style feature tensor
STYLE_FEATURE_CACHE = {}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def limit_image_size(image, max_size=MAX_IMAGE_SIZE):
    """Downscale an uploaded image so its longest side <= max_size."""
    w, h = image.size
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        new_size = (int(w * scale), int(h * scale))
        return image.resize(new_size, Image.LANCZOS)
    return image

def style_transform_tensor(image, size=512):
    # Resize keeping aspect ratio (shorter edge = size) so facial proportions
    # are not distorted. Input stays as raw [0,1] pixels to match how the
    # pre-trained decoder was trained (VGG sees raw pixels at training time).
    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor()
    ])
    return transform(image).unsqueeze(0).to(device)

def get_cached_style_features(style_key, style_image, encoder):
    """Return encoder features for a style image, caching them by key."""
    if style_key not in STYLE_FEATURE_CACHE:
        style_tensor = style_transform_tensor(style_image, 512)
        with torch.inference_mode():
            STYLE_FEATURE_CACHE[style_key] = encoder(style_tensor, is_test=True)
    return STYLE_FEATURE_CACHE[style_key]

def style_transfer(content_image, style_image, encoder, decoder, alpha, device,
                   cached_style_feats=None, image_size=512):
    content_tensor = style_transform_tensor(content_image, image_size)

    # Use cached style features when available (preset / reused styles).
    if cached_style_feats is not None:
        style_feats = cached_style_feats.to(device)
    else:
        style_tensor = style_transform_tensor(style_image, image_size)
        with torch.inference_mode():
            style_feats = encoder(style_tensor, is_test=True)

    # Run in float32 inference mode. FP16 autocast loses precision on fine
    # details (eyes, mouth, facial edges) and makes the output look soft.
    with torch.inference_mode():
        content_feats = encoder(content_tensor, is_test=True)

        stylized_feats = adaptive_instance_normalization(content_feats, style_feats)

        stylized_feats = alpha * stylized_feats + (1 - alpha) * content_feats

        stylized_image = decoder(stylized_feats)

        # The decoder outputs raw [0,1] pixels directly (matching how it was
        # trained). Clamp to valid range; no extra denormalization is needed.
        stylized_image = stylized_image.clamp(0, 1)

    return stylized_image


def save_image(image, path, sharpen=True):
    image = image.cpu().clone()
    image = image.squeeze(0)
    image = image.clamp(0, 1)
    image = transforms.ToPILImage()(image)
    if sharpen:
        # Subtle unsharp-mask style sharpening keeps faces and edges clear.
        image = sharpen_image(image, amount=0.35, radius=2)
    image.save(path)



@app.route('/', methods=['GET', 'POST'])
def index():
    form = UploadForm()
    result_image = None
    content_filename = None
    style_filename = None
    error = None

    if form.validate_on_submit():
        if form.content.data and form.content.data.filename:
            if allowed_file(form.content.data.filename):
                content_filename = secure_filename(form.content.data.filename)
                form.content.data.save(os.path.join(app.config['UPLOAD_FOLDER'], content_filename))
                form.content_path.data = content_filename
        else:
            content_filename = form.content_path.data

        if form.style.data and form.style.data.filename:
            if allowed_file(form.style.data.filename):
                style_filename = secure_filename(form.style.data.filename)
                form.style.data.save(os.path.join(app.config['UPLOAD_FOLDER'], style_filename))
                form.style_path.data = style_filename
        else:
            style_filename = form.style_path.data

        if content_filename and style_filename:
            content_path = os.path.join(app.config['UPLOAD_FOLDER'], content_filename)
            style_path = os.path.join(app.config['UPLOAD_FOLDER'], style_filename)
            
            try:
                content_image = Image.open(content_path).convert('RGB')
                style_image = Image.open(style_path).convert('RGB')

                # Cap the longest side so very large uploads don't OOM or crawl.
                content_image = limit_image_size(content_image, MAX_IMAGE_SIZE)
                style_image = limit_image_size(style_image, MAX_IMAGE_SIZE)

                alpha = float(form.alpha.data)
                image_size = int(form.image_size.data)

                # Use cached style features when the same style is reused.
                cached_style_feats = get_cached_style_features(style_filename, style_image, encoder)

                stylized_image = style_transfer(content_image, style_image, encoder, decoder,
                                                alpha, device, cached_style_feats=cached_style_feats,
                                                image_size=image_size)

                result_filename = 'stylized_' + uuid.uuid4().hex[:8] + '_' + content_filename
                result_path = os.path.join(app.config['UPLOAD_FOLDER'], result_filename)
                save_image(stylized_image, result_path)
                
                result_image = result_filename
            except Exception as e:
                error = str(e)
    else:
        if not content_filename:
            error = 'Please upload content image'
        if not style_filename:
            error = 'Please upload style image'

    return render_template('index.html', form=form, result_image=result_image, content_image=content_filename,
                           style_image=style_filename, error=error)


@app.route('/uploads/<filename>')
def send_image(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/examples/<path:filename>')
def send_example(filename):
    return send_from_directory('examples', filename)


if __name__ == '__main__':
    from werkzeug.serving import run_simple
    port = int(os.environ.get('PORT', 7860))
    run_simple('0.0.0.0', port, app, use_reloader=False, use_debugger=True)






