from torch.utils.data import Dataset
import os
from PIL import Image, ImageFilter, ImageEnhance
from torchvision import transforms
import torch

# ImageNet statistics the VGG encoder was trained on.
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def normalize_imagenet(tensor):
    """Normalize a [0,1] RGB tensor with ImageNet mean/std for the VGG encoder."""
    device = tensor.device
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    return (tensor - mean) / std


def denormalize_imagenet(tensor):
    """Undo ImageNet normalization back to [0,1] range."""
    device = tensor.device
    mean = IMAGENET_MEAN.to(device)
    std = IMAGENET_STD.to(device)
    return tensor * std + mean


def sharpen_image(pil_image, amount=0.35, radius=2):
    """Very subtle unsharp-mask style sharpening to keep results clear."""
    if amount <= 0:
        return pil_image
    blurred = pil_image.filter(ImageFilter.GaussianBlur(radius=radius))
    # PIL's Image.blend does: (1 - alpha) * image + alpha * blurred,
    # so we blend with the *inverse* to emphasize edges.
    sharpened = Image.blend(blurred, pil_image, amount)
    # Mild contrast lift to recover punch lost by clamping.
    sharpened = ImageEnhance.Contrast(sharpened).enhance(1.05)
    return sharpened


class ImageFolderDataset(Dataset):
    def __init__(self, root, transform = None):
        super(ImageFolderDataset, self).__init__()
        self.root = root
        self.transform = transform
        self.files = list(os.listdir(root))
        self.files = [p for p in self.files if p.endswith(('.jpg', '.png', '.jpeg'))]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        image_path = os.path.join(self.root, self.files[idx])
        image = Image.open(image_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image


def get_transform(size, crop, final_size):
    transform_list = []
    if size > 0:
        transform_list.append(transforms.Resize(size))
    if crop:
        transform_list.append(transforms.RandomCrop(final_size))
    else:
        transform_list.append(transforms.Resize(final_size))

    transform_list.append(transforms.ToTensor())
    return transforms.Compose(transform_list)
        

def adaptive_instance_normalization(content_feat, style_feat):
    # [batch size, channels, h, w]
    size = content_feat.size()
    style_mean, style_std = calc_mean_std(style_feat)
    content_mean, content_std = calc_mean_std(content_feat)
    normalized_content_feat = (content_feat - content_mean.expand(size)) / content_std.expand(size)
    return normalized_content_feat * style_std.expand(size) + style_mean.expand(size)

def calc_mean_std(feat, eps=1e-5):
    # [batch size, channels, h, w]
    size = feat.size()
    assert (len(size) == 4)
    batch_size, channels = size[:2]
    feat_mean = feat.view(batch_size, channels, -1).mean(dim=2).view(batch_size, channels, 1, 1)
    feat_var = feat.view(batch_size, channels, -1).var(dim=2, unbiased=False) + eps
    feat_std = feat_var.sqrt().view(batch_size, channels, 1, 1)
    return feat_mean, feat_std