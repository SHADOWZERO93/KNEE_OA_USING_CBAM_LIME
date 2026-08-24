import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CLAHETransform:

    def __init__(self, clip_limit=0.01):
        self.clip_limit = clip_limit

    def __call__(self, img):
        from skimage import exposure
        from PIL import Image

        img_np = np.array(img).astype(np.float64) / 255.0

        if img_np.ndim == 2:
            img_eq = exposure.equalize_adapthist(img_np, clip_limit=self.clip_limit)
        elif np.allclose(img_np[..., 0], img_np[..., 1]) and np.allclose(img_np[..., 1], img_np[..., 2]):
            # Grayscale X-ray replicated into 3 identical RGB channels (the
            # common case here) -- compute CLAHE ONCE on one channel instead
            # of 3 redundant times on identical data, then replicate the
            # result. This alone cuts CLAHE's cost roughly 3x.
            single = exposure.equalize_adapthist(img_np[..., 0], clip_limit=self.clip_limit)
            img_eq = np.stack([single] * 3, axis=-1)
        else:
            # Genuinely different channels -- fall back to per-channel CLAHE
            img_eq = np.zeros_like(img_np)
            for c in range(img_np.shape[-1]):
                img_eq[..., c] = exposure.equalize_adapthist(
                    img_np[..., c], clip_limit=self.clip_limit
                )

        img_eq = np.clip(img_eq * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(img_eq)


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.mlp(self.avg_pool(x).view(b, c))
        max_out = self.mlp(self.max_pool(x).view(b, c))
        attn = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        return x * attn


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                               padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * attn


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction)
        self.spatial_attn = SpatialAttention()

    def forward(self, x):
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x


class InceptionBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        branch_ch = out_channels // 4

        self.branch1x1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, kernel_size=1),
            nn.BatchNorm2d(branch_ch), nn.ReLU(inplace=True)
        )
        self.branch3x3 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, kernel_size=1),
            nn.BatchNorm2d(branch_ch), nn.ReLU(inplace=True),
            nn.Conv2d(branch_ch, branch_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(branch_ch), nn.ReLU(inplace=True)
        )
        self.branch5x5 = nn.Sequential(
            nn.Conv2d(in_channels, branch_ch, kernel_size=1),
            nn.BatchNorm2d(branch_ch), nn.ReLU(inplace=True),
            nn.Conv2d(branch_ch, branch_ch, kernel_size=5, padding=2),
            nn.BatchNorm2d(branch_ch), nn.ReLU(inplace=True)
        )
        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, branch_ch, kernel_size=1),
            nn.BatchNorm2d(branch_ch), nn.ReLU(inplace=True)
        )

        total = branch_ch * 4
        self.adjust = nn.Conv2d(total, out_channels, kernel_size=1) if total != out_channels else nn.Identity()

    def forward(self, x):
        out = torch.cat([
            self.branch1x1(x),
            self.branch3x3(x),
            self.branch5x5(x),
            self.branch_pool(x)
        ], dim=1)
        return self.adjust(out)


class HybridResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=True, dropout=0.1):
        super().__init__()
        self.inception = InceptionBlock(in_channels, out_channels)
        self.cbam = CBAM(out_channels)
        self.dropout = nn.Dropout2d(dropout)

        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        ) if in_channels != out_channels else nn.Identity()

        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2) if downsample else nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.inception(x)
        out = self.cbam(out)
        out = self.dropout(out)
        out = self.relu(out + identity)
        return self.pool(out)


class HybridKneeOAModel(nn.Module):
    def __init__(self, num_classes=5, in_channels=3):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.stage1 = HybridResidualBlock(64, 128)
        self.stage2 = HybridResidualBlock(128, 256)
        self.stage3 = HybridResidualBlock(256, 384)
        self.stage4 = HybridResidualBlock(384, 512, downsample=False)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.global_pool(x)
        x = self.classifier(x)
        return x


class CBAMAttentionExtractor:
    """Works with any model that has CBAM modules ending in
    '...spatial_attn.sigmoid' -- e.g. HybridKneeOAModel's
    'stage1.cbam.spatial_attn.sigmoid' or ResNet50CBAM's
    'cbam1.spatial_attn.sigmoid'. The dict key used to store each map is
    the first dot-separated name segment (e.g. "stage1" or "cbam1")."""

    def __init__(self, model):
        self.maps = {}
        self.hooks = []
        for name, module in model.named_modules():
            if name.endswith("spatial_attn.sigmoid"):
                stage_name = name.split(".")[0]
                self.hooks.append(
                    module.register_forward_hook(self._make_hook(stage_name))
                )
        if not self.hooks:
            raise RuntimeError(
                "No '...spatial_attn.sigmoid' modules found -- check that "
                "your model actually contains CBAM blocks."
            )

    def _make_hook(self, stage_name):
        def hook(module, inp, out):
            self.maps[stage_name] = out.detach().cpu()
        return hook

    def remove(self):
        for h in self.hooks:
            h.remove()


def cbam_heatmap(attn_map, target_size):
    attn = F.interpolate(attn_map, size=target_size, mode="bilinear", align_corners=False)
    attn = attn.squeeze().numpy()
    attn = (attn - attn.min()) / (attn.max() - attn.min() + 1e-8)
    return attn


RESIZE_SIZE = 256
IMG_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

CLASS_NAMES = ["Grade 0 (Normal)", "Grade 1 (Doubtful)", "Grade 2 (Mild)",
               "Grade 3 (Moderate)", "Grade 4 (Severe)"]


def load_image(path, use_clahe=True):
    from skimage.io import imread
    from skimage.transform import resize
    from PIL import Image

    img = imread(path)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.shape[-1] == 4:
        img = img[..., :3]

    img = resize(img, (RESIZE_SIZE, RESIZE_SIZE), preserve_range=True, anti_aliasing=True)
    crop = (RESIZE_SIZE - IMG_SIZE) // 2
    img = img[crop:crop + IMG_SIZE, crop:crop + IMG_SIZE]
    img = img.astype(np.uint8)

    if use_clahe:
        # Must match training preprocessing exactly -- see CLAHETransform docstring
        img = np.array(CLAHETransform()(Image.fromarray(img)))

    return img


def preprocess(images_uint8, device):
    imgs = images_uint8.astype(np.float32) / 255.0
    imgs = (imgs - MEAN) / STD
    imgs = np.transpose(imgs, (0, 3, 1, 2))
    return torch.from_numpy(imgs).float().to(device)


def make_predict_fn(model, device):
    model.eval()

    def predict_fn(images_uint8):
        with torch.no_grad():
            batch = preprocess(images_uint8, device)
            logits = model(batch)
            probs = F.softmax(logits, dim=1)
        return probs.cpu().numpy()

    return predict_fn


def explain_with_lime(image_uint8, predict_fn, num_samples=1000, num_features=8):
    from lime import lime_image  # imported here so this file loads even without lime installed

    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        image_uint8,
        predict_fn,
        top_labels=5,
        hide_color=0,
        num_samples=num_samples,
    )
    label = explanation.top_labels[0]
    temp, mask = explanation.get_image_and_mask(
        label, positive_only=True, num_features=num_features, hide_rest=False
    )
    return explanation, label, temp, mask


def visualize(image_uint8, lime_temp, lime_mask, cbam_map, pred_label, probs, save_path=None):
    import matplotlib.pyplot as plt
    from skimage.segmentation import mark_boundaries

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

    axes[0].imshow(image_uint8)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(mark_boundaries(lime_temp / 255.0, lime_mask))
    class_name = CLASS_NAMES[pred_label] if pred_label < len(CLASS_NAMES) else str(pred_label)
    axes[1].set_title(f"LIME\npred: {class_name} ({probs[pred_label]:.1%})")
    axes[1].axis("off")

    axes[2].imshow(image_uint8)
    axes[2].imshow(cbam_map, cmap="jet", alpha=0.45)
    axes[2].set_title("CBAM spatial attention\n(stage4)")
    axes[2].axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved comparison figure to {save_path}")
    plt.show()


def run_explanation(image_path, checkpoint=None, num_classes=5, num_samples=1000,
                     attn_stage="stage4", save_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = HybridKneeOAModel(num_classes=num_classes)
    if checkpoint:
        state = torch.load(checkpoint, map_location=device)
        model.load_state_dict(state)
    else:
        print("Warning: no checkpoint given, using randomly initialized weights.")
    model.to(device)
    model.eval()

    img = load_image(image_path)

    extractor = CBAMAttentionExtractor(model)
    predict_fn = make_predict_fn(model, device)

    probs = predict_fn(np.expand_dims(img, axis=0))[0]
    attn_map = extractor.maps[attn_stage]
    cbam_map = cbam_heatmap(attn_map, target_size=(IMG_SIZE, IMG_SIZE))

    _, label, temp, mask = explain_with_lime(img, predict_fn, num_samples=num_samples)

    visualize(img, temp, mask, cbam_map, label, probs, save_path=save_path)

    extractor.remove()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=None, help="path to a knee X-ray image; omit to just sanity-check the architecture")
    parser.add_argument("--checkpoint", default=None, help="path to a .pt/.pth state_dict (optional)")
    parser.add_argument("--num_classes", type=int, default=5)
    parser.add_argument("--num_samples", type=int, default=1000, help="LIME perturbation samples")
    parser.add_argument("--attn_stage", default="stage4", choices=["stage1", "stage2", "stage3", "stage4"])
    parser.add_argument("--save", default=None, help="path to save the comparison figure")
    args = parser.parse_args()

    if args.image is None:

        model = HybridKneeOAModel(num_classes=5, in_channels=3)
        dummy = torch.randn(4, 3, 224, 224)
        out = model(dummy)
        print("Output shape:", out.shape)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"Total trainable parameters: {n_params:,}")
    else:
        run_explanation(
            image_path=args.image,
            checkpoint=args.checkpoint,
            num_classes=args.num_classes,
            num_samples=args.num_samples,
            attn_stage=args.attn_stage,
            save_path=args.save,
        )