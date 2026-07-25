import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

# =============================================================================
# MODEL CONFIGURATION & CHARSET (6 Characters, Uppercase + Digits)
# =============================================================================
MODEL_NAME = "itat"
CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
NUM_CLASSES = len(CHARSET)  # 36
SEQ_LEN = 48                # Higher sequence length suited for 6 chars
IMG_SIZE = (48, 150)        # Wider image dimensions for 6 chars (Height, Width)
NUM_DIGITS = 6
BLANK_IDX = NUM_CLASSES     # Index 36 reserved for CTC blank token
_MEAN = [0.5, 0.5, 0.5]
_STD = [0.5, 0.5, 0.5]

CHAR2IDX = {char: idx for idx, char in enumerate(CHARSET)}
IDX2CHAR = {idx: char for idx, char in enumerate(CHARSET)}


# =============================================================================
# OPENCV BLUE OVERLAY REMOVAL PREPROCESSOR
# =============================================================================
# def remove_blue_overlay(
#     img: np.ndarray,
#     scale=6,
#     radius=3,
#     gamma=1.8,
#     black_threshold=150,
#     near_white_threshold=235,
#     min_component_area=20,
#     output_scale=3,
# ) -> np.ndarray:
#     """Remove blue overlay lines while preserving black text (BGR Input -> Gray Output)."""
#
#     # Upscale
#     img_up = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
#
#     # Blue detection
#     hsv = cv2.cvtColor(img_up, cv2.COLOR_BGR2HSV)
#     lower_blue = np.array([80, 20, 20])
#     upper_blue = np.array([140, 255, 255])
#     blue_mask = cv2.inRange(hsv, lower_blue, upper_blue) > 0
#
#     # Gamma enhancement
#     gray = cv2.cvtColor(img_up, cv2.COLOR_BGR2GRAY).astype(np.float32)
#     norm = np.clip(gray / 255.0, 0, 1)
#     darkened = np.power(norm, gamma) * 255.0
#     darkened = darkened.astype(np.uint8)
#     darkened[gray > near_white_threshold] = 255
#     black_mask = darkened < black_threshold
#
#     # Helper kernel
#     def half_line_kernel(dx, dy, rad):
#         size = rad * 2 + 1
#         k = np.zeros((size, size), np.uint8)
#         cx = cy = rad
#         for i in range(1, rad + 1):
#             x = cx + dx * i
#             y = cy + dy * i
#             if 0 <= x < size and 0 <= y < size:
#                 k[y, x] = 1
#         return k
#
#     # Opposite-side continuity
#     directions = [(1, 0), (0, 1), (1, 1), (1, -1)]
#     black_u8 = black_mask.astype(np.uint8)
#     trailing = np.zeros_like(black_mask, dtype=bool)
#
#     for dx, dy in directions:
#         k1 = half_line_kernel(dx, dy, radius)
#         k2 = half_line_kernel(-dx, -dy, radius)
#         side1 = cv2.dilate(black_u8, k1) > 0
#         side2 = cv2.dilate(black_u8, k2) > 0
#         trailing |= side1 & side2
#
#     # Recover blue text & result black
#     restore_blue = blue_mask & trailing
#     result_black = (black_mask & (~blue_mask)) | restore_blue
#
#     # Binary image
#     bw = np.full(gray.shape, 255, np.uint8)
#     bw[result_black] = 0
#
#     # Close small gaps
#     kernel = np.ones((3, 3), np.uint8)
#     bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kernel, iterations=1)
#
#     # Remove tiny noise
#     inv = cv2.bitwise_not(bw)
#     n, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
#     clean = np.full_like(inv, 255)
#
#     for i in range(1, n):
#         if stats[i, cv2.CC_STAT_AREA] >= min_component_area:
#             clean[labels == i] = 0
#
#     # Resize back
#     final = cv2.resize(
#         clean,
#         (img.shape[1] * output_scale, img.shape[0] * output_scale),
#         interpolation=cv2.INTER_AREA,
#     )
#     # _, final = cv2.threshold(final, 127, 255, cv2.THRESH_BINARY)
#     return final
#
#
# def preprocess_image(pil_img: Image.Image) -> Image.Image:
#     """Converts PIL Image -> OpenCV BGR -> Processed BW -> 3-channel PIL Image."""
#     # Convert PIL to BGR OpenCV ndarray
#     img_np = np.array(pil_img.convert("RGB"))[:, :, ::-1]
#
#     # Process image using OpenCV overlay remover
#     bw_processed = remove_blue_overlay(img_np)
#
#     # Convert 1-channel binary array back to 3-channel RGB PIL Image
#     rgb_processed = cv2.cvtColor(bw_processed, cv2.COLOR_GRAY2RGB)
#     return Image.fromarray(rgb_processed)

# def preprocess_image(img: Image.Image) -> Image.Image:
#     """Placeholder function for image preprocessing.
#     Currently passes images through as-is (ensuring RGB mode).
#     """
#     if img.mode != "RGB":
#         img = img.convert("RGB")
#     return img



#
# def get_transforms():
#     """Torchvision transformations for train and evaluation."""
#     train_tf = transforms.Compose([
#         transforms.Resize(IMG_SIZE),
#         transforms.RandomAffine(degrees=5, translate=(0.02, 0.02), shear=5),
#         transforms.ToTensor(),
#         transforms.Normalize(_MEAN, _STD),
#     ])
#     eval_tf = transforms.Compose([
#         transforms.Resize(IMG_SIZE),
#         transforms.ToTensor(),
#         transforms.Normalize(_MEAN, _STD),
#     ])
#     return train_tf, eval_tf
#
def remove_blue_overlay(img: np.ndarray, scale=4) -> np.ndarray:
    """Inpaint-based overlay removal — preserves stroke continuity instead of
    hard-classifying pixels as blue/black and deleting them."""
    img_up = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    hsv = cv2.cvtColor(img_up, cv2.COLOR_BGR2HSV)
    lower_blue = np.array([85, 25, 25])
    upper_blue = np.array([135, 255, 255])
    blue_mask = cv2.inRange(hsv, lower_blue, upper_blue)
    blue_mask = cv2.dilate(blue_mask, np.ones((3, 3), np.uint8), iterations=1)

    # Reconstruct pixels under the overlay from surrounding content —
    # continues black strokes through the line instead of guessing via a
    # dilate-and-hope reconnection heuristic.
    inpainted = cv2.inpaint(img_up, blue_mask, 3, cv2.INPAINT_TELEA)

    gray = cv2.cvtColor(inpainted, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.bilateralFilter(gray, d=5, sigmaColor=50, sigmaSpace=50)

    out = cv2.resize(gray, (img.shape[1] * 2, img.shape[0] * 2), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def preprocess_image(pil_img: Image.Image) -> Image.Image:
    img_np = np.array(pil_img.convert("RGB"))[:, :, ::-1]
    processed = remove_blue_overlay(img_np)
    rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), shear=10), # Increased intensity
        transforms.ColorJitter(brightness=0.2, contrast=0.2), # Handle color artifacts
        transforms.ToTensor(),
        transforms.Normalize(_MEAN, _STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(_MEAN, _STD),
    ])
    return train_tf, eval_tf





# =============================================================================
# LABEL VALIDATION & ENCODING
# =============================================================================
def validate_label(label_str: str) -> bool:
    """Validates if label is exactly 6 uppercase alphanumeric characters."""
    label_upper = label_str.upper()
    valid_chars = [c for c in label_upper if c in CHAR2IDX]
    return len(valid_chars) == NUM_DIGITS


def encode_label(label_str: str) -> torch.Tensor:
    """Converts a raw string label into a LongTensor of class indices."""
    label_upper = label_str.upper()
    valid_chars = [c for c in label_upper if c in CHAR2IDX][:NUM_DIGITS]
    indices = [CHAR2IDX[c] for c in valid_chars]
    return torch.tensor(indices, dtype=torch.long)


# =============================================================================
# CTC DECODING LOGIC
# =============================================================================
def decode_batch(log_probs: torch.Tensor) -> list:
    """Decodes batch log_probs (B, SEQ_LEN, NUM_CLASSES + 1) into predicted text strings."""
    pred_indices = torch.argmax(log_probs, dim=2)
    results = []
    for row in pred_indices.tolist():
        collapsed = []
        prev = None
        for idx in row:
            if idx != prev and idx != BLANK_IDX:
                collapsed.append(IDX2CHAR.get(idx, ""))
            prev = idx
        results.append("".join(collapsed))
    return results


def decode_single(log_probs: torch.Tensor) -> str:
    """Single sample variant (1, SEQ_LEN, C) used during inference."""
    pred_indices = torch.argmax(log_probs, dim=2)[0].tolist()
    result, prev = [], None
    for idx in pred_indices:
        if idx != prev and idx != BLANK_IDX:
            result.append(IDX2CHAR.get(idx, ""))
        prev = idx
    return "".join(result)


# =============================================================================
# NEURAL NETWORK ARCHITECTURE
# =============================================================================
class CaptchaCRNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, seq_len=SEQ_LEN):
        super().__init__()

        def block(in_c, out_c, pool=True):
            layers = [
                    nn.Conv2d(in_c, out_c, 3, padding=1),
                    nn.BatchNorm2d(out_c),
                    nn.ReLU(inplace=True),
                    ]
            if pool:
                # Vertical pooling 2, Horizontal pooling 2
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            return nn.Sequential(*layers)

        self.conv = nn.Sequential(
                block(3, 64),  # Out: 21 x 75
                block(64, 128),  # Out: 10 x 37
                block(128, 256, pool=False),
                block(256, 512, pool=False),
                )

        # Adjust pooling to match your new width needs
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, seq_len))

        # Increase LSTM capacity for 6-character overlapping context
        self.lstm = nn.LSTM(512, 256, num_layers=2, bidirectional=True, batch_first=True, dropout=0.3)
        self.classifier = nn.Linear(512, num_classes + 1)

    def forward(self, x):
        x = self.conv(x)
        x = self.adaptive_pool(x).squeeze(2).permute(0, 2, 1)
        x, _ = self.lstm(x)
        return torch.log_softmax(self.classifier(x), dim=2)


def build_network() -> nn.Module:
    """Factory function to instantiate the network."""
    return CaptchaCRNN()