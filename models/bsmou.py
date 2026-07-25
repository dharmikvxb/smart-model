import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
MODEL_NAME = "bsmou"
CHARSET = "0123456789"
NUM_CLASSES = len(CHARSET)  # 10
SEQ_LEN = 25
IMG_SIZE = (48, 100)  # (Height, Width)
NUM_DIGITS = 5
BLANK_IDX = NUM_CLASSES  # Index 10 is reserved for CTC blank token
_MEAN = [0.5, 0.5, 0.5]
_STD = [0.5, 0.5, 0.5]
CHAR2IDX = {char: idx for idx, char in enumerate(CHARSET)}
IDX2CHAR = {idx: char for idx, char in enumerate(CHARSET)}

# =============================================================================
# DEDICATED IMAGE PREPROCESSING
# =============================================================================
def preprocess_image(img: Image.Image) -> Image.Image:
    """Dedicated raw PIL image preprocessing function executed prior to transforms/embeddings.

    Can be customized for specific models (e.g. grayscaling, thresholding, noise removal).
    """
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img



def get_transforms():
    """Returns PyTorch torchvision transformations for train and evaluation/inference."""
    train_tf = transforms.Compose([
            transforms.Resize(IMG_SIZE),
            transforms.RandomAffine(degrees=6, translate=(0.03, 0.03), shear=6),
            transforms.ColorJitter(brightness=0.25, contrast=0.25),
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
    """Validates if a given label string meets the specific criteria for this model."""
    valid_chars = [c for c in label_str if c in CHAR2IDX]
    return len(valid_chars) == NUM_DIGITS



def encode_label(label_str: str) -> torch.Tensor:
    """Converts a raw string label into a LongTensor of class indices."""
    valid_chars = [c for c in label_str if c in CHAR2IDX][:NUM_DIGITS]
    indices = [CHAR2IDX[c] for c in valid_chars]
    return torch.tensor(indices, dtype=torch.long)



# =============================================================================
# CTC DECODING LOGIC
# =============================================================================
def decode_batch(log_probs: torch.Tensor) -> list:
    """Decodes batch log_probs (B, SEQ_LEN, NUM_CLASSES + 1) into predicted text strings."""
    pred_indices = torch.argmax(log_probs, dim=2)  # (B, SEQ_LEN)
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

        def block(in_c, out_c, pool=True, p_drop=0.1):
            layers = [
                    nn.Conv2d(in_c, out_c, 3, padding=1),
                    nn.BatchNorm2d(out_c),
                    nn.ReLU(inplace=True),
                    ]
            if pool:
                layers.append(nn.MaxPool2d(2))
            layers.append(nn.Dropout2d(p_drop))
            return nn.Sequential(*layers)

        self.conv = nn.Sequential(
                block(3, 32),
                block(32, 64),
                block(64, 128, pool=False),
                block(128, 256, pool=False),
                )
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, seq_len))
        self.lstm = nn.LSTM(256, 128, num_layers=2, bidirectional=True, batch_first=True, dropout=0.3)
        self.classifier = nn.Linear(256, num_classes + 1)

    def forward(self, x):
        x = self.conv(x)
        x = self.adaptive_pool(x).squeeze(2).permute(0, 2, 1)
        x, _ = self.lstm(x)
        return torch.log_softmax(self.classifier(x), dim=2)



def build_network() -> nn.Module:
    """Factory function to instantiate the network."""
    return CaptchaCRNN()