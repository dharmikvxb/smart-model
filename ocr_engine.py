import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
# --- internal config (not exposed) ---
_NUM_CLASSES = 10
_SEQ_LEN = 25
_IMG_SIZE = (48, 100)
_BLANK_IDX = _NUM_CLASSES
_MEAN = [0.5, 0.5, 0.5]
_STD = [0.5, 0.5, 0.5]

_MODEL_PATH = os.path.join(os.path.dirname(__file__), "bsmou.pth")
class _CaptchaCRNN(nn.Module):
    def __init__(self, num_classes=_NUM_CLASSES, seq_len=_SEQ_LEN):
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
        self.lstm = nn.LSTM(256, 128, num_layers=2, bidirectional=True,
                             batch_first=True, dropout=0.3)
        self.classifier = nn.Linear(256, num_classes + 1)

    def forward(self, x):
        x = self.conv(x)
        x = self.adaptive_pool(x).squeeze(2).permute(0, 2, 1)
        x, _ = self.lstm(x)
        return torch.log_softmax(self.classifier(x), dim=2)


def _ctc_greedy_decode(log_probs):
    pred_indices = torch.argmax(log_probs, dim=2)[0].tolist()
    result, prev = [], None
    for idx in pred_indices:
        if idx != prev and idx != _BLANK_IDX:
            result.append(str(idx))
        prev = idx
    return "".join(result)


class _Engine:
    """Loads the model once and exposes a single predict() call."""

    def __init__(self, model_path=_MODEL_PATH):
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._net = _CaptchaCRNN().to(self._device)
        if os.path.exists(model_path):
            self._net.load_state_dict(torch.load(model_path, map_location=self._device))
        else:
            raise FileNotFoundError(f"Model weights not found at {model_path}")
        self._net.eval()
        self._transform = transforms.Compose([
            transforms.Resize(_IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(_MEAN, _STD),
        ])

    def predict(self, image_path):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        #read byte data and convert it in rgb array channels .... X * Y  and three RGB channels
        img = Image.open(image_path).convert("RGB")
        tensor = self._transform(img).unsqueeze(0).to(self._device)
        with torch.no_grad():
            log_probs = self._net(tensor)
        return _ctc_greedy_decode(log_probs)


# Singleton — loaded once per process, shared by every predict() call.
_engine = None
def _get_engine():
    global _engine
    if _engine is None:
        _engine = _Engine()
    return _engine

def predict(image_path: str) -> str:
    """Run inference on a single image and return the predicted digit string."""
    return _get_engine().predict(image_path)