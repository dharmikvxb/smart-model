import difflib
import importlib
import os
import shutil
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split

# =============================================================================
# GLOBAL CONFIG & DYNAMIC MODEL SPECIFICATION LOADING
# =============================================================================
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = r"C:\Users\dharmik.vadher\OneDrive\Desktop\Captcha_Model"
MAIN_DATASET_DIR = os.path.join(BASE_DIR, "datasets")
DEFAULT_MODEL_NAME = "bsmou"
BATCH_SIZE = 16
MAX_EPOCHS = 150
PATIENCE = 20
LR = 1e-3
VAL_FRACTION = 0.15
MIN_IMAGES_FOR_VAL = 20
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Active Context Variables

DATASET_DIR = None   # still used by train_model(), keep this one
_engines = {}
_model_specs = {}
_engines_lock = __import__("threading").Lock()



def load_model_spec(model_name: str):
    """Dynamically loads the dedicated model module from models/<model_name>.py"""
    try:
        module = importlib.import_module(f"models.{model_name}")
        return module
    except ImportError as e:
        raise ImportError(
                f"Failed to load model specification module 'models/{model_name}.py'.\n"
                f"Ensure the file exists in the 'models' directory.\nError: {e}"
                )



def configure_model(model_name=None):
    global CURRENT_MODEL_NAME, _MODEL_PATH, DATASET_DIR, MODEL_SPEC

    if not model_name:
        model_name = DEFAULT_MODEL_NAME.replace(".pth", "")

    CURRENT_MODEL_NAME = model_name
    _MODEL_PATH = os.path.join(BASE_DIR, f"{model_name}.pth")
    DATASET_DIR = os.path.join(MAIN_DATASET_DIR, f"{model_name}_dataset")

    # Load model-specific parameters and code
    MODEL_SPEC = load_model_spec(model_name)

    return _MODEL_PATH, DATASET_DIR



configure_model()



def char_similarity(pred, true):
    return difflib.SequenceMatcher(None, pred, true).ratio()



# =============================================================================
# DATASET
# =============================================================================
class CaptchaDataset(Dataset):
    def __init__(self, img_dir, files, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.files = []
        for f in files:
            stem = os.path.splitext(f)[0]
            if MODEL_SPEC.validate_label(stem):
                self.files.append(f)
            else:
                print(f"Warning: skipping '{f}' (does not satisfy label criteria for '{CURRENT_MODEL_NAME}').")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        stem = os.path.splitext(fname)[0]
        label_tensor = MODEL_SPEC.encode_label(stem)

        raw_img = Image.open(os.path.join(self.img_dir, fname))
        img = MODEL_SPEC.preprocess_image(raw_img)

        if self.transform:
            img = self.transform(img)

        return img, label_tensor



# =============================================================================
# INFERENCE ENGINE (Singleton)
# =============================================================================
class _Engine:
    def __init__(self, model_path, spec):
        self._spec = spec
        self._device = DEVICE
        self._net = spec.build_network().to(self._device)

        if os.path.exists(model_path):
            self._net.load_state_dict(torch.load(model_path, map_location=self._device))
        else:
            raise FileNotFoundError(f"Model weights not found at {model_path}")

        self._net.eval()
        _, self._eval_transform = spec.get_transforms()

    def predict(self, image_path):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        raw_img = Image.open(image_path)
        img = self._spec.preprocess_image(raw_img)
        tensor = self._eval_transform(img).unsqueeze(0).to(self._device)

        with torch.no_grad():
            log_probs = self._net(tensor)

        return self._spec.decode_single(log_probs)

import threading

_engines = {}
_model_specs = {}
_engines_lock = threading.Lock()


def _get_model_spec(model_name):
    if model_name not in _model_specs:
        _model_specs[model_name] = load_model_spec(model_name)
    return _model_specs[model_name]


def _get_engine(model_name):
    if model_name not in _engines:
        with _engines_lock:
            if model_name not in _engines:  # double-checked locking
                spec = _get_model_spec(model_name)
                model_path = os.path.join(BASE_DIR, f"{model_name}.pth")
                _engines[model_name] = _Engine(model_path, spec)
    return _engines[model_name]


def predict(image_path: str, model_name: str = None) -> str:
    model_name = model_name or DEFAULT_MODEL_NAME.replace(".pth", "")
    return _get_engine(model_name).predict(image_path)


def reload_engine(model_name=None):
    """Optional: force a model to reload (e.g. after retraining)."""
    if model_name:
        _engines.pop(model_name, None)
    else:
        _engines.clear()



# =============================================================================
# METRICS
# =============================================================================
@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, n_batches = 0.0, 0
    correct_strings, total_strings = 0, 0
    sim_sum = 0.0

    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        log_probs = model(imgs)
        B = imgs.size(0)

        input_lengths = torch.full((B,), MODEL_SPEC.SEQ_LEN, dtype=torch.long, device=DEVICE)
        target_lengths = torch.full((B,), MODEL_SPEC.NUM_DIGITS, dtype=torch.long, device=DEVICE)

        loss = criterion(log_probs.permute(1, 0, 2), labels, input_lengths, target_lengths)
        total_loss += loss.item()
        n_batches += 1

        preds = MODEL_SPEC.decode_batch(log_probs)
        trues = ["".join(MODEL_SPEC.IDX2CHAR[idx.item()] for idx in row) for row in labels]

        for p, t in zip(preds, trues):
            if p == t:
                correct_strings += 1
            sim_sum += char_similarity(p, t)
        total_strings += B

    avg_loss = total_loss / max(n_batches, 1)
    string_acc = correct_strings / max(total_strings, 1)
    char_acc = sim_sum / max(total_strings, 1)
    return avg_loss, char_acc, string_acc



# =============================================================================
# TRAINING / FINE-TUNING
# =============================================================================
def train_model():
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR, exist_ok=True)

    all_files = [f for f in os.listdir(DATASET_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if len(all_files) < 1:
        print(f"Error: No images found in dataset folder: {DATASET_DIR}")
        return

    train_tf, eval_tf = MODEL_SPEC.get_transforms()
    full_dataset = CaptchaDataset(DATASET_DIR, all_files, transform=None)
    n = len(full_dataset)
    if n == 0:
        print("Error: No images matched the model label specification criteria.")
        return

    use_val = n >= MIN_IMAGES_FOR_VAL
    if use_val:
        val_size = max(1, int(n * VAL_FRACTION))
        train_size = n - val_size
        generator = torch.Generator().manual_seed(42)
        train_subset, val_subset = random_split(full_dataset, [train_size, val_size], generator=generator)
        train_files = [full_dataset.files[i] for i in train_subset.indices]
        val_files = [full_dataset.files[i] for i in val_subset.indices]
    else:
        train_files = full_dataset.files
        val_files = []
        print(f"Only {n} images found — training on all without a validation split.")

    train_ds = CaptchaDataset(DATASET_DIR, train_files, transform=train_tf)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    val_loader = None
    if val_files:
        val_ds = CaptchaDataset(DATASET_DIR, val_files, transform=eval_tf)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = MODEL_SPEC.build_network().to(DEVICE)

    if os.path.exists(_MODEL_PATH):
        try:
            model.load_state_dict(torch.load(_MODEL_PATH, map_location=DEVICE))
            print(f"Loaded existing '{CURRENT_MODEL_NAME}' weights — fine-tuning.")
        except Exception as e:
            print(f"Warning: Failed loading weights ({e}). Starting fresh.")
    else:
        print(f"Initialized new model instance for '{CURRENT_MODEL_NAME}'.")

    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    criterion = nn.CTCLoss(blank=MODEL_SPEC.BLANK_IDX, zero_infinity=True)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    print(f"Training on {len(train_ds)} images" + (f", validating on {len(val_files)} images." if val_loader else "."))

    best_metric = float('inf') if val_loader else None
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            B = imgs.size(0)
            optimizer.zero_grad()
            log_probs = model(imgs)

            input_lengths = torch.full((B,), MODEL_SPEC.SEQ_LEN, dtype=torch.long, device=DEVICE)
            target_lengths = torch.full((B,), MODEL_SPEC.NUM_DIGITS, dtype=torch.long, device=DEVICE)

            loss = criterion(log_probs.permute(1, 0, 2), labels, input_lengths, target_lengths)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running_loss += loss.item()

        train_loss = running_loss / max(len(train_loader), 1)

        if val_loader:
            val_loss, char_acc, string_acc = evaluate(model, val_loader, criterion)
            scheduler.step(val_loss)
            print(f"Epoch {epoch:3d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} "
                  f"| char_sim {char_acc * 100:5.1f}% | full_acc {string_acc * 100:5.1f}%")

            if val_loss < best_metric - 1e-4:
                best_metric = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= PATIENCE:
                    print(f"No validation improvement for {PATIENCE} epochs — stopping early.")
                    break
        else:
            scheduler.step(train_loss)
            print(f"Epoch {epoch:3d} | train_loss {train_loss:.4f}")

    final_state = best_state if best_state is not None else model.state_dict()
    torch.save(final_state, _MODEL_PATH)
    print(f"Model successfully saved to '{_MODEL_PATH}'.")

    if val_loader and best_state is not None:
        model.load_state_dict(best_state)
        _, char_acc, string_acc = evaluate(model, val_loader, criterion)
        print(f"Best Checkpoint Metrics — char_sim {char_acc * 100:.1f}% | full_string_acc {string_acc * 100:.1f}%")

    reload_engine()



# =============================================================================
# FLET REVIEW / LABELING LOOP
# =============================================================================
def run_flet_loop(images):
    import flet as ft

    def main(page: ft.Page):
        page.window_width, page.window_height = 450, 500
        page.horizontal_alignment = ft.CrossAxisAlignment.CENTER

        idx = [0]
        img = ft.Image(src="", width=300, height=200, fit="contain")
        pred_text = ft.Text(size=24, weight=ft.FontWeight.BOLD)
        def on_input_submit(e):
            val = txt_input.value.strip()
            if val == "":
                if MODEL_SPEC.validate_label(pred_text.value):
                    save_and_move(pred_text.value)
            elif MODEL_SPEC.validate_label(val):
                save_and_move(val)
            txt_input.focus()
            page.update()
        txt_input = ft.TextField(
                label="Press ENTER if correct, or type correction",
                width=300,
                text_align=ft.TextAlign.CENTER,
                on_submit=on_input_submit,
                autofocus=True
                )
        def next_image():
            txt_input.value = ""
            if idx[0] >= len(images):
                pred_text.value = "All Done!"
                img.src = ""
                txt_input.disabled = True
                page.update()
                return

            current_path = images[idx[0]]
            prediction = predict(current_path)

            img.src = current_path
            pred_text.value = prediction
            txt_input.focus()
            page.update()

        def save_and_move(label):
            current_path = images[idx[0]]
            ext = os.path.splitext(current_path)[1]
            os.makedirs(DATASET_DIR, exist_ok=True)
            shutil.copy(current_path, os.path.join(DATASET_DIR, f"{label}{ext}"))
            os.remove(current_path)

            idx[0] += 1
            next_image()

        page.add(img, pred_text, txt_input)
        next_image()

    ft.app(target=main)



# =============================================================================
# CLI ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("""
Usage:
Training:
    python custom_model.py train [model_name]

Prediction / Labeling:
    python custom_model.py <image_dir> [model_name]

Examples:
    python custom_model.py train bsmou
    python custom_model.py C:\\path\\to\\images bsmou
""")
        sys.exit(1)

    command = sys.argv[1].strip('"')

    if command.lower() == "train":
        model_name = sys.argv[2] if len(sys.argv) >= 3 else DEFAULT_MODEL_NAME
        configure_model(model_name)
        train_model()

    else:
        image_dir = command
        model_name = sys.argv[2] if len(sys.argv) >= 3 else DEFAULT_MODEL_NAME
        configure_model(model_name)

        if not os.path.exists(image_dir):
            raise FileNotFoundError(f"Image directory not found:\n{image_dir}")

        if not os.path.exists(_MODEL_PATH):
            raise FileNotFoundError(
                    f"Model weights file not found at '{_MODEL_PATH}'.\n"
                    f"Please train the model first using:\npython custom_model.py train {CURRENT_MODEL_NAME}"
                    )

        valid_exts = (".png", ".jpg", ".jpeg", ".bmp")
        images = [
                os.path.join(image_dir, f)
                for f in os.listdir(image_dir)
                if f.lower().endswith(valid_exts)
                ]

        if not images:
            raise FileNotFoundError(f"No valid image files found in '{image_dir}'.")

        run_flet_loop(images)