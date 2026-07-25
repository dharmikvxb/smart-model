import difflib
import os
import shutil
import sys
import flet as ft
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms


# Reuse the model architecture and config already defined in ocr_engine —
# no redefinition here.
from ocr_engine import (
    _CaptchaCRNN as CaptchaCRNN,
    _MODEL_PATH as MODEL_PATH,
    _SEQ_LEN as SEQ_LEN,
    _IMG_SIZE as IMG_SIZE,
    _BLANK_IDX as BLANK_IDX,
    _MEAN as MEAN,
    _STD as STD,
    )

# --- TRAINING-ONLY CONFIG (not part of ocr_engine's public/shared surface) ---
DATASET_DIR = r"D:\[R & D]\dataset"
NUM_DIGITS = 5
BATCH_SIZE = 16
MAX_EPOCHS = 150
PATIENCE = 15
LR = 1e-3
VAL_FRACTION = 0.15
MIN_IMAGES_FOR_VAL = 20
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if not os.path.exists(DATASET_DIR):
    os.makedirs(DATASET_DIR)
# --- DATASET ---
class CaptchaDataset(Dataset):
    def __init__(self, img_dir, files, transform=None, num_digits=NUM_DIGITS):
        self.img_dir = img_dir
        self.transform = transform
        self.num_digits = num_digits
        self.files = []
        for f in files:
            stem = f.split('.')[0]
            digits = [c for c in stem if c.isdigit()]
            if len(digits) == num_digits:
                self.files.append(f)
            else:
                print(f"Warning: skipping '{f}' (expected {num_digits} digits, found {len(digits)}).")
    def __len__(self):
        return len(self.files)
    def __getitem__(self, idx):
        fname = self.files[idx]
        label = [int(d) for d in fname.split('.')[0] if d.isdigit()]
        img = Image.open(os.path.join(self.img_dir, fname)).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.long)




def build_transforms():
    train_tf = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.RandomAffine(degrees=6, translate=(0.03, 0.03), shear=6),
        transforms.ColorJitter(brightness=0.25, contrast=0.25),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, eval_tf
# --- CTC DECODING ---
def ctc_greedy_decode(log_probs):
    """log_probs: (B, SEQ_LEN, num_classes+1) -> list of predicted digit strings."""
    pred_indices = torch.argmax(log_probs, dim=2)  # (B, SEQ_LEN)
    results = []
    for row in pred_indices.tolist():
        collapsed = []
        prev = None
        for idx in row:
            if idx != prev and idx != BLANK_IDX:
                collapsed.append(idx)
            prev = idx
        results.append("".join(str(d) for d in collapsed))
    return results
def char_similarity(pred, true):
    """Rough per-character accuracy between two possibly different-length strings."""
    return difflib.SequenceMatcher(None, pred, true).ratio()
# --- METRICS ---
@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, n_batches = 0.0, 0
    correct_strings, total_strings = 0, 0
    sim_sum = 0.0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        log_probs = model(imgs)  # (B, SEQ_LEN, C)
        B = imgs.size(0)
        input_lengths = torch.full((B,), SEQ_LEN, dtype=torch.long, device=DEVICE)
        target_lengths = torch.full((B,), NUM_DIGITS, dtype=torch.long, device=DEVICE)
        loss = criterion(log_probs.permute(1, 0, 2), labels, input_lengths, target_lengths)
        total_loss += loss.item()
        n_batches += 1
        preds = ctc_greedy_decode(log_probs)
        trues = ["".join(str(d) for d in row) for row in labels.tolist()]
        for p, t in zip(preds, trues):
            if p == t:
                correct_strings += 1
            sim_sum += char_similarity(p, t)
        total_strings += B
    avg_loss = total_loss / max(n_batches, 1)
    string_acc = correct_strings / max(total_strings, 1)
    char_acc = sim_sum / max(total_strings, 1)
    return avg_loss, char_acc, string_acc
# --- TRAINING ---
def train_model():
    all_files = [f for f in os.listdir(DATASET_DIR) if f.endswith('.png')]
    if len(all_files) < 1:
        print("Error: No images in dataset folder.")
        return

    train_tf, eval_tf = build_transforms()
    full_dataset = CaptchaDataset(DATASET_DIR, all_files, transform=None)
    n = len(full_dataset)
    if n == 0:
        print("Error: no validly-named images (expected files like '12345.png').")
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
        print(f"Only {n} images found — training on all of them, skipping validation "
              f"(need >= {MIN_IMAGES_FOR_VAL} for a held-out split).")

    train_ds = CaptchaDataset(DATASET_DIR, train_files, transform=train_tf)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    val_loader = None
    if val_files:
        val_ds = CaptchaDataset(DATASET_DIR, val_files, transform=eval_tf)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = CaptchaCRNN().to(DEVICE)
    if os.path.exists(MODEL_PATH):
        try:
            model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
            print("Loaded existing model weights — continuing training.")
        except Exception as e:
            print(f"Warning: could not load existing weights ({e}). Starting fresh.")

    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    print(f"Training on {len(train_ds)} images"
          + (f", validating on {len(val_files)} images." if val_loader else "."))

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
            input_lengths = torch.full((B,), SEQ_LEN, dtype=torch.long, device=DEVICE)
            target_lengths = torch.full((B,), NUM_DIGITS, dtype=torch.long, device=DEVICE)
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
                  f"| char_sim {char_acc*100:5.1f}% | full_acc {string_acc*100:5.1f}%")

            if val_loss < best_metric - 1e-4:
                best_metric = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= PATIENCE:
                    print(f"No val improvement for {PATIENCE} epochs — stopping early.")
                    break
        else:
            scheduler.step(train_loss)
            print(f"Epoch {epoch:3d} | train_loss {train_loss:.4f}")

    final_state = best_state if best_state is not None else model.state_dict()
    torch.save(final_state, MODEL_PATH)
    print("Model updated and saved.")

    if val_loader and best_state is not None:
        model.load_state_dict(best_state)
        _, char_acc, string_acc = evaluate(model, val_loader, criterion)
        print(f"Best checkpoint — char_sim {char_acc*100:.1f}% | full-string_acc {string_acc*100:.1f}%")


# --- PREDICTION ---
def predict(img_path):
    if not os.path.exists(MODEL_PATH):
        return "Error: Model not found. Run 'train' first."

    model = CaptchaCRNN().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    _, eval_tf = build_transforms()
    img = Image.open(img_path).convert('RGB')
    tensor = eval_tf(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        log_probs = model(tensor)
        pred = ctc_greedy_decode(log_probs)[0]
    return pred


def predict_with_retry(image_path, max_retries=3):
    if not os.path.exists(image_path):
        print(f"Error: File '{image_path}' not found.")
        return None

    for attempt in range(1, max_retries + 1):
        prediction = predict(image_path)

        if prediction.startswith("Error"):
            print(f"Attempt {attempt}/{max_retries} failed: {prediction}")
            continue

        if len(prediction) != NUM_DIGITS:
            print(f"Attempt {attempt}/{max_retries}: Invalid prediction length ({len(prediction)} digits)")
            continue

        return prediction
    return None



def run_flet_loop(images):
    def main(page: ft.Page):
        page.window_width, page.window_height = 450, 500
        page.horizontal_alignment = ft.CrossAxisAlignment.CENTER

        idx = [0]

        # 3 Simple Sections
        img = ft.Image(src="", width=300, height=200, fit="contain")
        pred_text = ft.Text(size=24, weight=ft.FontWeight.BOLD)

        def on_input_submit(e):
            val = txt_input.value.strip()

            # Case 1: Empty Enter -> Positive Feedback (Use Prediction)
            if val == "":
                if len(pred_text.value) == NUM_DIGITS:
                    save_and_move(pred_text.value)

            # Case 2: 5-Digit Enter -> Incremental Feedback (Use Correction)
            elif len(val) == NUM_DIGITS and val.isdigit():
                save_and_move(val)

            # Focus directly on the text field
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

            # Request focus on the control before updating the view
            txt_input.focus()
            page.update()

        def save_and_move(label):
            current_path = images[idx[0]]
            shutil.copy(current_path, os.path.join(DATASET_DIR, f"{label}.png"))
            os.remove(current_path)

            idx[0] += 1
            next_image()

        # Build view cleanly
        page.add(
                img,  # Section 1: Large Image
                pred_text,  # Section 2: Predict number
                txt_input  # Section 3: Input field
                )
        next_image()

    ft.app(target=main)



# --- CLI ENTRY POINT ---
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python main.py [train | path_to_directory]")
        sys.exit()

    arg = sys.argv[1].strip('"')

    if arg.lower() == "train":
        train_model()
    else:
        valid_exts = ('.png', '.jpg', '.jpeg', '.bmp')
        images = [os.path.join(arg, f) for f in os.listdir(arg) if f.lower().endswith(valid_exts)]
        run_flet_loop(images)