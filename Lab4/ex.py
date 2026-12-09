import argparse
import os
import random
import sys
import time

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

DATASET_ID = 1

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


def find_dataset_dir(candidates):
    for path in candidates:
        if os.path.isdir(path):
            return os.path.abspath(path)
    raise FileNotFoundError(f"Dataset folder not found in: {candidates}")


def load_brain_tumor_pairs(img_size=256, train_ratio=0.70, val_ratio_in_train=0.10, seed=42):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = find_dataset_dir([
        os.path.join(script_dir, "Brain Tumor Segmentation"),
        os.path.join(script_dir, "..", "Brain Tumor Segmentation"),
        os.path.join("Lab4", "Brain Tumor Segmentation"),
        "Brain Tumor Segmentation",
    ])
    images_dir = os.path.join(base_dir, "images")
    masks_dir = os.path.join(base_dir, "masks")
    if not os.path.isdir(images_dir) or not os.path.isdir(masks_dir):
        raise FileNotFoundError(f"Expected 'images' and 'masks' subdirectories inside {base_dir}")

    valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    filenames = sorted(
        f for f in os.listdir(images_dir)
        if f.lower().endswith(valid_exts) and os.path.isfile(os.path.join(masks_dir, f))
    )
    if not filenames:
        raise RuntimeError(f"No matching image/mask pairs found in {base_dir}")

    rng = random.Random(seed)
    shuffled = list(filenames)
    rng.shuffle(shuffled)

    total = len(shuffled)
    train_split_count = int(total * train_ratio)
    train_pool_names = shuffled[:train_split_count]
    test_names = shuffled[train_split_count:]

    val_count = max(1, int(len(train_pool_names) * val_ratio_in_train))
    val_names = train_pool_names[:val_count]
    train_names = train_pool_names[val_count:]

    def read_pair_list(names):
        pairs = []
        for fname in names:
            img = cv2.imread(os.path.join(images_dir, fname), cv2.IMREAD_GRAYSCALE)
            msk = cv2.imread(os.path.join(masks_dir, fname), cv2.IMREAD_GRAYSCALE)
            if img is None or msk is None:
                continue
            if img.shape[:2] != (img_size, img_size):
                img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
            if msk.shape[:2] != (img_size, img_size):
                msk = cv2.resize(msk, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
            msk = (msk > 127).astype(np.uint8)
            pairs.append((fname, img, msk))
        return pairs

    print(f"Loading and resizing {total} Brain Tumor pairs to {img_size}x{img_size}...")
    return read_pair_list(train_names), read_pair_list(val_names), read_pair_list(test_names)


def load_pratheepan_pairs(img_size=256, train_ratio=0.70, val_ratio_in_train=0.12, seed=42):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = find_dataset_dir([
        os.path.join(script_dir, "..", "Lab2", "Face_Dataset"),
        os.path.join(script_dir, "Face_Dataset"),
        os.path.join("Lab2", "Face_Dataset"),
        "Face_Dataset",
    ])
    subsets = [
        ("FacePhoto", "GroundT_FacePhoto"),
        ("FamilyPhoto", "GroundT_FamilyPhoto"),
    ]
    rng = random.Random(seed)
    train_pool, test_data = [], []

    for img_sub, gt_sub in subsets:
        img_dir = os.path.join(base_dir, "Pratheepan_Dataset", img_sub)
        gt_dir = os.path.join(base_dir, "Ground_Truth", gt_sub)
        if not os.path.isdir(img_dir) or not os.path.isdir(gt_dir):
            raise FileNotFoundError(f"Missing Pratheepan subset folders: {img_dir} / {gt_dir}")

        files = sorted(f for f in os.listdir(img_dir) if not f.startswith("."))
        subset_pairs = []
        for fname in files:
            base_name = os.path.splitext(fname)[0]
            img_path = os.path.join(img_dir, fname)
            gt_path = os.path.join(gt_dir, base_name + ".png")
            if not os.path.isfile(gt_path):
                continue

            img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
            gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
            if img_bgr is None or gt is None:
                continue

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            if img_rgb.shape[:2] != (img_size, img_size):
                img_rgb = cv2.resize(img_rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
            if gt.shape[:2] != (img_size, img_size):
                gt = cv2.resize(gt, (img_size, img_size), interpolation=cv2.INTER_NEAREST)

            msk = (gt > 127).astype(np.uint8)
            subset_pairs.append((f"{img_sub}/{fname}", img_rgb, msk))

        rng.shuffle(subset_pairs)
        n_train = int(round(len(subset_pairs) * train_ratio))
        train_pool.extend(subset_pairs[:n_train])
        test_data.extend(subset_pairs[n_train:])

    rng.shuffle(train_pool)
    rng.shuffle(test_data)

    n_val = max(1, int(round(len(train_pool) * val_ratio_in_train)))
    val_data = train_pool[:n_val]
    train_data = train_pool[n_val:]
    print(f"Loaded and resized {len(train_pool) + len(test_data)} Pratheepan RGB pairs to {img_size}x{img_size}...")
    return train_data, val_data, test_data


def load_dataset_by_id(dataset_id, img_size=256, seed=42):
    if dataset_id == 1:
        train_p, val_p, test_p = load_brain_tumor_pairs(img_size=img_size, seed=seed)
        meta = {
            "name": "Brain Tumor Segmentation",
            "slug": "brain_tumor",
            "in_channels": 1,
            "default_batch_size": 16,
            "default_epochs_v1": 25,
            "default_epochs_v2": 30,
        }
        return train_p, val_p, test_p, meta
    if dataset_id == 2:
        train_p, val_p, test_p = load_pratheepan_pairs(img_size=img_size, seed=seed)
        meta = {
            "name": "Pratheepan Skin Dataset (Lab 2)",
            "slug": "pratheepan",
            "in_channels": 3,
            "default_batch_size": 8,
            "default_epochs_v1": 80,
            "default_epochs_v2": 80,
        }
        return train_p, val_p, test_p, meta
    raise ValueError(f"Unsupported dataset ID: {dataset_id}. Use 1 (Brain Tumor) or 2 (Pratheepan).")


class SegmentationDataset(Dataset):

    def __init__(self, pairs, augment=False):
        self.pairs = pairs
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def _apply_augmentation(self, image, mask):
        h, w = image.shape[:2]
        is_rgb = image.ndim == 3

        if random.random() < 0.5:
            image = np.fliplr(image).copy()
            mask = np.fliplr(mask).copy()

        if random.random() < 0.75:
            angle = random.uniform(-18.0, 18.0)
            scale = random.uniform(0.88, 1.12)
            tx = random.uniform(-0.06, 0.06) * w
            ty = random.uniform(-0.06, 0.06) * h
            mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
            mat[0, 2] += tx
            mat[1, 2] += ty
            border_mode = cv2.BORDER_REFLECT_101 if is_rgb else cv2.BORDER_CONSTANT
            image = cv2.warpAffine(image, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=border_mode, borderValue=0)
            mask = cv2.warpAffine(mask, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        image_f = image.astype(np.float32) / 255.0
        if random.random() < 0.5:
            contrast = random.uniform(0.90, 1.10)
            brightness = random.uniform(-0.05, 0.05)
            if is_rgb:
                channel_gain = np.array([random.uniform(0.95, 1.05) for _ in range(3)], dtype=np.float32)
                image_f = np.clip(image_f * contrast * channel_gain + brightness, 0.0, 1.0)
            else:
                image_f = np.clip(image_f * contrast + brightness, 0.0, 1.0)
        return image_f, (mask > 0).astype(np.float32)

    def __getitem__(self, idx):
        fname, img, msk = self.pairs[idx]
        if self.augment:
            img_f, msk_f = self._apply_augmentation(img, msk)
        else:
            img_f = img.astype(np.float32) / 255.0
            msk_f = msk.astype(np.float32)

        if img_f.ndim == 2:
            img_tensor = torch.from_numpy(img_f).unsqueeze(0)
        else:
            img_tensor = torch.from_numpy(img_f.transpose(2, 0, 1))
        msk_tensor = torch.from_numpy(msk_f).unsqueeze(0)
        return img_tensor, msk_tensor, fname


class DoubleConv(nn.Module):

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):

    def __init__(self, in_channels=1, out_channels=1, features=(32, 64, 128, 256)):
        super().__init__()
        self.encoders = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()

        ch = in_channels
        for feat in features:
            self.encoders.append(DoubleConv(ch, feat))
            ch = feat

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        for feat in reversed(features):
            self.upconvs.append(nn.ConvTranspose2d(feat * 2, feat, kernel_size=2, stride=2))
            self.decoders.append(DoubleConv(feat * 2, feat))

        self.head = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skips = skips[::-1]

        for idx, (up, dec) in enumerate(zip(self.upconvs, self.decoders)):
            x = up(x)
            skip = skips[idx]
            if x.shape[2:] != skip.shape[2:]:
                x = nn.functional.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat((skip, x), dim=1)
            x = dec(x)

        return self.head(x)


class BCEDiceLoss(nn.Module):

    def __init__(self, bce_weight=0.5, smooth=1e-6):
        super().__init__()
        self.bce_weight = bce_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(probs.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)
        intersection = (probs_flat * targets_flat).sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (
            probs_flat.sum(dim=1) + targets_flat.sum(dim=1) + self.smooth
        )
        dice_loss = 1.0 - dice.mean()
        return self.bce_weight * bce_loss + (1.0 - self.bce_weight) * dice_loss


def compute_batch_metrics(pred_probs, targets, threshold=0.5):
    preds = pred_probs >= threshold
    trues = targets >= 0.5

    preds_f = preds.view(preds.size(0), -1)
    trues_f = trues.view(trues.size(0), -1)

    tp = (preds_f & trues_f).sum(dim=1).float()
    fp = (preds_f & ~trues_f).sum(dim=1).float()
    fn = (~preds_f & trues_f).sum(dim=1).float()
    tn = (~preds_f & ~trues_f).sum(dim=1).float()

    pixel_acc = (tp + tn) / (tp + fn + fp + tn)

    iou_denom = tp + fn + fp
    iou = torch.where(iou_denom > 0, tp / iou_denom, torch.ones_like(iou_denom))

    dice_denom = 2.0 * tp + fn + fp
    dice = torch.where(dice_denom > 0, (2.0 * tp) / dice_denom, torch.ones_like(dice_denom))

    return pixel_acc.cpu().numpy(), iou.cpu().numpy(), dice.cpu().numpy()


@torch.no_grad()
def evaluate_model(model, loader, criterion, device, threshold=0.5):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_acc, all_iou, all_dice = [], [], []

    for images, masks, _ in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(images)
            loss = criterion(logits, masks)
            probs = torch.sigmoid(logits)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        acc, iou, dice = compute_batch_metrics(probs, masks, threshold=threshold)
        all_acc.append(acc)
        all_iou.append(iou)
        all_dice.append(dice)

    all_acc = np.concatenate(all_acc)
    all_iou = np.concatenate(all_iou)
    all_dice = np.concatenate(all_dice)

    return {
        "loss": total_loss / max(1, total_samples),
        "mean_pixel_acc": float(all_acc.mean()),
        "std_pixel_acc": float(all_acc.std()),
        "mean_iou": float(all_iou.mean()),
        "std_iou": float(all_iou.std()),
        "mean_dice": float(all_dice.mean()),
        "std_dice": float(all_dice.std()),
        "per_image_acc": all_acc,
        "per_image_iou": all_iou,
        "per_image_dice": all_dice,
    }


def train_model(model, train_loader, val_loader, device, epochs, lr, checkpoint_path):
    criterion = BCEDiceLoss(bce_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_pixel_acc": [],
        "val_iou": [],
        "val_dice": [],
    }
    best_val_dice = -1.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        n_samples = 0

        for images, masks, _ in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = images.size(0)
            running_loss += loss.item() * bs
            n_samples += bs

        scheduler.step()
        train_loss = running_loss / max(1, n_samples)
        val_metrics = evaluate_model(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_pixel_acc"].append(val_metrics["mean_pixel_acc"])
        history["val_iou"].append(val_metrics["mean_iou"])
        history["val_dice"].append(val_metrics["mean_dice"])

        marker = ""
        if val_metrics["mean_dice"] > best_val_dice:
            best_val_dice = val_metrics["mean_dice"]
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_dice": best_val_dice,
                    "val_iou": val_metrics["mean_iou"],
                },
                checkpoint_path,
            )
            marker = " [BEST]"

        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({elapsed:4.1f}s) | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['mean_pixel_acc']:.4f} | "
            f"Val IoU: {val_metrics['mean_iou']:.4f} | "
            f"Val Dice: {val_metrics['mean_dice']:.4f}{marker}"
        )

    return history


def save_training_curves(history, out_path, title_prefix="U-Net", show=False):
    if not show:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[0].set_title(f"{title_prefix}: Loss (BCE + Dice)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["val_pixel_acc"], label="Val Pixel Accuracy", marker="^", markersize=3)
    axes[1].plot(epochs, history["val_iou"], label="Val IoU (Jaccard)", marker="o", markersize=3)
    axes[1].plot(epochs, history["val_dice"], label="Val Dice", marker="s", markersize=3)
    axes[1].set_title(f"{title_prefix}: Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


@torch.no_grad()
def save_segmentation_samples(model, test_dataset, test_metrics, device, out_path, num_samples=6, show=False):
    if not show:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    model.eval()
    ious = test_metrics["per_image_iou"]
    dices = test_metrics["per_image_dice"]
    order = np.argsort(dices)
    n = len(order)
    sample_indices = [
        int(order[max(0, int(0.10 * n))]),
        int(order[max(0, int(0.30 * n))]),
        int(order[max(0, int(0.50 * n))]),
        int(order[max(0, int(0.70 * n))]),
        int(order[max(0, int(0.85 * n))]),
        int(order[max(0, int(0.95 * n))]),
    ][:num_samples]

    fig, axes = plt.subplots(len(sample_indices), 4, figsize=(13, 3.0 * len(sample_indices)))
    if len(sample_indices) == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Input Image", "Ground Truth Mask", "Predicted Mask", "Overlay (GT=Green, Pred=Red)"]
    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=11, fontweight="bold")

    for row, idx in enumerate(sample_indices):
        img_t, msk_t, fname = test_dataset[idx]
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits = model(img_t.unsqueeze(0).to(device))
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

        gt_np = msk_t[0].numpy() > 0.5
        pred_np = prob >= 0.5

        if img_t.shape[0] == 1:
            img_disp = img_t[0].numpy()
            overlay = np.stack([img_disp, img_disp, img_disp], axis=-1).copy()
            axes[row, 0].imshow(img_disp, cmap="gray")
        else:
            img_disp = img_t.numpy().transpose(1, 2, 0)
            overlay = img_disp.copy()
            axes[row, 0].imshow(img_disp)

        overlay[gt_np, 1] = np.clip(overlay[gt_np, 1] * 0.4 + 0.6, 0.0, 1.0)
        overlay[pred_np, 0] = np.clip(overlay[pred_np, 0] * 0.4 + 0.6, 0.0, 1.0)

        axes[row, 0].set_ylabel(f"{os.path.basename(fname)}\nIoU: {ious[idx]:.3f}\nDice: {dices[idx]:.3f}", fontsize=9)
        axes[row, 1].imshow(gt_np, cmap="gray")
        axes[row, 2].imshow(pred_np, cmap="gray")
        axes[row, 3].imshow(overlay)

        for col in range(4):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Semantic Segmentation with U-Net (1=Brain Tumor, 2=Pratheepan)")
    parser.add_argument(
        "dataset",
        nargs="?",
        type=int,
        choices=[1, 2],
        default=DATASET_ID,
        help="Dataset ID: 1 = Brain Tumor Segmentation, 2 = Pratheepan (Lab 2)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs (auto by dataset)")
    parser.add_argument("--batch-size", type=int, default=None, help="Mini-batch size (auto by dataset)")
    parser.add_argument("--img-size", type=int, default=256, help="Input spatial resolution (H=W)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for 70/30 split & training")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate saved checkpoint")
    parser.add_argument("--show", action="store_true", help="Display matplotlib figures interactively")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    train_pairs, val_pairs, test_pairs, meta = load_dataset_by_id(args.dataset, img_size=args.img_size, seed=args.seed)
    epochs = args.epochs if args.epochs is not None else meta["default_epochs_v1"]
    batch_size = args.batch_size if args.batch_size is not None else meta["default_batch_size"]

    total_count = len(train_pairs) + len(val_pairs) + len(test_pairs)
    train_split_total = len(train_pairs) + len(val_pairs)
    print(f"Selected dataset [{args.dataset}]: {meta['name']} (in_channels={meta['in_channels']})")
    print(
        f"Dataset split -> Total: {total_count} | "
        f"Train split (70%): {train_split_total} (train: {len(train_pairs)}, val: {len(val_pairs)}) | "
        f"Test split (30%): {len(test_pairs)}"
    )

    script_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_path = os.path.join(script_dir, f"unet_{meta['slug']}.pth")
    suffix = "" if args.dataset == 1 else f"_{meta['slug']}"
    curves_path = os.path.join(script_dir, f"training_curves{suffix}.png")
    samples_path = os.path.join(script_dir, f"segmentation_results{suffix}.png")

    train_dataset = SegmentationDataset(train_pairs, augment=True)
    val_dataset = SegmentationDataset(val_pairs, augment=False)
    test_dataset = SegmentationDataset(test_pairs, augment=False)

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=pin_mem)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=pin_mem)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=pin_mem)

    model = UNet(in_channels=meta["in_channels"], out_channels=1, features=(32, 64, 128, 256)).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"U-Net trainable parameters: {n_params:,}")

    if not args.eval_only:
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=epochs,
            lr=args.lr,
            checkpoint_path=checkpoint_path,
        )
        save_training_curves(history, curves_path, title_prefix=f"U-Net ({meta['name']})", show=args.show)
        print(f"Saved training curves to: {curves_path}")

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded best checkpoint (epoch {ckpt['epoch']}, val Dice {ckpt['val_dice']:.4f})")

    criterion = BCEDiceLoss(bce_weight=0.5)
    test_metrics = evaluate_model(model, test_loader, criterion, device, threshold=0.5)

    print(f"Mean Pixel Accuracy          : {test_metrics['mean_pixel_acc']:.4f} ({test_metrics['mean_pixel_acc'] * 100:.2f}%) +/- {test_metrics['std_pixel_acc']:.4f}")
    print(f"Mean Jaccard's Index (IoU)   : {test_metrics['mean_iou']:.4f} ({test_metrics['mean_iou'] * 100:.2f}%) +/- {test_metrics['std_iou']:.4f}")
    print(f"Mean Dice Coefficient        : {test_metrics['mean_dice']:.4f} ({test_metrics['mean_dice'] * 100:.2f}%) +/- {test_metrics['std_dice']:.4f}")

    save_segmentation_samples(model, test_dataset, test_metrics, device, samples_path, num_samples=6, show=args.show)
    print(f"Saved sample test segmentations to: {samples_path}")


if __name__ == "__main__":
    main()
