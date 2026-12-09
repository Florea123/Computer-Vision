import argparse
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from ex import (
    SegmentationDataset,
    evaluate_model,
    load_dataset_by_id,
    save_segmentation_samples,
    save_training_curves,
    set_seed,
)

DATASET_ID = 1

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


class ResidualConvBlock(nn.Module):

    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout) if dropout > 0.0 else nn.Identity(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv(x) + self.shortcut(x))


class AttentionGate(nn.Module):

    def __init__(self, f_g, f_l, f_int):
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(f_int),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(f_l, f_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(f_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode="bilinear", align_corners=False)
        attn = self.relu(self.w_g(g) + self.w_x(x))
        alpha = self.psi(attn)
        return x * alpha


class ASPP(nn.Module):

    def __init__(self, in_ch, out_ch):
        super().__init__()
        mid_ch = out_ch // 4
        self.b0 = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, padding=6, dilation=6, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )
        self.project = nn.Sequential(
            nn.Conv2d(mid_ch * 5, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.1),
        )

    def forward(self, x):
        h, w = x.shape[2:]
        p = F.interpolate(self.pool(x), size=(h, w), mode="bilinear", align_corners=False)
        out = torch.cat([self.b0(x), self.b1(x), self.b2(x), self.b3(x), p], dim=1)
        return self.project(out)


class AttentionResUNet(nn.Module):

    def __init__(self, in_channels=1, out_channels=1, features=(32, 64, 128, 256), deep_supervision=True):
        super().__init__()
        self.deep_supervision = deep_supervision
        self.encoders = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.up_convs = nn.ModuleList()
        self.attn_gates = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.aux_heads = nn.ModuleList()

        ch = in_channels
        dropouts = [0.0, 0.0, 0.05, 0.1]
        for idx, feat in enumerate(features):
            self.encoders.append(ResidualConvBlock(ch, feat, dropout=dropouts[idx]))
            ch = feat

        bottleneck_ch = features[-1] * 2
        self.bottleneck = nn.Sequential(
            ResidualConvBlock(features[-1], bottleneck_ch, dropout=0.1),
            ASPP(bottleneck_ch, bottleneck_ch),
        )

        prev_ch = bottleneck_ch
        for feat in reversed(features):
            self.up_convs.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    nn.Conv2d(prev_ch, feat, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(feat),
                    nn.ReLU(inplace=True),
                )
            )
            self.attn_gates.append(AttentionGate(f_g=feat, f_l=feat, f_int=max(feat // 2, 16)))
            self.decoders.append(ResidualConvBlock(feat * 2, feat, dropout=0.0))
            if feat != features[0]:
                self.aux_heads.append(nn.Conv2d(feat, out_channels, kernel_size=1))
            prev_ch = feat

        self.head = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[2:]
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skips = skips[::-1]

        aux_outputs = []
        for idx, (up, attn, dec) in enumerate(zip(self.up_convs, self.attn_gates, self.decoders)):
            x = up(x)
            skip = skips[idx]
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            skip_weighted = attn(g=x, x=skip)
            x = torch.cat((skip_weighted, x), dim=1)
            x = dec(x)
            if self.deep_supervision and self.training and idx < len(self.aux_heads):
                aux = F.interpolate(self.aux_heads[idx](x), size=input_size, mode="bilinear", align_corners=False)
                aux_outputs.append(aux)

        main_out = self.head(x)
        if self.deep_supervision and self.training:
            return main_out, aux_outputs
        return main_out


class BCEDiceLoss(nn.Module):

    def __init__(self, bce_weight=0.3, aux_weight=0.3, smooth=1e-6):
        super().__init__()
        self.bce_weight = bce_weight
        self.aux_weight = aux_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def _single_loss(self, logits, targets):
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

    def forward(self, outputs, targets):
        if isinstance(outputs, tuple):
            main_logits, aux_logits = outputs
            loss = self._single_loss(main_logits, targets)
            if aux_logits:
                aux_loss = sum(self._single_loss(a, targets) for a in aux_logits) / len(aux_logits)
                loss = loss + self.aux_weight * aux_loss
            return loss
        return self._single_loss(outputs, targets)


def train_model(model, train_loader, val_loader, device, epochs, lr, checkpoint_path):
    criterion = BCEDiceLoss(bce_weight=0.3, aux_weight=0.3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
    )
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
                outputs = model(images)
                loss = criterion(outputs, masks)

            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                scheduler.step()

            bs = images.size(0)
            running_loss += loss.item() * bs
            n_samples += bs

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


def main():
    parser = argparse.ArgumentParser(
        description="Semantic Segmentation with Attention Res-UNet + ASPP (1=Brain Tumor, 2=Pratheepan)"
    )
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
    parser.add_argument("--lr", type=float, default=1.5e-3, help="Peak OneCycle learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for 70/30 split & training")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate saved checkpoint")
    parser.add_argument("--show", action="store_true", help="Display matplotlib figures interactively")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    train_pairs, val_pairs, test_pairs, meta = load_dataset_by_id(args.dataset, img_size=args.img_size, seed=args.seed)
    epochs = args.epochs if args.epochs is not None else meta["default_epochs_v2"]
    batch_size = args.batch_size if args.batch_size is not None else meta["default_batch_size"]

    total_count = len(train_pairs) + len(val_pairs) + len(test_pairs)
    train_split_total = len(train_pairs) + len(val_pairs)
    print(f"Selected dataset [{args.dataset}]: {meta['name']} (in_channels={meta['in_channels']})")
    print(
        f"Dataset split -> Total: {total_count} | "
        f"Train split (70%): {train_split_total} (train: {len(train_pairs)}, val: {len(val_pairs)}) | "
        f"Test split (30%): {len(test_pairs)}"
    )

    checkpoint_path = os.path.join(SCRIPT_DIR, f"att_res_unet_{meta['slug']}.pth")
    suffix = "" if args.dataset == 1 else f"_{meta['slug']}"
    curves_path = os.path.join(SCRIPT_DIR, f"training_curves_v2{suffix}.png")
    samples_path = os.path.join(SCRIPT_DIR, f"segmentation_results_v2{suffix}.png")

    train_dataset = SegmentationDataset(train_pairs, augment=True)
    val_dataset = SegmentationDataset(val_pairs, augment=False)
    test_dataset = SegmentationDataset(test_pairs, augment=False)

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=pin_mem)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=pin_mem)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=pin_mem)

    model = AttentionResUNet(
        in_channels=meta["in_channels"],
        out_channels=1,
        features=(32, 64, 128, 256),
        deep_supervision=True,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Attention Residual U-Net (with ASPP & Deep Supervision) trainable parameters: {n_params:,}")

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
        save_training_curves(
            history,
            curves_path,
            title_prefix=f"Attention Res-UNet ({meta['name']})",
            show=args.show,
        )
        print(f"Saved training curves to: {curves_path}")

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded best checkpoint (epoch {ckpt['epoch']}, val Dice {ckpt['val_dice']:.4f})")

    criterion = BCEDiceLoss(bce_weight=0.3, aux_weight=0.3)
    test_metrics = evaluate_model(model, test_loader, criterion, device, threshold=0.5)

    print(f"Mean Pixel Accuracy          : {test_metrics['mean_pixel_acc']:.4f} ({test_metrics['mean_pixel_acc'] * 100:.2f}%) +/- {test_metrics['std_pixel_acc']:.4f}")
    print(f"Mean Jaccard's Index (IoU)   : {test_metrics['mean_iou']:.4f} ({test_metrics['mean_iou'] * 100:.2f}%) +/- {test_metrics['std_iou']:.4f}")
    print(f"Mean Dice Coefficient        : {test_metrics['mean_dice']:.4f} ({test_metrics['mean_dice'] * 100:.2f}%) +/- {test_metrics['std_dice']:.4f}")

    save_segmentation_samples(model, test_dataset, test_metrics, device, samples_path, num_samples=6, show=args.show)
    print(f"Saved sample test segmentations to: {samples_path}")


if __name__ == "__main__":
    main()
