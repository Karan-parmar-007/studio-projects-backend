"""Train the solar-module fault classifier and export it for the PC gateway.

Normalise every crop on its own: x = (x - mean) / (std + 1e-3). The gateway
runs the same function so 8-bit training images and centikelvin crops match.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from collections import Counter

import numpy as np

LABELS = [
    "Cell",
    "Cell-Multi",
    "Cracking",
    "Hot-Spot",
    "Hot-Spot-Multi",
    "Shadowing",
    "Diode",
    "Diode-Multi",
    "Vegetation",
    "Soiling",
    "Offline-Module",
    "No-Anomaly",
]
LABEL_TO_IDX = {name: i for i, name in enumerate(LABELS)}
HEIGHT = 40
WIDTH = 24
SEED = 42
DATA_ROOT = os.path.expanduser("~/models/solar/data/InfraredSolarModules")
SPLIT_PATH = os.path.expanduser("~/models/solar/split.json")
MODEL_DIR = os.path.expanduser("~/models/solar/model")


def normalise_crop(crop: np.ndarray) -> np.ndarray:
    """Per-crop z-score. Independent of absolute temperature and of 8-bit vs uint16."""
    x = np.asarray(crop, dtype=np.float64)
    mean = float(x.mean())
    std = float(x.std())
    return ((x - mean) / (std + 1e-3)).astype(np.float32)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_metadata(root: str) -> list[dict]:
    with open(os.path.join(root, "module_metadata.json"), encoding="utf-8") as handle:
        raw = json.load(handle)
    items = []
    for key in sorted(raw, key=lambda value: int(value) if str(value).isdigit() else str(value)):
        row = raw[key]
        path = row["image_filepath"]
        label = row["anomaly_class"]
        if label not in LABEL_TO_IDX:
            raise RuntimeError(f"Unknown class {label!r} for {path}")
        items.append({"path": path, "label": label})
    return items


def make_split(items: list[dict], seed: int = SEED) -> dict:
    from sklearn.model_selection import train_test_split

    labels = [item["label"] for item in items]
    train, rest = train_test_split(
        items, test_size=0.30, random_state=seed, stratify=labels
    )
    rest_labels = [item["label"] for item in rest]
    val, test = train_test_split(
        rest, test_size=0.50, random_state=seed, stratify=rest_labels
    )
    return {
        "seed": seed,
        "train": train,
        "val": val,
        "test": test,
        "sizes": {"train": len(train), "val": len(val), "test": len(test)},
    }


def write_split(split: dict, path: str = SPLIT_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "seed": split["seed"],
        "train": split["train"],
        "val": split["val"],
        "test": split["test"],
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
        handle.write("\n")


def load_gray(root: str, rel: str) -> np.ndarray:
    from PIL import Image

    image = Image.open(os.path.join(root, rel)).convert("L")
    array = np.asarray(image, dtype=np.float32)
    if array.shape != (HEIGHT, WIDTH):
        raise RuntimeError(f"{rel} has shape {array.shape}, expected {(HEIGHT, WIDTH)}")
    return array


def _shift(image: np.ndarray, dy: int, dx: int) -> np.ndarray:
    if dy == 0 and dx == 0:
        return image
    padded = np.pad(image, ((2, 2), (2, 2)), mode="edge")
    top = 2 + dy
    left = 2 + dx
    return padded[top : top + HEIGHT, left : left + WIDTH]


def _scale(image: np.ndarray, factor: float) -> np.ndarray:
    from PIL import Image

    if abs(factor - 1.0) < 1e-6:
        return image
    pil = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode="L")
    new_w = max(1, int(round(WIDTH * factor)))
    new_h = max(1, int(round(HEIGHT * factor)))
    resized = np.asarray(pil.resize((new_w, new_h), Image.BILINEAR), dtype=np.float32)
    canvas = np.full((HEIGHT, WIDTH), float(resized.mean()), dtype=np.float32)
    src_y = max(0, (new_h - HEIGHT) // 2)
    src_x = max(0, (new_w - WIDTH) // 2)
    dst_y = max(0, (HEIGHT - new_h) // 2)
    dst_x = max(0, (WIDTH - new_w) // 2)
    copy_h = min(HEIGHT, new_h)
    copy_w = min(WIDTH, new_w)
    canvas[dst_y : dst_y + copy_h, dst_x : dst_x + copy_w] = resized[
        src_y : src_y + copy_h, src_x : src_x + copy_w
    ]
    return canvas


def augment(image: np.ndarray, rng: random.Random) -> np.ndarray:
    out = np.array(image, dtype=np.float32, copy=True)
    if rng.random() < 0.5:
        out = np.fliplr(out)
    if rng.random() < 0.5:
        out = np.flipud(out)
    out = _scale(out, rng.uniform(0.95, 1.05))
    out = _shift(out, rng.randint(-2, 2), rng.randint(-2, 2))
    if rng.random() < 0.3:
        from PIL import Image, ImageFilter

        pil = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="L")
        out = np.asarray(pil.filter(ImageFilter.GaussianBlur(radius=0.6)), dtype=np.float32)
    out = out + rng.gauss(0.0, 1.5)
    return out.astype(np.float32)


def build_model():
    import torch.nn as nn
    from torchvision.models import resnet18

    model = resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, len(LABELS))
    return model


class CropDataset:
    def __init__(self, images: list[np.ndarray], labels: list[int], train: bool, seed: int):
        self.images = images
        self.labels = labels
        self.train = train
        self.seed = seed

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        import torch

        image = self.images[index]
        if self.train:
            rng = random.Random(self.seed + index * 1000003 + random.randint(0, 10**9))
            image = augment(image, rng)
        tensor = torch.from_numpy(normalise_crop(image)[None, ...].copy())
        return tensor, self.labels[index]


def _load_arrays(root: str, rows: list[dict]) -> tuple[list[np.ndarray], list[int]]:
    images = [load_gray(root, row["path"]) for row in rows]
    labels = [LABEL_TO_IDX[row["label"]] for row in rows]
    return images, labels


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def _evaluate(model, loader, device):
    import torch

    model.eval()
    logits_all = []
    labels_all = []
    with torch.no_grad():
        for crops, labels in loader:
            crops = crops.to(device, non_blocking=True)
            logits = model(crops)
            logits_all.append(logits.float().cpu().numpy())
            labels_all.append(labels.numpy())
    logits = np.concatenate(logits_all, axis=0)
    labels = np.concatenate(labels_all, axis=0)
    pred = logits.argmax(axis=1)
    acc = float((pred == labels).mean())
    f1 = _macro_f1(labels, pred)
    return acc, f1, logits, labels, pred


def _train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    import torch

    model.train()
    total_loss = 0.0
    n = 0
    use_amp = device.type == "cuda"
    for crops, labels in loader:
        crops = crops.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(crops)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        batch = int(labels.size(0))
        total_loss += float(loss.item()) * batch
        n += batch
    return total_loss / max(n, 1)


def _is_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "cuda out of memory" in text


def train_loop(split: dict, root: str, batch_size: int, epochs: int, patience: int):
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} batch={batch_size}", flush=True)

    train_images, train_labels = _load_arrays(root, split["train"])
    val_images, val_labels = _load_arrays(root, split["val"])

    counts = Counter(train_labels)
    weights = [1.0 / (counts[label] ** 0.5) for label in train_labels]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_labels), replacement=True)

    train_ds = CropDataset(train_images, train_labels, train=True, seed=SEED)
    val_ds = CropDataset(val_images, val_labels, train=False, seed=SEED)

    def make_loaders(bs: int):
        train_loader = DataLoader(
            train_ds, batch_size=bs, sampler=sampler, num_workers=0, pin_memory=device.type == "cuda"
        )
        val_loader = DataLoader(
            val_ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=device.type == "cuda"
        )
        return train_loader, val_loader

    model = build_model().to(device)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_f1 = -1.0
    best_state = None
    stale = 0
    history = []
    current_bs = batch_size

    epoch = 0
    while epoch < epochs:
        train_loader, val_loader = make_loaders(current_bs)
        started = time.time()
        try:
            loss = _train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        except RuntimeError as exc:
            if device.type == "cuda" and _is_oom(exc) and current_bs > 1:
                torch.cuda.empty_cache()
                current_bs = max(1, current_bs // 2)
                print(f"OOM: reducing batch size to {current_bs}", flush=True)
                continue
            raise
        val_acc, val_f1, *_ = _evaluate(model, val_loader, device)
        scheduler.step()
        history.append(
            {
                "epoch": epoch + 1,
                "loss": loss,
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
                "batch": current_bs,
                "seconds": time.time() - started,
            }
        )
        print(
            f"epoch {epoch + 1:02d} loss={loss:.4f} val_acc={val_acc:.4f} "
            f"val_macro_f1={val_f1:.4f} batch={current_bs} {history[-1]['seconds']:.1f}s",
            flush=True,
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"early stop after {patience} epochs without better val macro-F1", flush=True)
                break
        epoch += 1

    if best_state is None:
        raise RuntimeError("Training produced no checkpoint")
    model.load_state_dict(best_state)
    model.to(device)
    return model, device, history, best_f1, current_bs


def export_onnx(model, path: str) -> None:
    import torch

    model = model.cpu().eval()
    dummy = torch.zeros(1, 1, HEIGHT, WIDTH, dtype=torch.float32)
    kwargs = dict(
        input_names=["crops"],
        output_names=["logits"],
        dynamic_axes={"crops": {0: "N"}, "logits": {0: "N"}},
        opset_version=17,
    )
    try:
        torch.onnx.export(model, dummy, path, dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, path, **kwargs)


def check_onnx(model, onnx_path: str, images: list[np.ndarray], count: int = 256) -> float:
    import onnxruntime as ort
    import torch

    n = min(count, len(images))
    crops = np.stack([normalise_crop(images[i])[None, ...] for i in range(n)], axis=0).astype(np.float32)
    model = model.cpu().eval()
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(crops)).numpy()
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    onnx_logits = session.run(["logits"], {"crops": crops})[0]
    max_diff = float(np.max(np.abs(torch_logits - onnx_logits)))
    return max_diff


def test_metrics(model, device, images: list[np.ndarray], labels: list[int]) -> dict:
    import torch
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
        precision_score,
        recall_score,
    )
    from torch.utils.data import DataLoader

    ds = CropDataset(images, labels, train=False, seed=SEED)
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=0)
    acc, macro, logits, y_true, y_pred = _evaluate(model, loader, device)
    precision, recall, _, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(LABELS))), zero_division=0
    )
    per_class = {
        LABELS[i]: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "support": int(support[i]),
        }
        for i in range(len(LABELS))
    }
    normal = LABEL_TO_IDX["No-Anomaly"]
    y_true_bin = (y_true != normal).astype(np.int32)
    y_pred_bin = (y_pred != normal).astype(np.int32)
    anomaly = {
        "precision": float(precision_score(y_true_bin, y_pred_bin, zero_division=0)),
        "recall": float(recall_score(y_true_bin, y_pred_bin, zero_division=0)),
        "f1": float(f1_score(y_true_bin, y_pred_bin, zero_division=0)),
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(macro),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS)))).tolist(),
        "anomaly_vs_normal": anomaly,
        "logits": logits,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train the solar fault ResNet-18")
    parser.add_argument("--data", default=DATA_ROOT)
    parser.add_argument("--split", default=SPLIT_PATH)
    parser.add_argument("--out", default=MODEL_DIR)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    import torch

    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    items = load_metadata(args.data)
    if len(items) != 20000:
        print(f"warning: expected 20000 images, found {len(items)}", flush=True)
    split = make_split(items, seed=args.seed)
    write_split(split, args.split)
    print(
        f"split train={split['sizes']['train']} val={split['sizes']['val']} test={split['sizes']['test']}",
        flush=True,
    )

    model, device, history, best_val_f1, batch_used = train_loop(
        split, args.data, args.batch, args.epochs, args.patience
    )

    test_images, test_labels = _load_arrays(args.data, split["test"])
    metrics = test_metrics(model, device, test_images, test_labels)

    os.makedirs(args.out, exist_ok=True)
    onnx_path = os.path.join(args.out, "defect.onnx")
    labels_path = os.path.join(args.out, "labels.json")
    metrics_path = os.path.join(args.out, "metrics.json")
    ckpt_path = os.path.join(args.out, "defect.pt")

    torch.save({"state_dict": model.cpu().state_dict(), "labels": LABELS}, ckpt_path)
    export_onnx(model, onnx_path)
    max_diff = check_onnx(model, onnx_path, test_images, count=256)
    print(f"onnx vs pytorch max abs logit diff on 256 test crops: {max_diff:.6g}", flush=True)
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX logits differ from PyTorch by {max_diff}, limit 1e-3")

    with open(labels_path, "w", encoding="utf-8") as handle:
        json.dump(LABELS, handle)
        handle.write("\n")

    digest = _sha256(onnx_path)
    payload = {
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "per_class": metrics["per_class"],
        "confusion_matrix": metrics["confusion_matrix"],
        "anomaly_vs_normal": metrics["anomaly_vs_normal"],
        "seed": args.seed,
        "split_sizes": split["sizes"],
        "onnx_sha256": digest,
        "best_val_macro_f1": best_val_f1,
        "batch_size": batch_used,
        "epochs_ran": len(history),
        "onnx_max_abs_diff": max_diff,
        "labels": LABELS,
    }
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")

    print(json.dumps({k: payload[k] for k in ("accuracy", "macro_f1", "anomaly_vs_normal", "split_sizes", "onnx_sha256", "onnx_max_abs_diff")}, indent=2), flush=True)
    floor_ok = payload["accuracy"] >= 0.75 and payload["anomaly_vs_normal"]["f1"] >= 0.88
    if not floor_ok:
        print(
            "FLOOR MISSED: "
            f"accuracy={payload['accuracy']:.4f} (need 0.75) "
            f"anomaly_f1={payload['anomaly_vs_normal']['f1']:.4f} (need 0.88)",
            flush=True,
        )


if __name__ == "__main__":
    main()
