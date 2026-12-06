import shutil
import yaml
import cv2
import glob
import random
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from collections import Counter
from ultralytics import YOLO

def main():
    assert torch.cuda.is_available(), "CUDA GPU not detected! Reinstall PyTorch with CUDA support."
    print(f"Training on GPU: {torch.cuda.get_device_name(0)}")

        # 1. Auto-locate dataset folder containing 'train/images' anywhere inside ml/data
        # 1. Point to the root data/industrial-hazard folder
    base_dir = Path(__file__).resolve().parent
    dataset_dir = base_dir.parent / "data" / "industrial-hazard"
    assert (dataset_dir / "train" / "images").exists(), f"Missing train/images in {dataset_dir}"
    print(f"Found dataset at: {dataset_dir}")



    val_folder = "valid" if (dataset_dir / "valid").exists() else "val"

    # 2. Generate clean data.yaml
    data_cfg = {
        "path": str(dataset_dir.resolve()),
        "train": "train/images",
        "val": f"{val_folder}/images",
        "nc": 5,
        "names": ["Chemical Leak", "Fire", "No Helmet", "Smoke", "Water Leak"]
    }
    if (dataset_dir / "test" / "images").exists():
        data_cfg["test"] = "test/images"

    yaml_path = dataset_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.safe_dump(data_cfg, f)

    # 3. Preprocess: Verify class IDs & remove corrupt images
    class_names = data_cfg["names"]
    max_cls_found = -1
    for split in ["train", val_folder, "test"]:
        lbl_dir = dataset_dir / split / "labels"
        if lbl_dir.exists():
            for lbl_path in lbl_dir.glob("*.txt"):
                for line in lbl_path.read_text().strip().splitlines():
                    parts = line.split()
                    if len(parts) == 5:
                        max_cls_found = max(max_cls_found, int(parts[0]))

    if max_cls_found + 1 > len(class_names):
        class_names = [f"hazard_{i}" for i in range(max_cls_found + 1)]
        data_cfg["nc"] = len(class_names)
        data_cfg["names"] = class_names
        with open(yaml_path, "w") as f:
            yaml.safe_dump(data_cfg, f)

    for split in ["train", val_folder, "test"]:
        img_dir = dataset_dir / split / "images"
        lbl_dir = dataset_dir / split / "labels"
        if not img_dir.exists():
            continue

        removed = 0
        counts = Counter()
        for img_path in list(img_dir.glob("*.*")):
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            img = cv2.imread(str(img_path))
            if img is None or not lbl_path.exists():
                img_path.unlink(missing_ok=True)
                lbl_path.unlink(missing_ok=True)
                removed += 1
                continue

            valid_lines = []
            for line in lbl_path.read_text().strip().splitlines():
                parts = line.split()
                if len(parts) == 5:
                    cls_id = int(parts[0])
                    coords = [float(x) for x in parts[1:]]
                    if 0 <= cls_id < len(class_names) and all(0.0 <= c <= 1.0 for c in coords):
                        valid_lines.append(line)
                        counts[class_names[cls_id]] += 1
            lbl_path.write_text("\n".join(valid_lines))

        print(f"[{split.upper()}] Valid: {len(list(img_dir.glob('*.*')))} | Removed: {removed} | Labels: {dict(counts)}")

    # 4. Train YOLO11 on RTX 3060 (Windows requires workers=2 or 4)
    runs_dir = base_dir / "runs"
    model = YOLO("yolo11s.pt")
    model.train(
        data=str(yaml_path),
        epochs=60,
        patience=15,
        imgsz=640,
        batch=16,           # Safe for 12GB RTX 3060 (~5-6GB VRAM used)
        workers=2,          # Prevents Windows multiprocessing errors
        device=0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        mixup=0.1,
        close_mosaic=10,
        project=str(runs_dir),
        name="hazard_yolo11s"
    )

    # 5. Evaluate & Save Outputs to ml/models/ and ml/eval/results/
    best_weights = runs_dir / "hazard_yolo11s" / "weights" / "best.pt"
    trained_model = YOLO(str(best_weights))

    metrics = trained_model.val(data=str(yaml_path), workers=2)
    print("\n--- Final Validation Metrics ---")
    print(f"mAP@50:    {metrics.box.map50:.4f}")
    print(f"mAP@50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")

    # Copy best.pt to ml/models/best.pt
    models_dir = base_dir / "models"
    models_dir.mkdir(exist_ok=True)
    shutil.copy(best_weights, models_dir / "best.pt")
    shutil.copy(yaml_path, models_dir / "data.yaml")

    # Save visual test grid & charts to ml/eval/results/
    eval_dir = base_dir / "eval" / "results"
    eval_dir.mkdir(parents=True, exist_ok=True)

    test_split = "test" if (dataset_dir / "test" / "images").exists() else val_folder
    sample_images = random.sample(glob.glob(f"{dataset_dir}/{test_split}/images/*.*"), min(4, len(glob.glob(f"{dataset_dir}/{test_split}/images/*.*"))))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, img_file in zip(axes.flatten(), sample_images):
        preds = trained_model.predict(source=img_file, conf=0.35, verbose=False)
        ax.imshow(preds[0].plot()[:, :, ::-1])
        ax.set_title(Path(img_file).name)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(eval_dir / "vision_test_predictions.png", dpi=150)
    for chart in ["results.png", "confusion_matrix.png"]:
        src = runs_dir / "hazard_yolo11s" / chart
        if src.exists():
            shutil.copy(src, eval_dir / f"vision_{chart}")

    print(f"\nDone! Model saved to: {models_dir / 'best.pt'}")

if __name__ == "__main__":
    main()
