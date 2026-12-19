"""
Демонстрация: берём обученную модель (best.pt) и прогоняем на нескольких
валидационных фото — сохраняем размеченные картинки с рамкой вокруг найденной
подписи, чтобы визуально показать, что модель реально что-то нашла.
"""

from pathlib import Path
import shutil

from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent
BEST_WEIGHTS = PROJECT_DIR / "runs" / "signature_yolov8n" / "weights" / "best.pt"
VAL_IMAGES_DIR = Path("<PROJECTS_DIR>/datasets/signature/images/val")
OUT_DIR = PROJECT_DIR / "demo_results"


def main():
    if not BEST_WEIGHTS.exists():
        raise SystemExit(f"Не найдены обученные веса: {BEST_WEIGHTS}. Сначала запусти train.py")

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    model = YOLO(str(BEST_WEIGHTS))

    sample_images = sorted(VAL_IMAGES_DIR.glob("*.*"))[:8]
    if not sample_images:
        raise SystemExit(f"Не найдены картинки в {VAL_IMAGES_DIR}")

    results = model.predict(
        source=[str(p) for p in sample_images],
        save=True,
        project=str(PROJECT_DIR),
        name="demo_results",
        exist_ok=True,
        conf=0.25,
    )

    for r in results:
        n_found = len(r.boxes)
        print(f"{Path(r.path).name}: найдено подписей — {n_found}")

    print(f"\nРазмеченные картинки сохранены в: {OUT_DIR}")


if __name__ == "__main__":
    main()
