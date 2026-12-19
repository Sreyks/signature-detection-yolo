"""
Исследовательский эксперимент: дообучение YOLOv8n на задаче детекции подписи
в документе (официальный маленький датасет Ultralytics "signature").

Идея простая: у нас уже есть проект ЗНАК (репозиторий znak), который вырезает
подпись/печать с фото пользователя вручную заданной логикой (OpenCV + rembg,
без обучаемой модели). Здесь мы проверяем другой подход — учим саму нейросеть
находить подпись на фото документа (bounding box), а не вырезать её готовым
алгоритмом. Датасет и предобученные веса — чужие (Ultralytics/COCO), веса
после дообучения — наши собственные, обученные под конкретную задачу.
"""

from pathlib import Path
import json
import time

import torch
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parent


LAST_CHECKPOINT = PROJECT_DIR / "runs" / "signature_yolov8n" / "weights" / "last.pt"


def main():
    device = 0 if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Устройство для обучения: {gpu_name}")

    t0 = time.time()

    if LAST_CHECKPOINT.exists():
        # процесс уже начинал обучение раньше и был прерван (закрытие сессии,
        # выключение ПК и т.п.) — продолжаем с сохранённого чекпоинта, а не с нуля
        print(f"Найден чекпоинт {LAST_CHECKPOINT} — продолжаю обучение с него")
        model = YOLO(str(LAST_CHECKPOINT))
        results = model.train(resume=True)
    else:
        model = YOLO("yolov8n.pt")  # предобученные веса COCO — точка старта (transfer learning)
        results = model.train(
            data="signature.yaml",   # официальный датасет Ultralytics: 143 train / 35 val фото
            epochs=60,
            imgsz=640,
            batch=8,
            patience=15,             # ранняя остановка, если 15 эпох без улучшения
            project=str(PROJECT_DIR / "runs"),
            name="signature_yolov8n",
            exist_ok=True,
            device=device,
            seed=0,
            verbose=True,
        )
    train_seconds = time.time() - t0

    # финальная валидация лучших весов
    best_weights = PROJECT_DIR / "runs" / "signature_yolov8n" / "weights" / "best.pt"
    val_model = YOLO(str(best_weights))
    metrics = val_model.val(data="signature.yaml")

    summary = {
        "device": gpu_name,
        "train_seconds": round(train_seconds, 1),
        "epochs_run": results.epoch + 1 if hasattr(results, "epoch") else None,
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "best_weights": str(best_weights),
    }

    out_path = PROJECT_DIR / "runs" / "summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== ИТОГ ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
