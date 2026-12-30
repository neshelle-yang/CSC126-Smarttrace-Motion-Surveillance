"""Train and evaluate YOLOv8n. Run in Google Colab with a GPU."""
import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="path to the dataset's data.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    model = YOLO("yolov8n.pt")  # pretrained, smallest and fastest variant
    model.train(
        data=args.data, epochs=args.epochs, imgsz=640, batch=16, seed=42,
        # Augmentation suited to a fixed indoor security camera
        hsv_v=0.5,     # lighting changes
        degrees=5.0,   # slightly tilted camera
        scale=0.5,     # near and far people
        fliplr=0.5,    # people facing either direction
    )

    best = YOLO(model.trainer.best)
    metrics = best.val(data=args.data)
    print(f"Precision: {metrics.box.mp:.3f}")
    print(f"Recall:    {metrics.box.mr:.3f}")
    print(f"mAP50:     {metrics.box.map50:.3f}")
    print(f"mAP50-95:  {metrics.box.map:.3f}")
    print(f"Inference: {metrics.speed['inference']:.1f} ms per image")
    print(f"Weights:   {model.trainer.best}")


if __name__ == "__main__":
    main()
