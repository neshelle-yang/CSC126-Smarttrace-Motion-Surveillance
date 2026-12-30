"""Run the trained model on your own new photos or videos."""
import argparse

from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--weights", default="best.pt")
parser.add_argument("--source", required=True, help="image, video, or folder")
args = parser.parse_args()

for result in YOLO(args.weights).predict(args.source, conf=0.4, save=True, stream=True):
    found = [f"{result.names[int(b.cls)]} {float(b.conf):.2f}" for b in result.boxes]
    print(result.path, found or "nothing detected")
