"""Train YOLOv8m with the settings recorded in notebooks/01_model_training.ipynb."""

import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="path to the dataset data.yaml")
    parser.add_argument("--device", default="0", choices=["0"], help="CUDA GPU index (CPU fallback is disabled)")
    args = parser.parse_args()

    model = YOLO("yolov8m.pt")  # COCO-pretrained, downloaded by Ultralytics
    model.train(data=args.data, epochs=120, imgsz=640, batch=8, device=args.device)


if __name__ == "__main__":
    main()
