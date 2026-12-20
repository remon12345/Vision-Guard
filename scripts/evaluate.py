"""Validate trained weights with Ultralytics default thresholds."""

import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="models/best.pt")
    parser.add_argument("--data", required=True, help="path to the dataset data.yaml")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    args = parser.parse_args()

    metrics = YOLO(args.weights).val(data=args.data, split=args.split)
    print(f"precision={metrics.box.mp:.3f} recall={metrics.box.mr:.3f} "
          f"mAP50={metrics.box.map50:.3f} mAP50-95={metrics.box.map:.3f}")


if __name__ == "__main__":
    main()
