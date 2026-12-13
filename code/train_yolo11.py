import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", default="yolo11n_illegal_parking_e15")
    parser.add_argument("--data", type=Path, default=ROOT / "data.yaml")
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Dataset YAML not found: {args.data}. See README.md for setup.")

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(args.data.resolve()),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        project=str(args.project.resolve()),
        name=args.name,
        patience=8,
        seed=42,
        workers=0,
        pretrained=True,
        cache=False,
    )


if __name__ == "__main__":
    main()
