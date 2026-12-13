import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", default="test_eval")
    parser.add_argument("--data", type=Path, default=ROOT / "data.yaml")
    parser.add_argument("--project", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Dataset YAML not found: {args.data}. See README.md for setup.")
    if not args.weights.is_file():
        parser.error(f"Checkpoint not found: {args.weights}")

    from ultralytics import YOLO

    model = YOLO(str(args.weights.resolve()))
    metrics = model.val(
        data=str(args.data.resolve()), split="test", imgsz=args.imgsz,
        device=args.device, project=str(args.project.resolve()), name=args.name,
    )
    print(metrics)


if __name__ == "__main__":
    main()
