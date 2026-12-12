import argparse
from pathlib import Path


def check_cub_dataset(data_dir: Path) -> None:
    required_files = [
        "images.txt",
        "image_class_labels.txt",
        "train_test_split.txt",
        "bounding_boxes.txt",
    ]
    images_dir = data_dir / "images"

    print(f"Checking dataset directory: {data_dir}")
    print(f"Images folder exists: {images_dir.exists()}")

    for fname in required_files:
        fpath = data_dir / fname
        if not fpath.exists():
            print(f"[MISSING] {fname}")
            continue
        lines = fpath.read_text(encoding="utf-8", errors="ignore").splitlines()
        non_empty = [ln for ln in lines if ln.strip()]
        print(f"[OK] {fname}: {len(non_empty)} non-empty lines")


def check_error_target(test_top1_acc: float, target_error: float = 0.25) -> None:
    achieved_error = 1.0 - test_top1_acc
    met = achieved_error <= target_error
    print(
        f"Test Top-1 Acc: {test_top1_acc:.4f} | Achieved Error: "
        f"{achieved_error:.4f} | Target (<= {target_error:.2f}) Met: {met}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify CUB-200-2011 dataset and target error rate."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=False,
        help="Path to CUB_200_2011 folder",
    )
    parser.add_argument("--acc", type=float, default=0.0133, help="Test Top-1 accuracy")
    parser.add_argument(
        "--target-error", type=float, default=0.25, help="Target max error rate"
    )
    args = parser.parse_args()

    if args.data_dir:
        check_cub_dataset(args.data_dir)
    check_error_target(test_top1_acc=args.acc, target_error=args.target_error)


if __name__ == "__main__":
    main()
