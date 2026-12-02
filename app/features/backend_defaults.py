"""Feature-backend defaults shared by the real-video entry points."""

import argparse
from pathlib import Path

DEFAULT_APPEARANCE_BACKEND = "vit"
DEFAULT_OCR_BACKEND = "ebqwen"


def add_feature_backend_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--appearance-backend",
        choices=("osnet", "vit", "vit512"),
        default=DEFAULT_APPEARANCE_BACKEND,
    )
    parser.add_argument("--weights-path", type=Path, default=None)
    parser.add_argument(
        "--ocr-backend", choices=("easyocr", "parseq", "ebqwen"), default=DEFAULT_OCR_BACKEND
    )
    parser.add_argument("--ocr-weights-path", type=Path, default=None)
