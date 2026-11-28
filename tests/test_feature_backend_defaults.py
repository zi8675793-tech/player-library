from argparse import ArgumentParser

import pytest

from app.features.backend_defaults import add_feature_backend_arguments


@pytest.mark.parametrize(
    ("overrides", "appearance", "ocr"),
    [
        ([], "vit", "parseq"),
        (["--appearance-backend", "osnet", "--ocr-backend", "easyocr"], "osnet", "easyocr"),
        (["--ocr-backend", "ebqwen"], "vit", "ebqwen"),
    ],
)
def test_shared_video_backend_arguments(overrides, appearance, ocr):
    parser = ArgumentParser()
    add_feature_backend_arguments(parser)
    args = parser.parse_args(overrides)

    assert (args.appearance_backend, args.ocr_backend) == (appearance, ocr)
