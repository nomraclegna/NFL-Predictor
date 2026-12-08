import sys
from pathlib import Path


def main() -> None:
    """Invoke the pre-game CLI predictor from src/predict.py."""
    src_dir = Path(__file__).resolve().parent.parent
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from predict import main as predict_main

    predict_main()
