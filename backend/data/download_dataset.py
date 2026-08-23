# Requires a Kaggle API token (kaggle.json) placed in ~/.kaggle/ or set via
# environment variables KAGGLE_USERNAME and KAGGLE_KEY.
# Get this from your Kaggle account settings > API > Create New Token.

"""Download the Employees Stress Level dataset from Kaggle into backend/data/raw/.

Usage (project venv activated):
    python download_dataset.py
"""

from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

DATASET_SLUG = "chanchalagorale/employees-stress-level-dataset"
RAW_DIR = Path(__file__).resolve().parent / "raw"


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    api = KaggleApi()
    api.authenticate()

    print(f"Downloading '{DATASET_SLUG}' from Kaggle...")
    api.dataset_download_files(DATASET_SLUG, path=str(RAW_DIR), unzip=True)

    print("Downloaded files:")
    for file_path in sorted(RAW_DIR.iterdir()):
        if file_path.is_file() and not file_path.name.startswith("."):
            print(f"  {file_path.relative_to(RAW_DIR.parent)}")


if __name__ == "__main__":
    main()
