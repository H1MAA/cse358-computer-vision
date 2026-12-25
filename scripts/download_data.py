"""Download the Pets Facial Expression dataset from Kaggle into data/pets/.

Dataset: "Pet's Facial Expression Image Dataset" by Ansh Tanwar,
https://www.kaggle.com/datasets/anshtanwar/pets-facial-expression-dataset
(CC BY 4.0, about 40 MB). The images are not stored in this repository.

Needs the Kaggle CLI (`pip install kaggle`) and an API token in
~/.kaggle/kaggle.json (see https://www.kaggle.com/docs/api).
"""
import os
import subprocess
import sys

DATASET = "anshtanwar/pets-facial-expression-dataset"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    out = os.path.join(ROOT, "data", "pets")
    os.makedirs(out, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d", DATASET, "-p", out, "--unzip"]
    print(" ".join(cmd))
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
