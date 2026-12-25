"""Download COCO val2017 images (about 780 MB) and annotations (about 240 MB) into data/coco/.

COCO images are from Flickr under their own licences; the annotations are
CC BY 4.0 (https://cocodataset.org/#termsofuse). Nothing is stored in this
repository.
"""
import os
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = [
    "http://images.cocodataset.org/zips/val2017.zip",
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
]


def main():
    out = os.path.join(ROOT, "data", "coco")
    os.makedirs(out, exist_ok=True)
    for url in FILES:
        path = os.path.join(out, os.path.basename(url))
        if not os.path.exists(path):
            print("downloading", url)
            urllib.request.urlretrieve(url, path)
        with zipfile.ZipFile(path) as z:
            z.extractall(out)
        print("extracted", path)


if __name__ == "__main__":
    main()
