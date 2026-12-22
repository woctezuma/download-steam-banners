# Download Steam Banners

[![Build status][build-image]][build]
[![Code coverage][codecov-image]][codecov]
[![Code Quality][codacy-image]][codacy]

This repository contains Python code to download Steam store images and retrieve games with similar store banners.

![Similar banners with cosine similarity and average pooling](https://github.com/woctezuma/download-steam-banners/wiki/img/LVUG4Gb.png)

## Requirements

- Python 3.12.
- On Debian or Ubuntu, the OpenCV runtime libraries:

```bash
sudo apt-get update
sudo apt-get install --yes libgl1 libglib2.0-0
```

## Setup

Create and activate a virtual environment, then install the core dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

The core dependencies support downloading, resizing, image hashes, and ORB features. MobileNet feature extraction is optional and uses Keras 3 with TensorFlow:

```bash
python -m pip install -r requirements-ml.txt
```

## Input data

A data snapshot from February 2019 is available in [`download-steam-banners-data`](https://github.com/woctezuma/download-steam-banners-data).

To download your own images, first obtain app details with [`steam-api`](https://github.com/woctezuma/steam-api). The downloader expects this layout by default:

```text
data/
├── successful_appIDs.txt
└── appdetails/
    ├── appID_620.json
    ├── appID_730.json
    └── ...
```

`successful_appIDs.txt` contains one numeric Steam appID per line. Each app-details JSON file contains fields such as `type`, `header_image`, `background`, and `screenshots`.

## Quickstart

### 1. Download banners

```bash
python download_steam_banners.py --input-dir data --output-dir data
```

Existing images are skipped. Downloads use five concurrent requests by default, a 30-second timeout, and two retries for temporary network or server failures. Completed responses are written to `.part` files and atomically renamed to `.jpg`.

Useful options include:

```bash
python download_steam_banners.py \
  --input-dir data \
  --output-dir data \
  --concurrency 8 \
  --timeout 60 \
  --retries 3
```

Run `python download_steam_banners.py --help` for all options. The command exits with a nonzero status if any requested download fails.

### 2. Resize banners

```bash
python batch_resize_images.py
```

This reads `data/*.jpg` and writes 128×128 images to `128x128/`.

### 3. Build a MobileNet index and retrieve similar games

Install `requirements-ml.txt` first, then run:

```bash
python build_feature_index.py
python retrieve_similar_features.py
```

The first command reads `128x128/` and writes feature arrays to `features/`. The second compares query banners with that index. The default query list is obtained through SteamSpy, and the first model run downloads the MobileNet weights.

## Other image types

Download thumbnails, full screenshots, or background images with:

```bash
python download_steam_banners.py --image-type screenshot --screenshot-index 0
python download_steam_banners.py --image-type screenshot --screenshot-index 0 --full-screenshot
python download_steam_banners.py --image-type background
```

Screenshots and backgrounds are written to separate subdirectories under the output directory.

## Alternative image matching

Image hashes are useful for detecting duplicates:

```bash
python build_search_index.py
```

This reads `data/*.jpg` and writes hash indexes to `hash/`. See `retrieve_similar_banners.py` for hash-based queries.

ORB descriptors do not require the optional MobileNet dependencies. See `build_feature_index.py` and `retrieve_similar_features.py` for ORB-based feature extraction and retrieval. Keras is imported only when neural features are requested.

For neural features, `retrieve_similar_features.py` supports cosine similarity or Minkowski distance and concatenation, average pooling, or maximum pooling. Cosine similarity avoids unstable matches from feature vectors with norms close to zero.

## Tests

Install the test tools and run the offline test suite:

```bash
python -m pip install flake8 pytest pytest-cov
pytest tests.py
flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
```

The tests use temporary directories and mocked HTTP responses; they do not download Steam data or MobileNet weights.

## Results

Example results obtained with MobileNet are available on the [project wiki](https://github.com/woctezuma/download-steam-banners/wiki). The wiki also describes how [`find_unique_games.py`](find_unique_games.py) highlights games whose closest banner similarity falls below a threshold.

Image hashes are mostly useful for duplicate detection. ORB descriptors and neural features can be compared with `retrieve_similar_features.py`.

## References

- [`match-steam-banners`](https://github.com/woctezuma/match-steam-banners): retrieve similar Steam banners using MobileNet v3.
- [`download-steam-screenshots`](https://github.com/woctezuma/download-steam-screenshots): retrieve similar Steam screenshots.
- [The unreasonable effectiveness of deep features as a perceptual metric](https://github.com/richzhang/PerceptualSimilarity).
- [`imagehash`](https://github.com/JohannesBuchner/imagehash).
- [`artificio`](https://github.com/ankonzoid/artificio): another image-similarity project.

<!-- Definitions -->

[build]: <https://github.com/woctezuma/download-steam-banners/actions>
[build-image]: <https://github.com/woctezuma/download-steam-banners/workflows/Python package/badge.svg?branch=master>

[codecov]: <https://codecov.io/gh/woctezuma/download-steam-banners>
[codecov-image]: <https://codecov.io/gh/woctezuma/download-steam-banners/branch/master/graph/badge.svg>

[codacy]: <https://app.codacy.com/gh/woctezuma/download-steam-banners>
[codacy-image]: <https://api.codacy.com/project/badge/Grade/c3ff7d48630544209f3adf29b03e1048>
