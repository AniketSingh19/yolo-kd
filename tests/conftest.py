import cv2
import numpy as np
import pytest
import yaml


def _make_split(root, name, n, rng):
    img_dir, lbl_dir = root / "images" / name, root / "labels" / name
    img_dir.mkdir(parents=True), lbl_dir.mkdir(parents=True)
    for i in range(n):
        img = rng.integers(0, 40, (128, 128, 3), dtype=np.uint8)
        lines = []
        for _ in range(rng.integers(1, 4)):
            cls = int(rng.integers(0, 2))
            w, h = int(rng.integers(24, 56)), int(rng.integers(24, 56))
            x, y = int(rng.integers(0, 128 - w)), int(rng.integers(0, 128 - h))
            img[y:y + h, x:x + w] = (200, 40, 40) if cls == 0 else (40, 200, 40)
            lines.append(f"{cls} {(x + w / 2) / 128:.5f} {(y + h / 2) / 128:.5f} {w / 128:.5f} {h / 128:.5f}")
        cv2.imwrite(str(img_dir / f"{i}.jpg"), img)
        (lbl_dir / f"{i}.txt").write_text("\n".join(lines))


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory):
    """16 train / 8 val synthetic 128px images, 2 classes. No downloads needed."""
    root = tmp_path_factory.mktemp("tinyds")
    rng = np.random.default_rng(0)
    _make_split(root, "train", 16, rng)
    _make_split(root, "val", 8, rng)
    cfg = {"path": str(root), "train": "images/train", "val": "images/val", "names": {0: "red", 1: "green"}}
    p = root / "data.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)
