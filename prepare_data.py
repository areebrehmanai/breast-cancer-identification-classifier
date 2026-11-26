"""Make a stratified 70 / 15 / 15 train / validation / test split and save it to splits.csv.

Stratified = every split keeps the same share of normal, benign and malignant images.
The split is fixed (seed 42) so every model is trained and tested on the same images.

    python prepare_data.py
"""

from collections import Counter

from sklearn.model_selection import train_test_split

from common import CLASSES, SPLIT_FILE, list_images


def main(seed=42):
    items = list_images()
    paths = [p for p, _ in items]
    labels = [y for _, y in items]
    print("all images:", len(items), dict(Counter(CLASSES[y] for y in labels)))

    # 70% train, then split the remaining 30% in half: 15% validation, 15% test.
    p_train, p_rest, y_train, y_rest = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=seed)
    p_val, p_test, y_val, y_test = train_test_split(
        p_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=seed)

    with open(SPLIT_FILE, "w") as f:
        f.write("path,label,split\n")
        for split, ps, ys in [("train", p_train, y_train), ("val", p_val, y_val), ("test", p_test, y_test)]:
            for p, y in zip(ps, ys):
                f.write(f"{p},{y},{split}\n")
            print(f"{split:5s}: {len(ps):3d}", dict(Counter(CLASSES[y] for y in ys)))
    print("saved", SPLIT_FILE)


if __name__ == "__main__":
    main()
