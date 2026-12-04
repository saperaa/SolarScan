# Data

Raw data is **not** committed. Expected layout after download:

```
data/
├── raw/PVEL-AD/          # extracted images (git-ignored)
│   └── PVELAD/EL2021/
│       ├── trainval/JPEGImages/, trainval/Annotations/
│       └── test/JPEGImages/, test/Annotations/
└── splits/               # committed: dev.txt and test.txt (image IDs), created in Week 10
```

## How to get PVEL-AD

Access requires a hand-signed request form with institutional emails; see
[`docs/dataset_card.md`](../docs/dataset_card.md#access-procedure-action-for-the-team-lead).
After access is granted, download from the link the authors send and extract the images into
`data/raw/PVEL-AD/`. The main image archive ships `test/Annotations/` empty. The authors
provide test labels separately as `test_annotation.rar`; extract its XML files into
`PVELAD/EL2021/test/Annotations/` alongside the test JPEGs. Keep this archive separate from
the repository: raw images and annotations are git-ignored.

## Splits

`data/splits/dev.txt` contains 3,150 IDs selected from the 4,500 trainval pairs with
`src.data.make_split(dev_fraction=0.7, seed=0)`. IDs are sorted in the manifest after
selection for a stable diff. It must not be regenerated.

Use `src.data.save_split(dev_ids, test_ids, out_dir)` to write one ID per line in sorted order
and return the SHA-256 of the exact `test.txt` bytes. It refuses to overwrite an existing
manifest. Both manifests are locked; do not regenerate them. Never use test results for tuning,
and do not open test images or labels before the single final run in Phase 5.

| File | Source | SHA-256 | Count | Created |
|------|--------|---------|------:|---------|
| dev.txt | trainval, seed 0, dev fraction 0.7 | `02c8a05de5281d5deb55534bbb1cfb1265d4b8495b6c3c23f0d0fd9e58f0ca5e` | 3,150 | 2026-11-26 |
| test.txt | PVEL-AD external test set (19,150 IDs), seed 0, sample 1,000 | `5daff9fbce72faa23d7532febff1aba875395ed492dea89ef1cf5929af168fa4` | 1,000 | 2026-11-26 |

## Locking the test sample (run once)

```
python -m src.lock_test_split --image-dir <external test JPEGImages> \
    --annotation-dir <external test XMLs> --size 1000 --seed 0
```

This was run once against the 19,150 external test image/XML pairs to create the locked
manifest above. Do not rerun it or overwrite `test.txt`. The split command samples filenames;
it does not open image pixels or annotation contents.
