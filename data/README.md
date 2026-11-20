# Dataset preparation

Raw dataset images are intentionally not distributed in this repository. Obtain ExDark, DARK FACE, and the visible subset of LLVIP from their official providers and comply with their licenses.

`placeholders/` records the expected directory hierarchy using `.gitkeep` files. Copy or link prepared data into the corresponding locations; the placeholder files may remain in place.

Place the prepared datasets under:

```text
datasets/
├── exdark/
├── dark_face/
└── llvip_visible/
```

Each dataset directory is expected to contain `images/`, `Groundtruth/`, and `splits/` as appropriate. The paper's train and validation identifiers are retained under `data/splits/`. The test set is the remaining published evaluation partition described in the main README; it is never used for validation-guided representation selection.

NOD is not part of this paper release.

