# Grasp Heatmap Starter

## Dataset layout
```text
dataset/
  train/
    rgb/
    depth/
    target/
    target_npy/      # optional
    overlays/        # optional
    train.txt
  val/
    rgb/
    depth/
    target/
    target_npy/      # optional
    overlays/        # optional
    val.txt
  test/
    rgb/
    depth/
    target/
    target_npy/      # optional
    overlays/        # optional
    test.txt
```

Each manifest line:
```text
<rgb_rel> <depth_rel> <target_rel>
```

Example:
```text
rgb/000001.png depth/000001.png target/000001.png
```

### Loading behavior
- RGB: read as uint8 HxWx3
- Depth: read as uint16 HxW, converted to float32, divided by `depth_scale`
- Target PNG: read as uint16 HxW and divided by 65535
- Optional target NPY: read as float32 in [0,1]

## Main files
- `config.py` — settings
- `dataset.py` — train/val/test dataset loader
- `data.py` — train/val loaders
- `preprocessing.py` — target shaping
- `model.py` — network
- `losses.py` — loss
- `visualization.py` — debug images
- `engine.py` — train/eval loops
- `overfit_debug.py` — one-sample sanity check
- `train.py` — full training
- `infer.py` — single-image inference
