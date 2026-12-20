# Model weights

Weights are not committed. Place the trained file here as `models/best.pt`,
or change `person_weights` / `ppe_weights` in your config.

The model must expose these classes: `Hardhat`, `Mask`, `NO-Hardhat`,
`NO-Mask`, `NO-Safety Vest`, `Person`, `Safety Vest`.

## Identifying and evaluating a checkpoint

```bash
python scripts/inspect_weights.py path/to/a.pt path/to/b.pt   # same SHA-256 = same model
python scripts/evaluate.py --weights path/to/best.pt --data path/to/data.yaml
```

`evaluate.py` uses Ultralytics default validation settings and prints a
per-class table followed by overall precision, recall, mAP@50 and mAP@50-95.
Only load `.pt` files you trust.
