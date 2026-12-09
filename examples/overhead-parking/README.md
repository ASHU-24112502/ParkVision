# Overhead parking reference photo

These manual annotations match the supplied 586 × 900 photo. They mark 20 bays in ten rows, with the left bay first in each row. Twelve are occupied and eight are available. Bay edges obscured by vehicles were estimated from adjacent markings.

- `layout.json` is an editable layout for the supplied image and identical framing.
- `labels.json` is the ground truth for `evaluate.py`. Name the image `overhead.webp` when evaluating.
- `overhead.txt` contains YOLO labels in class order `car`, `space-empty`, `space-occupied`.

Keep this image and nearby frames out of the training split if you use this example to assess a new model.
