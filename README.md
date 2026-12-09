<<<<<<< HEAD
# ParkVision · Smart Parking Space Detection

## Run the local web app
Open PowerShell in the folder that contains `app.py`. For a fresh setup, install the dependencies in a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

From the same folder, load and check the configured checkpoints, then start ParkVision:

```powershell
.\.venv\Scripts\python.exe app.py --check-model
.\.venv\Scripts\python.exe app.py
```

If the dependencies are already installed in your active Python environment, run `python app.py --check-model` and `python app.py` directly. Confirm that the terminal prints the expected project folder, then open http://127.0.0.1:5000/. Keep the terminal open while testing.

If the page reports an older result format or startup says port 5000 is in use, stop the previous ParkVision server with **Ctrl+C** in its terminal. To find the listener when that terminal is unavailable, run:

```powershell
netstat -ano | Select-String ':5000'
```

The final column on the `LISTENING` line is the process ID. If you confirm it belongs to the previous ParkVision server, stop it with `Stop-Process -Id <PID>` using the actual ID. Start the current app and reload the page with **Ctrl+F5**. Open the localhost URL to use the dashboard so uploads reach Flask.

1. Upload a JPEG, PNG, WebP or AVIF image. ParkVision starts analysis on upload.
2. When parking bays are found, review the available and occupied counts. Green means available, red means occupied, and blue outlines mark cars detected by the trained parking model. Download the annotated PNG and per-space CSV.
3. Under **Edit layout**, click four outer corners to draw each bay. Completing a bay or loading a saved layout runs occupancy analysis automatically. **View result** opens the annotated image. Amber bays are Uncertain.
4. Save the layout JSON and reload it on another image from the same fixed camera and framing. A CCTV snapshot can be uploaded as a still image.

### Enable automatic parking-space detection

The workspace includes `parking_lot.pt` and `yolo11s.pt` next to `app.py`. For a copy missing the parking checkpoint, save the [parking-space YOLO checkpoint](https://huggingface.co/simahanyan/parking-lot-yolo26m/blob/main/weights/parking_lot.pt) as `parking_lot.pt` next to `app.py`. ParkVision selects `PARKVISION_MODEL` first, then a local `parking.pt`, then `PARKVISION_BAY_MODEL` if configured, then the bundled `parking_lot.pt`. Restart ParkVision and upload a photo to scan automatically. The model predicts rectangular bounds for vacant and occupied spaces. ParkVision highlights detected spaces and provides totals and per-bay results. If it has insufficient evidence of a parking area, it reports that and leaves totals blank. A difficult parking photo can also produce that result.

## Train and evaluate automatic parking recognition

### Source images and annotations

- **PKLot** has full-frame XML annotations for occupied and vacant bays. The publisher lists the 4.6 GB `PKLot.tar.gz` under CC BY 4.0. Use the XML contour or rotated rectangle to enclose each bay in an axis-aligned box. Add separately drawn vehicle boxes. [UFPR PKLot](https://web.inf.ufpr.br/vri/databases/parking-lot-database/)
- **MetaPKLot** publishes separate Cars and Spots JSON files plus PKLot and CNRPark-EXT images. Join by relative filename using each file's image table. Use the Cars `bbox` for class 0 and the Spots `bbox` for class 1 (empty) or 2 (occupied). Review the documented annotation region. Crop to a region with complete labels and translate and clip both sets of boxes, or complete annotations outside it manually. The published download is `hf download DSBD-Research/MetaPKLot-Dataset --repo-type dataset --local-dir MetaPKLot-Dataset`. [MetaPKLot download and schema](https://huggingface.co/datasets/DSBD-Research/MetaPKLot-Dataset)
- **CARPK** offers drone imagery from four lots with independent car boxes. The published archive is password-protected and limited to academic research. The authors email the password after receiving their EULA form. Select straight-down views and add both classes of bay labels. PUCPR+ overlaps PKLot, so omit those frames or keep the underlying lot in the same split. [CARPK download and access terms](https://lafi.github.io/LPN/)
- **Roads and close-ups** can be curated from COCO 2017, and aerial road scenes from VisDrone-DET. Use only visually reviewed scenes without bays and retain separate car boxes. VisDrone source category 4 is car. Other frames with visible bays need full bay annotation before inclusion. [COCO downloads](https://cocodataset.org/#download) ? [VisDrone downloads](https://github.com/VisDrone/VisDrone-Dataset#download) ? [VisDrone class mapping](https://docs.ultralytics.com/datasets/detect/visdrone/)

The source pages were verified. The workspace download proxy refused connections, so their archives have yet to be inspected locally. The five reference folders under `examples/` contain annotations and expected filenames. Supply the original photos separately for reference checks.

### Prepare grouped splits

Use full-scene, orientation-normalized JPEG, PNG or WebP images. YOLO rows use `class center_x center_y width height` normalized to the image dimensions. A parked car and its bay have two independently annotated boxes. For a COCO box `[x, y, w, h]`, the normalized row is `class (x+w/2)/W (y+h/2)/H w/W h/H` after clipping to the kept image. Use empty files for background images with zero target objects. Manually review a sample of overlays from each source, particularly partly visible bays, cars outside the annotation region, and negatives.

Create a JSON manifest with one group per physical lot across sources. When lot identity is unavailable, keep whole camera views, flight sequences or road captures together. Assign groups to splits before sampling frames. Keep the original reference photos and nearby frames out of the manifest. The following shows the manifest structure for one image:

```json
{
  "groups": {"lot-a": "train"},
  "images": [
    {"group": "lot-a", "scene": "overhead-parking", "image": "raw/frame.jpg", "labels": "raw/frame.txt"}
  ]
}
```

Use multi-view `parking`, straight-down `overhead-parking`, `road`, `close-up`, and `background` as scene tags. Each split needs all three classes, straight-down parking, roads with cars, and close-ups. Use independent overhead lots in all three splits. The preparer verifies readable images, label files, class IDs, geometry, and duplicate decoded images before it writes the YOLO YAML and evaluation index. It relies on the manifest curator to group near-duplicates and verify annotation completeness.

```powershell
.\.venv\Scripts\python.exe prepare_parking.py parking-manifest.json datasets\parking
```

### Training and checkpoint verification

For a CPU smoke run, use a small group-preserving subset prepared the same way:

```powershell
.\.venv\Scripts\python.exe train_parking.py datasets\parking-smoke\data.yaml --device cpu --imgsz 320 --batch 2 --smoke
```

For the full run, copy the workspace source, bundled `yolo11s.pt` and prepared dataset to a CUDA-enabled machine or cloud GPU runtime. Install CUDA-enabled PyTorch and torchvision using the [PyTorch installer instructions](https://pytorch.org/get-started/locally/), then install `requirements.txt`. From the project directory on the GPU machine:

```bash
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python train_parking.py datasets/parking/data.yaml --device 0 --imgsz 960 --batch 4 --epochs 60
python evaluate_parking.py datasets/parking runs/parking/weights/best.pt --split val
python evaluate_parking.py datasets/parking runs/parking/weights/best.pt --split test > parking-test.json
```

Use the checkpoint path printed by the trainer if it increments the run name. The trainer selects the checkpoint on validation and reports test detection metrics. Use validation to choose any confidence settings, then freeze them before inspecting test performance. The upload evaluator sends each image through Flask, matches predicted bays to labeled bays one-to-one at IoU 0.50, and reports occupied bays shown as available, missed bays, and non-parking images with any bay candidate or user-facing count. It reports overall and scene-specific rates with their denominators in the JSON.

Place the evaluated checkpoint at `parking.pt` beside `app.py` or set `PARKVISION_MODEL` to the checkpoint path and restart Flask. Upload independent parking, road and close-up photos. The model displays car outlines even when bay counts are withheld. At present the app requires at least two bay candidates to show counts, so single-bay images can be rejected. A vacancy score below 0.65 or conflicting bay labels can produce **Uncertain**. A matched car supports **Occupied**. These thresholds are provisional until measured on labeled data.

### Analysis with existing layouts

Without a parking checkpoint or configured bay detector, automatic uploads show vehicle outlines and leave parking counts blank. Smoke checkpoints also use this mode. Draw or load a layout to run vehicle matching on known bays.

Model-based parking analysis checks high-confidence vacancy predictions against the bundled vehicle detector. It discards small bay predictions contained inside a vehicle box and uses **Uncertain** when vehicle overlap prevents a vacancy decision.

To use a trained bay detector, set `PARKVISION_BAY_MODEL` before starting Flask. Point it to a single-class Ultralytics oriented bounding box checkpoint trained to locate parking bays, including empty ones. The bundled model is used for vehicle detection.

```powershell
$env:PARKVISION_BAY_MODEL = 'D:\models\parking-bays.pt'
.\.venv\Scripts\python.exe app.py
```

YOLO11s detects cars, motorcycles, buses and trucks. The program makes a one-to-one assignment based on overlap and vehicle position. Bays without a match appear amber and count as Uncertain. Available requires a vacancy prediction from a configured parking model. The confidence column is a vehicle-detection score for a matched vehicle in layout mode. A blank score means the bay has no matched detection.

To check the 95% target, capture a held-out set of images from the same camera that covers changes in lighting and occupancy. Manually label every marked bay in each image. Use different images to tune the confidence threshold. Minimum example for a two-bay layout:

```json
{"frame_01.jpg": ["Occupied", "Available"]}
```

Save the map as `labels.json`. Put the images in a folder called `test_images` and run:

```powershell
.\.venv\Scripts\python.exe evaluate.py test_images parking_layout.json labels.json
```

The evaluation reports bay-level accuracy, occupied-space precision, recall and F1, and counts of false occupied and false available predictions. A balanced test set with several independent captures is more informative than many almost identical frames. The 95% target is unverified until evaluated on labeled parking images.
=======
# ParkVision
This project uses Computer Vision to identify available and occupied parking spaces from an image or live CCTV/video feed.
>>>>>>> origin/main
