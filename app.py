import argparse
import base64
import json
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from PIL import Image

from parking import (
    ParkingNotRecognized, analyze, analyze_automatically, automatic_model_weights,
    bay_model, decode_image, parking_model, png_bytes, results_csv, vehicle_model,
)

PROJECT_DIR = Path(__file__).resolve().parent

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 26 * 1024 * 1024


@app.get("/")
def dashboard():
    return send_from_directory(PROJECT_DIR, "index.html")


@app.after_request
def prevent_stale_responses(response):
    response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(413)
def upload_too_large(_error):
    return jsonify(error="Choose an image smaller than 25 MB."), 413


@app.post("/api/analyze")
def analyze_upload():
    try:
        image = decode_image(request.files["image"].read())
        confidence = float(request.form.get("confidence", 0.25))
        if not 0.05 <= confidence <= 0.90:
            raise ValueError("Confidence must be between 0.05 and 0.90.")
        automatic = "layout" not in request.form
        if automatic:
            marked, rows, layout, method, bay_candidates = analyze_automatically(image, confidence)
        else:
            layout = json.loads(request.form["layout"])
            marked, rows = analyze(image, layout, confidence)
            method = "layout"
            bay_candidates = None
        recognized = bool(rows)
        if method == "vehicles":
            scene = "model_required"
        elif automatic:
            scene = "parking" if recognized else "unrecognized"
        else:
            scene = "unverified"
        occupied = sum(row["status"] == "Occupied" for row in rows)
        available = sum(row["status"] == "Available" for row in rows)
        return jsonify(image=base64.b64encode(png_bytes(marked)).decode("ascii"), spaces=rows,
                       csv=results_csv(rows), layout=layout, automatic=automatic, method=method,
                       scene=scene,
                       bay_candidates=bay_candidates,
                       total=len(rows) if recognized else None, occupied=occupied if recognized else None,
                       available=available if recognized else None,
                       uncertain=len(rows) - occupied - available if recognized else None)
    except ParkingNotRecognized as error:
        return jsonify(error=str(error), scene="unrecognized"), 422
    except FileNotFoundError as error:
        return jsonify(error=str(error)), 503
    except (KeyError, ValueError, OSError, Image.DecompressionBombError) as error:
        return jsonify(error=f"Could not process the input. {error}"), 400
    except Exception:
        app.logger.exception("Analysis failed")
        return jsonify(error="Analysis failed. Check the terminal for details."), 503


def main():
    parser = argparse.ArgumentParser(description="Run ParkVision on http://127.0.0.1:5000.")
    parser.add_argument("--check-model", action="store_true", help="Load the configured checkpoints and exit.")
    args = parser.parse_args()
    if args.check_model:
        try:
            weights, bay_weights = automatic_model_weights()
            if weights:
                model = parking_model(weights)
                print(f"Parking model: {Path(weights).resolve()} ({', '.join(model.names.values())})")
                training_name = (model.ckpt or {}).get("train_args", {}).get("name", "")
                if training_name.startswith("parking-smoke"):
                    print("Smoke checkpoint selected. Automatic uploads use vehicle detection only.")
            elif bay_weights:
                bay_model(bay_weights)
                print(f"Bay model: {Path(bay_weights).resolve()}")
            else:
                print("Vehicle detection only. Draw or load a bay layout for occupancy analysis.")
            vehicle_model()
            print(f"Vehicle model: {PROJECT_DIR / 'yolo11s.pt'}")
        except Exception as error:
            parser.exit(1, f"Model check failed: {error}\n")
        return

    print(f"Starting ParkVision from {PROJECT_DIR}", flush=True)
    app.run(host="127.0.0.1", port=5000)


if __name__ == "__main__":
    main()

