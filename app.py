"""NeuroScan backend: loads the Keras model and serves the UI + /predict."""
import base64, io, json, os, zipfile, tempfile
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image
from flask import Flask, jsonify, render_template, request

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]  # same order as the notebook
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")


def load_model():
    # The three files are the contents of a .keras archive; Keras expects the
    # weights to be called model.weights.h5, so repack them and load normally.
    path = os.path.join(tempfile.gettempdir(), "neuroscan_model.keras")
    with zipfile.ZipFile(path, "w") as z:
        z.write(os.path.join(MODEL_DIR, "config.json"), "config.json")
        z.write(os.path.join(MODEL_DIR, "metadata.json"), "metadata.json")
        z.write(os.path.join(MODEL_DIR, "model_weights.h5"), "model.weights.h5")
    return tf.keras.models.load_model(path, compile=False)


model = load_model()
base = model.get_layer("efficientnetb0")
grad_model = tf.keras.Model(base.input, [base.get_layer("top_conv").output, base.output])
gap, drop, dense = (model.get_layer(n) for n in ("global_average_pooling2d", "dropout", "dense"))


def gradcam(x, class_index):
    """Grad-CAM on the last conv layer, same method as the notebook."""
    with tf.GradientTape() as tape:
        conv, feats = grad_model(x, training=False)
        logits = tf.matmul(drop(gap(feats), training=False), dense.kernel) + dense.bias
        score = logits[:, class_index]
    grads = tape.gradient(score, conv)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.maximum(tf.reduce_sum(conv[0] * weights, axis=-1), 0).numpy()
    return cam / (cam.max() + 1e-8)


def overlay(img_uint8, cam):
    cam = np.clip(cv2.resize(cam, (224, 224), interpolation=cv2.INTER_CUBIC), 0, 1)
    colour = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img_uint8, 0.6, colour, 0.4, 0)


REGIONS = {"Centre": (80, 80, 144, 144), "Left": (8, 80, 72, 144), "Right": (152, 80, 216, 144),
           "Top": (80, 8, 144, 72), "Bottom": (80, 152, 144, 216)}  # x1, y1, x2, y2 (as in the notebook)


def cam_stats(cam):
    ys, xs = np.indices(cam.shape)
    t = cam.sum() + 1e-8
    return {"active_pct": round(float((cam >= 0.5).mean() * 100), 1),
            "cx": float((xs * cam).sum() / t / (cam.shape[1] - 1)),
            "cy": float((ys * cam).sum() / t / (cam.shape[0] - 1))}


def png64(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/metrics")
def metrics():
    p = os.path.join(MODEL_DIR, "metrics.json")
    if not os.path.exists(p):
        return jsonify(error="metrics.json not found"), 404
    with open(p) as f:
        return jsonify(json.load(f))


@app.post("/predict")
def predict():
    f = request.files.get("image")
    if not f:
        return jsonify(error="No image received."), 400
    try:
        img = Image.open(f.stream).convert("RGB").resize((224, 224))
    except Exception:
        return jsonify(error="That file couldn\u2019t be read as an image."), 400
    arr = np.array(img, dtype="float32")           # raw 0-255: Rescaling is inside the model
    x = arr[None]
    probs = model(x, training=False).numpy()[0]
    top = int(np.argmax(probs))
    cams, stats = {}, {}
    for i, c in enumerate(CLASSES):
        cam = gradcam(x, i)
        cams[c] = png64(overlay(np.uint8(arr), cam))
        stats[c] = cam_stats(cam)
    blur = cv2.GaussianBlur(arr, (31, 31), 0)
    batch = []
    for x1, y1, x2, y2 in REGIONS.values():
        m = arr.copy()
        m[y1:y2, x1:x2] = blur[y1:y2, x1:x2]
        batch.append(m)
    oc = model(np.stack(batch), training=False).numpy()
    return jsonify(
        label=CLASSES[top],
        probs={c: float(p) for c, p in zip(CLASSES, probs)},
        gradcam=cams[CLASSES[top]], cams=cams, stats=stats,
        occlusion={n: {c: float(p) for c, p in zip(CLASSES, row)} for n, row in zip(REGIONS, oc)},
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
