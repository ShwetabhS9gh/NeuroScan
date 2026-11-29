# NeuroScan

An effort towards a brilliant college project. Again, an effort.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

Then open http://localhost:5000

## Run in Google Colab

Upload this folder, then run in a cell:

```python
!pip install -q flask flask-cloudflared
from flask_cloudflared import run_with_cloudflared
import app as a
run_with_cloudflared(a.app)
a.app.run()
```

You can also use ngrok instead of Cloudflare.

## Demo mode

Open `templates/index.html` directly in your browser (no server needed) to see the labelled demo mode.

## Disclaimer

NeuroScan is a college project for educational purposes only. It is not a medical device and must not be used for diagnosis or treatment decisions.
![NeuroScan demo](docs/screenshot.png)
