import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from deep_network import NeuralNetwork  # Matches your class name in the screenshot

# Initialize and load trained weights
nn = NeuralNetwork(in_dim=784, hid1_dim=128, hid2_dim=128, out_dim=10)
nn.load_weights("weights.json")

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>DigitNetwork Live Predictor</title>
<style>
  body {
    background: #121212; color: #f0f0f0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    min-height: 95vh; margin: 0;
  }
  h2 { margin-bottom: 16px; font-weight: 600; }
  .container {
    display: flex; gap: 36px; align-items: center;
    background: #1e1e1e; padding: 28px; border-radius: 16px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.5);
  }
  .canvas-col { display: flex; flex-direction: column; align-items: center; gap: 14px; }
  canvas {
    border: 2px solid #3a3a3a; border-radius: 10px;
    background: #000; cursor: crosshair; touch-action: none;
  }
  button {
    padding: 10px 24px; font-size: 15px; font-weight: 600;
    background: #333; color: #fff; border: 1px solid #555;
    border-radius: 8px; cursor: pointer; transition: 0.15s;
  }
  button:hover { background: #444; }
  .stats { min-width: 270px; }
  .pred-box {
    font-size: 26px; font-weight: 700; margin-bottom: 18px;
    color: #4caf50; height: 34px;
  }
  .bar-row { display: flex; align-items: center; margin: 7px 0; font-family: monospace; font-size: 15px; }
  .bar-bg {
    flex: 1; height: 14px; background: #2c2c2c;
    margin: 0 12px; border-radius: 7px; overflow: hidden;
  }
  .bar-fill { height: 100%; background: #4caf50; width: 0%; transition: width 0.08s ease-out; }
</style>
</head>
<body>
  <h2>Draw a Digit (0–9)</h2>
  <div class="container">
    <div class="canvas-col">
      <canvas id="pad" width="280" height="280"></canvas>
      <button onclick="clearPad()">Clear (C)</button>
    </div>
    <div class="stats">
      <div class="pred-box" id="pred">Draw a digit...</div>
      <div id="bars"></div>
    </div>
  </div>

<script>
const GRID = 28, SCALE = 10;
let grid = Array.from({length: GRID}, () => Array(GRID).fill(0));
const canvas = document.getElementById('pad');
const ctx = canvas.getContext('2d');
let drawing = false;

// Build probability bars
const barsDiv = document.getElementById('bars');
for (let k = 0; k < 10; k++) {
  barsDiv.innerHTML += `
    <div class="bar-row">
      <span>${k}:</span>
      <div class="bar-bg"><div class="bar-fill" id="bar-${k}"></div></div>
      <span id="pct-${k}" style="width: 52px; text-align: right;">0.0%</span>
    </div>`;
}

function paint(e) {
  if (!drawing) return;
  const rect = canvas.getBoundingClientRect();
  const col = Math.floor((e.clientX - rect.left) / SCALE);
  const row = Math.floor((e.clientY - rect.top) / SCALE);

  for (let dr = -1; dr <= 1; dr++) {
    for (let dc = -1; dc <= 1; dc++) {
      const r = row + dr, c = col + dc;
      if (r >= 0 && r < GRID && c >= 0 && c < GRID) {
        const boost = (dr === 0 && dc === 0) ? 1.0 : 0.35;
        grid[r][c] = Math.min(1.0, grid[r][c] + boost);
        const gray = Math.floor(grid[r][c] * 255);
        ctx.fillStyle = `rgb(${gray},${gray},${gray})`;
        ctx.fillRect(c * SCALE, r * SCALE, SCALE, SCALE);
      }
    }
  }
  sendGrid();
}

canvas.addEventListener('mousedown', (e) => { drawing = true; paint(e); });
window.addEventListener('mousemove', paint);
window.addEventListener('mouseup', () => { drawing = false; });
window.addEventListener('keydown', (e) => { if (e.key.toLowerCase() === 'c') clearPad(); });

function clearPad() {
  grid = Array.from({length: GRID}, () => Array(GRID).fill(0));
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  document.getElementById('pred').innerText = 'Draw a digit...';
  for (let k = 0; k < 10; k++) {
    document.getElementById(`bar-${k}`).style.width = '0%';
    document.getElementById(`pct-${k}`).innerText = '0.0%';
  }
}

async function sendGrid() {
  const res = await fetch('/predict', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({grid})
  });
  const data = await res.json();
  document.getElementById('pred').innerText =
    `Prediction: ${data.pred} (${(data.probs[data.pred] * 100).toFixed(1)}%)`;
  data.probs.forEach((p, k) => {
    document.getElementById(`bar-${k}`).style.width = `${(p * 100).toFixed(1)}%`;
    document.getElementById(`pct-${k}`).innerText = `${(p * 100).toFixed(1)}%`;
  });
}
</script>
</body>
</html>
"""


def center_and_flatten(grid: list[list[float]]) -> list[float]:
    """Centers the 28x28 drawing by center of mass (like MNIST) and flattens to 784 floats."""
    total_mass = 0.0
    sum_r = 0.0
    sum_c = 0.0
    for r in range(28):
        for c in range(28):
            val = grid[r][c]
            if val > 0.0:
                total_mass += val
                sum_r += r * val
                sum_c += c * val

    if total_mass == 0.0:
        return [0.0] * 784

    shift_r = int(round(13.5 - (sum_r / total_mass)))
    shift_c = int(round(13.5 - (sum_c / total_mass)))

    flat = [0.0] * 784
    for r in range(28):
        for c in range(28):
            nr, nc = r + shift_r, c + shift_c
            if 0 <= nr < 28 and 0 <= nc < 28:
                flat[nr * 28 + nc] = grid[r][c]
    return flat


class RequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # Keep terminal output clean

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "text/html")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode("utf-8"))

    def do_POST(self):
        if self.path == "/predict":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            flat_x = center_and_flatten(body["grid"])
            probs = nn.forward(flat_x)
            pred = nn.predict(flat_x)

            self.send_response(200)
            self.send_header("Content-type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"pred": pred, "probs": probs}).encode("utf-8"))


if __name__ == "__main__":
    port = 8000
    url = f"http://127.0.0.1:{port}"
    print(f"Starting Digit Predictor at {url} (Press Ctrl+C to quit)")
    webbrowser.open(url)
    HTTPServer(("127.0.0.1", port), RequestHandler).serve_forever()