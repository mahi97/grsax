"""Web GUI — Three.js + React field visualization.

The GUI is served as a static SPA from a small FastAPI/aiohttp server.
It connects to the grsax realtime server via WebSocket to receive
live simulation state and send control commands.

Usage::

    from grsax.gui.app import serve_gui
    await serve_gui(ws_url="ws://localhost:9090", port=8080)
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

logger = logging.getLogger("grsax.gui")

STATIC_DIR = Path(__file__).parent / "static"


async def serve_gui(
    host: str = "0.0.0.0",
    port: int = 8080,
    ws_url: str = "ws://localhost:9090",
) -> None:
    """Serve the GUI as a static site with WebSocket proxy info.

    Uses aiohttp if available, falls back to a minimal asyncio HTTP server.
    """
    try:
        from aiohttp import web  # type: ignore[import-not-found]

        app = web.Application()

        async def index_handler(request):
            html = _generate_index_html(ws_url)
            return web.Response(text=html, content_type="text/html")

        async def static_handler(request):
            name = request.match_info.get("name", "")
            fpath = STATIC_DIR / name
            if fpath.is_file() and fpath.resolve().is_relative_to(STATIC_DIR.resolve()):
                return web.FileResponse(fpath)
            return web.Response(status=404)

        app.router.add_get("/", index_handler)
        app.router.add_get("/static/{name}", static_handler)

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, host, port)
        await site.start()
        logger.info("GUI serving at http://%s:%d", host, port)
        # Keep running
        while True:
            await asyncio.sleep(3600)

    except ImportError:
        logger.info("aiohttp not available — serving minimal GUI at http://%s:%d", host, port)
        await _minimal_http_server(host, port, ws_url)


async def _minimal_http_server(host: str, port: int, ws_url: str) -> None:
    """Fallback HTTP server using raw asyncio."""

    html = _generate_index_html(ws_url)
    html_bytes = html.encode("utf-8")

    async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            data = await asyncio.wait_for(reader.read(4096), timeout=5.0)
        except asyncio.TimeoutError:
            writer.close()
            return

        response = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/html; charset=utf-8\r\n"
            b"Content-Length: " + str(len(html_bytes)).encode() + b"\r\n"
            b"Connection: close\r\n"
            b"\r\n"
        ) + html_bytes
        writer.write(response)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle_client, host, port)
    async with server:
        await server.serve_forever()


def _generate_index_html(ws_url: str) -> str:
    """Generate the single-page GUI HTML with embedded Three.js + React."""
    # Sanitize ws_url to prevent XSS — only allow ws:// or wss:// URLs
    if not ws_url.startswith(("ws://", "wss://")):
        ws_url = "ws://localhost:9090"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>grsax — SSL Simulator</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ background: #1a1a2e; color: #eee; font-family: 'Segoe UI', sans-serif; overflow: hidden; }}
#canvas-container {{ width: 100vw; height: 100vh; }}
#hud {{
  position: fixed; top: 10px; left: 10px; z-index: 10;
  background: rgba(0,0,0,0.7); padding: 12px 16px; border-radius: 8px;
  font-size: 13px; min-width: 180px;
}}
#hud .status {{ color: #f44; }}
#hud .status.connected {{ color: #4f4; }}
#controls {{
  position: fixed; bottom: 10px; left: 50%; transform: translateX(-50%);
  z-index: 10; display: flex; gap: 8px;
}}
#controls button {{
  background: #333; color: #eee; border: 1px solid #555;
  padding: 8px 16px; border-radius: 4px; cursor: pointer; font-size: 13px;
}}
#controls button:hover {{ background: #555; }}
#score {{
  position: fixed; top: 10px; left: 50%; transform: translateX(-50%);
  z-index: 10; font-size: 24px; font-weight: bold;
  background: rgba(0,0,0,0.7); padding: 8px 24px; border-radius: 8px;
}}
#score .blue {{ color: #4488ff; }}
#score .yellow {{ color: #ffcc00; }}
</style>
</head>
<body>
<div id="hud">
  <div>grsax simulator</div>
  <div>Status: <span id="ws-status" class="status">disconnected</span></div>
  <div>Time: <span id="sim-time">0.00</span>s</div>
  <div>FPS: <span id="fps">0</span></div>
</div>
<div id="score">
  <span class="blue" id="score-blue">0</span>
  &nbsp;—&nbsp;
  <span class="yellow" id="score-yellow">0</span>
</div>
<div id="controls">
  <button onclick="sendCmd('reset')">Reset</button>
  <button onclick="togglePause()">Pause/Resume</button>
  <button onclick="toggleCamera()">Camera</button>
</div>
<div id="canvas-container"></div>

<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
// ── Configuration ──
const WS_URL = "{ws_url}";

// ── SSL Field dimensions (meters) ──
const FIELD_LENGTH = 12.0;
const FIELD_WIDTH = 9.0;
const ROBOT_RADIUS = 0.09;
const ROBOT_HEIGHT = 0.147;
const BALL_RADIUS = 0.0215;

// ── Three.js Setup ──
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1a1a2e);

const aspect = window.innerWidth / window.innerHeight;
const camera = new THREE.PerspectiveCamera(45, aspect, 0.1, 100);
camera.position.set(0, 12, 8);
camera.lookAt(0, 0, 0);

const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(window.devicePixelRatio);
renderer.shadowMap.enabled = true;
document.getElementById('canvas-container').appendChild(renderer.domElement);

// ── Lighting ──
const ambientLight = new THREE.AmbientLight(0xffffff, 0.4);
scene.add(ambientLight);

const topLight = new THREE.DirectionalLight(0xffffff, 0.8);
topLight.position.set(0, 10, 2);
topLight.castShadow = true;
scene.add(topLight);

// ── Field ──
const fieldGeom = new THREE.PlaneGeometry(FIELD_LENGTH + 1, FIELD_WIDTH + 0.6);
const fieldMat = new THREE.MeshStandardMaterial({{ color: 0x006400 }});
const field = new THREE.Mesh(fieldGeom, fieldMat);
field.rotation.x = -Math.PI / 2;
field.receiveShadow = true;
scene.add(field);

// Field lines (simplified)
const lineMat = new THREE.LineBasicMaterial({{ color: 0xffffff, linewidth: 2 }});
function addLine(x1, y1, x2, y2) {{
  const pts = [new THREE.Vector3(x1, 0.001, y1), new THREE.Vector3(x2, 0.001, y2)];
  const geom = new THREE.BufferGeometry().setFromPoints(pts);
  scene.add(new THREE.Line(geom, lineMat));
}}
const hl = FIELD_LENGTH / 2, hw = FIELD_WIDTH / 2;
addLine(-hl, -hw, hl, -hw); addLine(-hl, hw, hl, hw); // touch lines
addLine(-hl, -hw, -hl, hw); addLine(hl, -hw, hl, hw); // goal lines
addLine(0, -hw, 0, hw); // halfway

// Center circle
const ccGeom = new THREE.RingGeometry(0.48, 0.52, 64);
const ccMat = new THREE.MeshBasicMaterial({{ color: 0xffffff, side: THREE.DoubleSide }});
const cc = new THREE.Mesh(ccGeom, ccMat);
cc.rotation.x = -Math.PI / 2; cc.position.y = 0.001;
scene.add(cc);

// Goals
const goalMat = new THREE.MeshStandardMaterial({{ color: 0xaaaaaa }});
function addGoal(x) {{
  const depth = 0.18, width = 1.8, height = 0.16;
  const postGeom = new THREE.BoxGeometry(0.02, height, depth);
  const barGeom = new THREE.BoxGeometry(0.02, height, width);
  const sign = x > 0 ? 1 : -1;
  const post1 = new THREE.Mesh(postGeom, goalMat);
  post1.position.set(x + sign * depth / 2, height / 2, width / 2);
  const post2 = new THREE.Mesh(postGeom, goalMat);
  post2.position.set(x + sign * depth / 2, height / 2, -width / 2);
  const bar = new THREE.Mesh(barGeom, goalMat);
  bar.position.set(x + sign * depth, height / 2, 0);
  scene.add(post1, post2, bar);
}}
addGoal(-hl); addGoal(hl);

// ── Ball ──
const ballGeom = new THREE.SphereGeometry(BALL_RADIUS * 3, 16, 16); // scaled up for visibility
const ballMat = new THREE.MeshStandardMaterial({{ color: 0xff6600, emissive: 0xff3300, emissiveIntensity: 0.3 }});
const ballMesh = new THREE.Mesh(ballGeom, ballMat);
ballMesh.castShadow = true;
ballMesh.position.y = BALL_RADIUS * 3;
scene.add(ballMesh);

// ── Robot meshes ──
const blueRobots = {{}};
const yellowRobots = {{}};

function createRobot(color) {{
  const group = new THREE.Group();
  // Body
  const bodyGeom = new THREE.CylinderGeometry(ROBOT_RADIUS * 1.2, ROBOT_RADIUS * 1.2, ROBOT_HEIGHT * 0.8, 24);
  const bodyMat = new THREE.MeshStandardMaterial({{ color: color }});
  const body = new THREE.Mesh(bodyGeom, bodyMat);
  body.position.y = ROBOT_HEIGHT * 0.4;
  body.castShadow = true;
  group.add(body);

  // Direction indicator (kicker)
  const kickerGeom = new THREE.BoxGeometry(ROBOT_RADIUS * 0.4, ROBOT_HEIGHT * 0.3, ROBOT_RADIUS * 1.6);
  const kickerMat = new THREE.MeshStandardMaterial({{ color: 0x333333 }});
  const kicker = new THREE.Mesh(kickerGeom, kickerMat);
  kicker.position.set(ROBOT_RADIUS * 1.0, ROBOT_HEIGHT * 0.2, 0);
  group.add(kicker);

  // ID label (as a flat plane with number)
  const canvas = document.createElement('canvas');
  canvas.width = 64; canvas.height = 64;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#000'; ctx.fillRect(0, 0, 64, 64);
  ctx.fillStyle = '#fff'; ctx.font = 'bold 40px Arial';
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  group._labelCanvas = canvas;
  group._labelCtx = ctx;

  const texture = new THREE.CanvasTexture(canvas);
  const labelGeom = new THREE.PlaneGeometry(ROBOT_RADIUS * 1.0, ROBOT_RADIUS * 1.0);
  const labelMat = new THREE.MeshBasicMaterial({{ map: texture, transparent: true }});
  const label = new THREE.Mesh(labelGeom, labelMat);
  label.rotation.x = -Math.PI / 2;
  label.position.y = ROBOT_HEIGHT * 0.85;
  group._labelMesh = label;
  group._labelTexture = texture;
  group.add(label);

  return group;
}}

function getOrCreateRobot(collection, id, color) {{
  if (!collection[id]) {{
    const robot = createRobot(color);
    // Draw ID
    robot._labelCtx.fillStyle = '#000';
    robot._labelCtx.fillRect(0, 0, 64, 64);
    robot._labelCtx.fillStyle = '#fff';
    robot._labelCtx.fillText(id.toString(), 32, 36);
    robot._labelTexture.needsUpdate = true;
    scene.add(robot);
    collection[id] = robot;
  }}
  return collection[id];
}}

// ── WebSocket ──
let ws = null;
let paused = false;
let lastState = null;
let frameCount = 0;
let lastFpsTime = performance.now();

function connect() {{
  ws = new WebSocket(WS_URL);
  ws.onopen = () => {{
    document.getElementById('ws-status').textContent = 'connected';
    document.getElementById('ws-status').className = 'status connected';
  }};
  ws.onclose = () => {{
    document.getElementById('ws-status').textContent = 'disconnected';
    document.getElementById('ws-status').className = 'status';
    setTimeout(connect, 2000);
  }};
  ws.onerror = () => {{ ws.close(); }};
  ws.onmessage = (evt) => {{
    try {{
      lastState = JSON.parse(evt.data);
    }} catch(e) {{}}
  }};
}}
connect();

function sendCmd(action) {{
  if (ws && ws.readyState === WebSocket.OPEN) {{
    ws.send(JSON.stringify({{ action: action }}));
  }}
}}

function togglePause() {{
  paused = !paused;
  sendCmd(paused ? 'pause' : 'resume');
}}

// Camera modes
let cameraMode = 0;
const cameraModes = [
  () => {{ camera.position.set(0, 12, 8); camera.lookAt(0, 0, 0); }},     // default
  () => {{ camera.position.set(0, 15, 0.01); camera.lookAt(0, 0, 0); }},   // top-down
  () => {{ camera.position.set(-8, 3, 0); camera.lookAt(0, 0, 0); }},      // side blue
  () => {{ camera.position.set(8, 3, 0); camera.lookAt(0, 0, 0); }},       // side yellow
];
function toggleCamera() {{
  cameraMode = (cameraMode + 1) % cameraModes.length;
  cameraModes[cameraMode]();
}}

// ── Render loop ──
function animate() {{
  requestAnimationFrame(animate);

  if (lastState) {{
    // Update ball
    ballMesh.position.set(lastState.ball.x, lastState.ball.z + BALL_RADIUS * 3, -lastState.ball.y);

    // Update blue robots
    const seenBlue = new Set();
    for (const r of lastState.blue) {{
      seenBlue.add(r.id);
      const mesh = getOrCreateRobot(blueRobots, r.id, 0x4488ff);
      mesh.position.set(r.x, 0, -r.y);
      mesh.rotation.y = -r.o;
      mesh.visible = true;
    }}
    for (const id in blueRobots) {{
      if (!seenBlue.has(parseInt(id))) blueRobots[id].visible = false;
    }}

    // Update yellow robots
    const seenYellow = new Set();
    for (const r of lastState.yellow) {{
      seenYellow.add(r.id);
      const mesh = getOrCreateRobot(yellowRobots, r.id, 0xffcc00);
      mesh.position.set(r.x, 0, -r.y);
      mesh.rotation.y = -r.o;
      mesh.visible = true;
    }}
    for (const id in yellowRobots) {{
      if (!seenYellow.has(parseInt(id))) yellowRobots[id].visible = false;
    }}

    document.getElementById('sim-time').textContent = lastState.t.toFixed(2);
    if (lastState.score_blue !== undefined) {{
      document.getElementById('score-blue').textContent = lastState.score_blue;
      document.getElementById('score-yellow').textContent = lastState.score_yellow;
    }}
  }}

  // FPS counter
  frameCount++;
  const now = performance.now();
  if (now - lastFpsTime >= 1000) {{
    document.getElementById('fps').textContent = frameCount;
    frameCount = 0;
    lastFpsTime = now;
  }}

  renderer.render(scene, camera);
}}
animate();

// ── Resize ──
window.addEventListener('resize', () => {{
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}});

// ── Mouse orbit (simple) ──
let isDragging = false, prevMouse = {{ x: 0, y: 0 }};
renderer.domElement.addEventListener('mousedown', (e) => {{
  isDragging = true; prevMouse = {{ x: e.clientX, y: e.clientY }};
}});
renderer.domElement.addEventListener('mousemove', (e) => {{
  if (!isDragging) return;
  const dx = (e.clientX - prevMouse.x) * 0.005;
  const dy = (e.clientY - prevMouse.y) * 0.005;
  const pos = camera.position.clone();
  const angle = Math.atan2(pos.z, pos.x) - dx;
  const dist = Math.sqrt(pos.x * pos.x + pos.z * pos.z);
  camera.position.x = Math.cos(angle) * dist;
  camera.position.z = Math.sin(angle) * dist;
  camera.position.y = Math.max(1, camera.position.y + dy * 2);
  camera.lookAt(0, 0, 0);
  prevMouse = {{ x: e.clientX, y: e.clientY }};
}});
renderer.domElement.addEventListener('mouseup', () => {{ isDragging = false; }});
renderer.domElement.addEventListener('wheel', (e) => {{
  const factor = e.deltaY > 0 ? 1.1 : 0.9;
  camera.position.multiplyScalar(factor);
  camera.lookAt(0, 0, 0);
}});
</script>
</body>
</html>"""
