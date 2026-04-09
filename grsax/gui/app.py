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
<title>grsax - SSL Simulator</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ background: #10201a; color: #eef5ef; font-family: 'Segoe UI', sans-serif; overflow: hidden; }}
#canvas-container {{ width: 100vw; height: 100vh; }}
#hud {{
  position: fixed; top: 12px; left: 12px; z-index: 10;
  background: rgba(6,16,12,0.84); padding: 14px 16px; border-radius: 14px;
  font-size: 13px; min-width: 250px; line-height: 1.55;
  border: 1px solid rgba(210,232,217,0.12); box-shadow: 0 14px 34px rgba(0,0,0,0.28);
}}
#hud .status {{ color: #f44; }}
#hud .status.connected {{ color: #4f4; }}
#operator {{
  position: fixed; top: 12px; right: 12px; z-index: 10;
  width: min(360px, calc(100vw - 24px)); max-height: calc(100vh - 24px);
  overflow-y: auto; padding: 14px 16px 16px; border-radius: 14px;
  background: rgba(6,16,12,0.84); border: 1px solid rgba(210,232,217,0.12);
  box-shadow: 0 14px 34px rgba(0,0,0,0.28);
}}
#operator h2, #hud h1, #help h2 {{
  margin: 0 0 10px 0; font-size: 13px; text-transform: uppercase;
  letter-spacing: 0.12em; color: #9ed3ac;
}}
#help {{
  position: fixed; left: 12px; bottom: 12px; z-index: 10;
  max-width: 380px; padding: 10px 12px; border-radius: 14px;
  font-size: 12px; line-height: 1.45;
  background: rgba(6,16,12,0.84); border: 1px solid rgba(210,232,217,0.12);
  box-shadow: 0 14px 34px rgba(0,0,0,0.28);
}}
#controls {{
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px;
}}
#controls button, #operator button, #operator select, #operator input {{
  background: rgba(255,255,255,0.08); color: #eef5ef; border: 1px solid rgba(210,232,217,0.16);
  padding: 8px 10px; border-radius: 10px; cursor: pointer; font-size: 13px;
  width: 100%;
}}
#controls button:hover, #operator button:hover, #operator select:hover, #operator input:hover {{
  border-color: rgba(210,232,217,0.32);
}}
#score {{
  position: fixed; top: 12px; left: 50%; transform: translateX(-50%);
  z-index: 10; font-size: 24px; font-weight: bold;
  background: rgba(6,16,12,0.84); padding: 10px 22px; border-radius: 999px;
  border: 1px solid rgba(210,232,217,0.12); box-shadow: 0 14px 34px rgba(0,0,0,0.28);
}}
#score .blue {{ color: #5ea7ff; }}
#score .yellow {{ color: #ffd15b; }}
.section {{ margin-top: 14px; padding-top: 12px; border-top: 1px solid rgba(210,232,217,0.12); }}
.section:first-of-type {{ margin-top: 0; padding-top: 0; border-top: 0; }}
.row {{ display: flex; gap: 8px; margin-top: 8px; }}
.row > * {{ flex: 1; }}
.label {{ display: block; margin-top: 8px; margin-bottom: 4px; font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: #9ed3ac; }}
.muted {{ color: #bdd0c2; }}
.value {{ color: #9ed3ac; }}
</style>
</head>
<body>
<div id="hud">
  <h1>grsax Match</h1>
  <div>Status: <span id="ws-status" class="status">disconnected</span></div>
  <div>Sim Time: <span id="sim-time" class="value">0.00</span>s</div>
  <div>Match Time: <span id="match-time" class="value">0.00</span>s</div>
  <div>FPS: <span id="fps">0</span></div>
  <div>Paused: <span id="paused-state" class="value">false</span></div>
  <div>Referee: <span id="ref-state" class="value">PREPARE_KICKOFF_BLUE</span></div>
  <div>Foul: <span id="foul-state" class="value">none</span></div>
  <div>Control: <span id="control-state" class="value">blue=coach, yellow=coach</span></div>
  <div>Selected: <span id="selected-state" class="value">none</span></div>
</div>
<div id="score">
  <span class="blue" id="score-blue">0</span>
  &nbsp;-&nbsp;
  <span class="yellow" id="score-yellow">0</span>
</div>
<div id="operator">
  <h2>Operator Panel</h2>
  <div id="controls">
    <button onclick="resetMatch()">Reset Match</button>
    <button onclick="togglePause()">Pause / Resume</button>
  </div>
  <div class="section">
    <div class="label">Camera Preset</div>
    <div class="row">
      <select id="camera-preset">
        <option value="touchline">Touchline</option>
        <option value="opposite_touchline">Opposite Touchline</option>
        <option value="blue_end">Blue End</option>
        <option value="yellow_end">Yellow End</option>
        <option value="top_down">Top Down</option>
        <option value="current_robot">Current Robot</option>
      </select>
      <button onclick="applyCameraPresetFromUi()">Set View</button>
    </div>
    <div id="camera-buttons" class="row">
      <button onclick="lockBall()">Lock Ball</button>
      <button onclick="lockSelected()">Lock Selected</button>
    </div>
    <div class="row">
      <button onclick="clearFollow()">Clear Lock</button>
      <button onclick="setPlacementMode('none')">Clear Place Mode</button>
    </div>
  </div>
  <div class="section">
    <div class="label">Ball Placement</div>
    <div class="row">
      <select id="ball-preset">
        <option value="center">Center</option>
        <option value="corner_1">Corner 1</option>
        <option value="corner_2">Corner 2</option>
        <option value="corner_3">Corner 3</option>
        <option value="corner_4">Corner 4</option>
        <option value="penalty_1">Penalty 1</option>
        <option value="penalty_2">Penalty 2</option>
      </select>
      <button onclick="applyBallPreset()">Use Preset</button>
    </div>
    <div class="row">
      <button onclick="setPlacementMode('ball')">Place Ball On Click</button>
      <button onclick="nudgeBall()">Kick / Nudge Ball</button>
    </div>
  </div>
  <div class="section">
    <div class="label">Team Formation</div>
    <div class="row">
      <select id="formation-target">
        <option value="both">Both Teams</option>
        <option value="blue">Blue</option>
        <option value="yellow">Yellow</option>
      </select>
      <select id="formation-name">
        <option value="kickoff">Kickoff</option>
        <option value="inside_1">Inside 1</option>
        <option value="inside_2">Inside 2</option>
        <option value="penalty_attack">Penalty Attack</option>
        <option value="penalty_defend">Penalty Defend</option>
        <option value="off_field">Off Field</option>
      </select>
    </div>
    <div class="row">
      <button onclick="applyFormation()">Apply Formation</button>
    </div>
  </div>
  <div class="section">
    <div class="label">Robot Slot</div>
    <div class="row">
      <select id="robot-team">
        <option value="blue">Blue</option>
        <option value="yellow">Yellow</option>
      </select>
      <input id="robot-id" type="number" min="0" max="15" value="0">
    </div>
    <div class="row">
      <button onclick="selectRobotSlot()">Select Slot</button>
      <button onclick="setPlacementMode('robot')">Place Selected On Click</button>
    </div>
    <div class="row">
      <button onclick="resetSelectedRobot()">Reset Robot</button>
      <button onclick="toggleSelectedRobot()">Toggle Active</button>
    </div>
  </div>
  <div class="section">
    <div class="muted">Click a robot or the ball to select it. Use left-drag to orbit, right-drag to pan, and the mouse wheel to zoom.</div>
  </div>
</div>
<div id="help">
  <h2>Controls</h2>
  <div>Left drag: orbit camera</div>
  <div>Right drag: pan camera</div>
  <div>Wheel: zoom</div>
  <div>Use placement buttons before clicking the field.</div>
</div>
<div id="canvas-container"></div>

<script src="/static/three.min.js"></script>
<script>
if (!window.THREE) {{
  document.body.innerHTML = '<div style="padding:24px;color:#eef5ef;background:#10201a;font-family:Segoe UI,sans-serif">Failed to load the local Three.js bundle from /static/three.min.js.</div>';
  throw new Error('Failed to load local Three.js bundle');
}}

// ── Configuration ──
const WS_URL = "{ws_url}";

// ── SSL Field dimensions (meters) ──
const FIELD_LENGTH = 12.0;
const FIELD_WIDTH = 9.0;
const ROBOT_RADIUS = 0.09;
const ROBOT_HEIGHT = 0.147;
const BALL_RADIUS = 0.0215;
const cameraPresets = {{
  touchline: {{ pos: [0, 11.5, 8], look: [0, 0, 0] }},
  opposite_touchline: {{ pos: [0, 11.5, -8], look: [0, 0, 0] }},
  blue_end: {{ pos: [-9, 4.2, 0], look: [0, 0, 0] }},
  yellow_end: {{ pos: [9, 4.2, 0], look: [0, 0, 0] }},
  top_down: {{ pos: [0, 18, 0.001], look: [0, 0, 0] }},
}};
const stateStore = {{
  last: null,
  paused: false,
  selected: null,
  placementMode: 'none',
  followMode: 'none',
  cameraPreset: 'touchline',
  ws: null,
}};

// ── Three.js Setup ──
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x10201a);

const aspect = window.innerWidth / window.innerHeight;
const camera = new THREE.PerspectiveCamera(45, aspect, 0.1, 120);
function setCameraPreset(name) {{
  stateStore.cameraPreset = name;
  if (name === 'current_robot') return;
  const preset = cameraPresets[name] || cameraPresets.touchline;
  camera.position.set(preset.pos[0], preset.pos[1], preset.pos[2]);
  camera.lookAt(preset.look[0], preset.look[1], preset.look[2]);
}}
setCameraPreset('touchline');

const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(window.devicePixelRatio);
renderer.shadowMap.enabled = true;
document.getElementById('canvas-container').appendChild(renderer.domElement);
renderer.domElement.addEventListener('contextmenu', (event) => event.preventDefault());
const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
const floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);

// ── Lighting ──
const ambientLight = new THREE.AmbientLight(0xffffff, 0.38);
scene.add(ambientLight);

const topLight = new THREE.DirectionalLight(0xf8fff7, 0.92);
topLight.position.set(0, 14, 4);
topLight.castShadow = true;
scene.add(topLight);

// ── Field ──
const fieldGeom = new THREE.PlaneGeometry(FIELD_LENGTH + 1, FIELD_WIDTH + 0.6);
const fieldMat = new THREE.MeshStandardMaterial({{ color: 0x17633d }});
const field = new THREE.Mesh(fieldGeom, fieldMat);
field.rotation.x = -Math.PI / 2;
field.receiveShadow = true;
field.userData = {{ type: 'field' }};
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
const goalMat = new THREE.MeshStandardMaterial({{ color: 0xbbc1bd }});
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
ballMesh.userData = {{ type: 'ball' }};
scene.add(ballMesh);

// ── Robot meshes ──
const blueRobots = {{}};
const yellowRobots = {{}};

function createRobot(color, teamName, id) {{
  const group = new THREE.Group();
  group.userData = {{ type: 'robot', team: teamName, id: id }};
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
  group._bodyMaterial = bodyMat;
  group.traverse((child) => {{
    child.userData.entityGroup = group;
  }});

  return group;
}}

function getOrCreateRobot(collection, id, color, teamName) {{
  if (!collection[id]) {{
    const robot = createRobot(color, teamName, id);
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
let frameCount = 0;
let lastFpsTime = performance.now();

function sendMessage(payload) {{
  if (stateStore.ws && stateStore.ws.readyState === WebSocket.OPEN) {{
    stateStore.ws.send(JSON.stringify(payload));
  }}
}}

function sendAction(action, extra = {{}}) {{
  sendMessage(Object.assign({{ action: action }}, extra));
}}

function connect() {{
  stateStore.ws = new WebSocket(WS_URL);
  stateStore.ws.onopen = () => {{
    document.getElementById('ws-status').textContent = 'connected';
    document.getElementById('ws-status').className = 'status connected';
  }};
  stateStore.ws.onclose = () => {{
    document.getElementById('ws-status').textContent = 'disconnected';
    document.getElementById('ws-status').className = 'status';
    setTimeout(connect, 2000);
  }};
  stateStore.ws.onerror = () => {{ stateStore.ws.close(); }};
  stateStore.ws.onmessage = (evt) => {{
    try {{
      stateStore.last = JSON.parse(evt.data);
      stateStore.paused = !!stateStore.last.paused;
      refreshHud();
    }} catch(e) {{}}
  }};
}}
connect();

function resetMatch() {{
  sendAction('reset_match');
}}

function togglePause() {{
  stateStore.paused = !stateStore.paused;
  sendAction(stateStore.paused ? 'pause' : 'resume');
}}

function applyCameraPresetFromUi() {{
  setCameraPreset(document.getElementById('camera-preset').value);
}}

function lockBall() {{
  stateStore.followMode = 'ball';
}}

function lockSelected() {{
  if (!stateStore.selected) return;
  stateStore.followMode = stateStore.selected.type === 'ball' ? 'ball' : 'robot';
}}

function clearFollow() {{
  stateStore.followMode = 'none';
}}

function setPlacementMode(mode) {{
  stateStore.placementMode = mode;
}}

function applyBallPreset() {{
  sendAction('set_ball_preset', {{ preset: document.getElementById('ball-preset').value }});
}}

function applyFormation() {{
  sendAction('apply_formation', {{
    target: document.getElementById('formation-target').value,
    formation: document.getElementById('formation-name').value,
  }});
}}

function selectRobotSlot() {{
  stateStore.selected = {{
    type: 'robot',
    team: document.getElementById('robot-team').value,
    id: parseInt(document.getElementById('robot-id').value || '0', 10),
  }};
  updateSelectedLabel();
}}

function resetSelectedRobot() {{
  if (!stateStore.selected || stateStore.selected.type !== 'robot') return;
  sendAction('reset_robot', {{
    team: stateStore.selected.team,
    id: stateStore.selected.id,
  }});
}}

function toggleSelectedRobot() {{
  if (!stateStore.selected || stateStore.selected.type !== 'robot') return;
  sendAction('toggle_robot_active', {{
    team: stateStore.selected.team,
    id: stateStore.selected.id,
  }});
}}

function nudgeBall() {{
  if (!stateStore.last) return;
  sendAction('teleport_ball', {{
    x: stateStore.last.ball.x,
    y: stateStore.last.ball.y,
    z: stateStore.last.ball.z,
    vx: 2.5,
    vy: 0.0,
    vz: 0.0,
  }});
}}

function updateSelectedLabel() {{
  const node = document.getElementById('selected-state');
  if (!stateStore.selected) {{
    node.textContent = 'none';
    return;
  }}
  if (stateStore.selected.type === 'ball') {{
    node.textContent = 'ball';
    return;
  }}
  node.textContent = `${{stateStore.selected.team}} #${{stateStore.selected.id}}`;
}}

function refreshHud() {{
  if (!stateStore.last) return;
  document.getElementById('sim-time').textContent = Number(stateStore.last.t || 0).toFixed(2);
  document.getElementById('match-time').textContent = Number(stateStore.last.match_time || 0).toFixed(2);
  document.getElementById('paused-state').textContent = String(!!stateStore.last.paused);
  document.getElementById('score-blue').textContent = String(stateStore.last.score_blue || 0);
  document.getElementById('score-yellow').textContent = String(stateStore.last.score_yellow || 0);
  document.getElementById('control-state').textContent =
    `blue=${{stateStore.last.control_blue || 'manual'}}, yellow=${{stateStore.last.control_yellow || 'manual'}}`;
  if (stateStore.last.referee) {{
    document.getElementById('ref-state').textContent = stateStore.last.referee.game_state_name || 'UNKNOWN';
    document.getElementById('foul-state').textContent = stateStore.last.referee.foul_code === 0
      ? 'none'
      : `code ${{stateStore.last.referee.foul_code}} team ${{stateStore.last.referee.foul_team}} @ ` +
        stateStore.last.referee.foul_pos.map((v) => Number(v).toFixed(2)).join(', ');
  }}
  updateSelectedLabel();
}}

// ── Render loop ──
function updateRobotMeshes(robots, collection, color, teamName) {{
  const seen = new Set();
  for (const r of robots) {{
    seen.add(r.id);
    const mesh = getOrCreateRobot(collection, r.id, color, teamName);
    mesh.position.set(r.x, 0, -r.y);
    mesh.rotation.y = -r.o;
    mesh.visible = !!r.active;
    const isSelected = stateStore.selected &&
      stateStore.selected.type === 'robot' &&
      stateStore.selected.team === teamName &&
      stateStore.selected.id === r.id;
    mesh.scale.setScalar(isSelected ? 1.12 : 1.0);
    mesh._bodyMaterial.emissive.setHex(isSelected ? 0x224a33 : 0x000000);
  }}
  for (const id in collection) {{
    if (!seen.has(parseInt(id, 10))) collection[id].visible = false;
  }}
}}

function getEntityObject(clientX, clientY) {{
  pointer.x = (clientX / window.innerWidth) * 2 - 1;
  pointer.y = -(clientY / window.innerHeight) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(scene.children, true);
  for (const hit of hits) {{
    let current = hit.object;
    while (current) {{
      if (current.userData && current.userData.type) return current;
      current = current.parent;
    }}
  }}
  return null;
}}

function getFieldPoint(clientX, clientY) {{
  pointer.x = (clientX / window.innerWidth) * 2 - 1;
  pointer.y = -(clientY / window.innerHeight) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const out = new THREE.Vector3();
  return raycaster.ray.intersectPlane(floorPlane, out);
}}

function applySelectionFromHit(hit) {{
  if (!hit || !hit.userData) return false;
  if (hit.userData.type === 'ball') {{
    stateStore.selected = {{ type: 'ball' }};
    updateSelectedLabel();
    return true;
  }}
  if (hit.userData.type === 'robot') {{
    stateStore.selected = {{
      type: 'robot',
      team: hit.userData.team,
      id: hit.userData.id,
    }};
    document.getElementById('robot-team').value = hit.userData.team;
    document.getElementById('robot-id').value = String(hit.userData.id);
    updateSelectedLabel();
    return true;
  }}
  return false;
}}

function handlePlacement(clientX, clientY) {{
  const point = getFieldPoint(clientX, clientY);
  if (!point) return;
  const worldY = -point.z;
  if (stateStore.placementMode === 'ball') {{
    sendAction('teleport_ball', {{ x: point.x, y: worldY, z: BALL_RADIUS }});
    stateStore.placementMode = 'none';
    return;
  }}
  if (stateStore.placementMode === 'robot' && stateStore.selected && stateStore.selected.type === 'robot') {{
    sendAction('teleport_robot', {{
      team: stateStore.selected.team,
      id: stateStore.selected.id,
      x: point.x,
      y: worldY,
    }});
    stateStore.placementMode = 'none';
  }}
}}

function animate() {{
  requestAnimationFrame(animate);

  if (stateStore.last) {{
    // Update ball
    ballMesh.position.set(stateStore.last.ball.x, stateStore.last.ball.z + BALL_RADIUS * 3, -stateStore.last.ball.y);
    ballMesh.scale.setScalar(stateStore.selected && stateStore.selected.type === 'ball' ? 1.2 : 1.0);
    updateRobotMeshes(stateStore.last.blue || [], blueRobots, 0x4488ff, 'blue');
    updateRobotMeshes(stateStore.last.yellow || [], yellowRobots, 0xffcc00, 'yellow');

    if (stateStore.followMode === 'ball') {{
      camera.lookAt(new THREE.Vector3(stateStore.last.ball.x, 0.3, -stateStore.last.ball.y));
    }} else if (stateStore.followMode === 'robot' && stateStore.selected && stateStore.selected.type === 'robot') {{
      const teamData = stateStore.selected.team === 'blue' ? stateStore.last.blue : stateStore.last.yellow;
      const robot = (teamData || []).find((entry) => entry.id === stateStore.selected.id);
      if (robot) camera.lookAt(new THREE.Vector3(robot.x, 0.3, -robot.y));
    }}

    if (stateStore.cameraPreset === 'current_robot' && stateStore.selected && stateStore.selected.type === 'robot') {{
      const teamData = stateStore.selected.team === 'blue' ? stateStore.last.blue : stateStore.last.yellow;
      const robot = (teamData || []).find((entry) => entry.id === stateStore.selected.id);
      if (robot) {{
        const forward = new THREE.Vector3(Math.cos(robot.o), 0, -Math.sin(robot.o));
        const base = new THREE.Vector3(robot.x, 0.6, -robot.y);
        camera.position.copy(base.clone().add(forward.clone().multiplyScalar(-1.7)).add(new THREE.Vector3(0, 0.7, 0)));
        camera.lookAt(base.clone().add(forward.clone().multiplyScalar(2.2)));
      }}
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
let isDragging = false, dragMoved = false, dragButton = null, prevMouse = {{ x: 0, y: 0 }};
renderer.domElement.addEventListener('mousedown', (e) => {{
  isDragging = true;
  dragMoved = false;
  dragButton = e.button;
  prevMouse = {{ x: e.clientX, y: e.clientY }};
}});
renderer.domElement.addEventListener('mousemove', (e) => {{
  if (!isDragging) return;
  const rawDx = e.clientX - prevMouse.x;
  const rawDy = e.clientY - prevMouse.y;
  if (Math.abs(rawDx) + Math.abs(rawDy) > 2) dragMoved = true;
  if (dragButton === 0) {{
    const dx = rawDx * 0.005;
    const dy = rawDy * 0.005;
    const pos = camera.position.clone();
    const angle = Math.atan2(pos.z, pos.x) - dx;
    const dist = Math.sqrt(pos.x * pos.x + pos.z * pos.z);
    camera.position.x = Math.cos(angle) * dist;
    camera.position.z = Math.sin(angle) * dist;
    camera.position.y = Math.max(1, camera.position.y + dy * 2);
    camera.lookAt(0, 0, 0);
  }} else if (dragButton === 2) {{
    const right = new THREE.Vector3();
    camera.getWorldDirection(right);
    right.cross(camera.up).normalize();
    const forward = new THREE.Vector3();
    forward.crossVectors(camera.up, right).normalize();
    camera.position.addScaledVector(right, -rawDx * 0.012);
    camera.position.addScaledVector(forward, rawDy * 0.012);
  }}
  prevMouse = {{ x: e.clientX, y: e.clientY }};
}});
renderer.domElement.addEventListener('mouseup', (e) => {{
  if (!dragMoved) {{
    if (!applySelectionFromHit(getEntityObject(e.clientX, e.clientY))) {{
      handlePlacement(e.clientX, e.clientY);
    }}
  }}
  isDragging = false;
  dragButton = null;
}});
renderer.domElement.addEventListener('wheel', (e) => {{
  const factor = e.deltaY > 0 ? 1.1 : 0.9;
  camera.position.multiplyScalar(factor);
  camera.lookAt(0, 0, 0);
}});
</script>
</body>
</html>"""
