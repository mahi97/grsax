"""Launch grsax realtime simulator + browser GUI in one command.

Usage:
    python run_gui.py [--gui-port 8080] [--ws-port 9090] [--control-blue coach] [--control-yellow coach] [-v]

Then from your LOCAL machine, SSH tunnel:
    ssh -L 8080:localhost:8080 -L 9090:localhost:9090 <user>@<server>

Open http://localhost:8080 in your browser.
"""

import argparse
import asyncio
import logging

from grsax.config import DIV_B_FIELD, CommConfig, SimConfig, make_config
from grsax.gui.app import serve_gui
from grsax.realtime.server import GrsaxServer


async def run_all(args):
    overrides = {}
    if args.division == "B":
        overrides["field"] = DIV_B_FIELD
    if args.dt is not None:
        overrides["sim"] = SimConfig(dt=args.dt)
    comm_kw = {}
    if args.command_port != 20011:
        comm_kw["command_listen_port"] = args.command_port
    if args.vision_port != 10020:
        comm_kw["vision_multicast_port"] = args.vision_port
    if comm_kw:
        overrides["comm"] = CommConfig(**comm_kw)
    cfg = make_config(division=args.division, robots_per_team=max(args.blue, args.yellow), **overrides)
    server = GrsaxServer(
        cfg=cfg,
        n_blue=args.blue,
        n_yellow=args.yellow,
        control_blue=args.control_blue,
        control_yellow=args.control_yellow,
        referee_mode=args.referee_mode,
        scenario=args.scenario,
        proof_dir=args.proof_dir,
        gc_referee_addr=args.gc_referee_addr,
        gc_referee_port=args.gc_referee_port,
    )

    # Start WebSocket bridge for GUI
    await server.start_websocket(port=args.ws_port)

    # Start GUI HTTP server as a background task
    asyncio.create_task(
        serve_gui(ws_url=f"ws://localhost:{args.ws_port}", port=args.gui_port)
    )

    print(f"\n{'='*60}")
    print(f"  grsax simulator running!")
    print(f"  GUI:       http://localhost:{args.gui_port}")
    print(f"  WebSocket: ws://localhost:{args.ws_port}")
    print(f"  Controls:  blue={args.control_blue}, yellow={args.control_yellow}")
    print(f"  Referee:   requested={args.referee_mode}")
    if args.referee_mode == "gc":
        print(f"  GC Feed:   {args.gc_referee_addr}:{args.gc_referee_port}")
    print(f"  Scenario:  {args.scenario or 'kickoff match'}")
    if args.proof_dir:
        print(f"  Proof dir: {args.proof_dir}")
    print(f"")
    print(f"  From your local machine, run:")
    print(f"    ssh -L {args.gui_port}:localhost:{args.gui_port} "
          f"-L {args.ws_port}:localhost:{args.ws_port} <user>@<server>")
    print(f"  Then open http://localhost:{args.gui_port} in your browser.")
    print(f"{'='*60}\n")

    await server.run()


def main():
    parser = argparse.ArgumentParser(description="grsax autonomous match + browser GUI")
    parser.add_argument("--gui-port", type=int, default=8080, help="GUI HTTP port")
    parser.add_argument("--ws-port", type=int, default=9090, help="WebSocket port")
    parser.add_argument("--blue", type=int, default=11, help="Number of blue robots")
    parser.add_argument("--yellow", type=int, default=11, help="Number of yellow robots")
    parser.add_argument("--control-blue", choices=["manual", "coach"], default="coach", help="Blue team control mode")
    parser.add_argument("--control-yellow", choices=["manual", "coach"], default="coach", help="Yellow team control mode")
    parser.add_argument("--referee-mode", choices=["builtin", "gc"], default="builtin", help="Referee authority mode")
    parser.add_argument("--scenario", type=str, default="full_11v11", help="Startup scenario name")
    parser.add_argument("--proof-dir", type=str, default=None, help="Optional proof bundle output directory")
    parser.add_argument("--gc-referee-addr", type=str, default="224.5.23.1", help="Official GC referee multicast/unicast address")
    parser.add_argument("--gc-referee-port", type=int, default=10003, help="Official GC referee UDP port")
    parser.add_argument("--division", choices=["A", "B"], default="A", help="Division")
    parser.add_argument("--vision-port", type=int, default=10020, help="SSL-Vision multicast port")
    parser.add_argument("--command-port", type=int, default=20011, help="Command listen port")
    parser.add_argument("--dt", type=float, default=None, help="Simulation timestep (s)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
