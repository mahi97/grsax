"""Launch grsax realtime simulator + browser GUI in one command.

Usage:
    python run_gui.py [--gui-port 8080] [--ws-port 9090] [-v]

Then from your LOCAL machine, SSH tunnel:
    ssh -L 8080:localhost:8080 -L 9090:localhost:9090 <user>@<server>

Open http://localhost:8080 in your browser.
"""

import argparse
import asyncio
import logging

from grsax.config import make_config
from grsax.gui.app import serve_gui
from grsax.realtime.server import GrsaxServer


async def run_all(args):
    server = GrsaxServer(cfg=make_config(), n_blue=args.blue, n_yellow=args.yellow)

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
    print(f"")
    print(f"  From your local machine, run:")
    print(f"    ssh -L {args.gui_port}:localhost:{args.gui_port} "
          f"-L {args.ws_port}:localhost:{args.ws_port} <user>@<server>")
    print(f"  Then open http://localhost:{args.gui_port} in your browser.")
    print(f"{'='*60}\n")

    await server.run()


def main():
    parser = argparse.ArgumentParser(description="grsax simulator + browser GUI")
    parser.add_argument("--gui-port", type=int, default=8080, help="GUI HTTP port")
    parser.add_argument("--ws-port", type=int, default=9090, help="WebSocket port")
    parser.add_argument("--blue", type=int, default=11, help="Number of blue robots")
    parser.add_argument("--yellow", type=int, default=11, help="Number of yellow robots")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
