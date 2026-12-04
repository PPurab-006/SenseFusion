"""Read-only SenseFusion Cockpit browser viewer for side-by-side Gazebo demos.

Launches Playwright Chromium pointed at the Cockpit UI while intercepting and dropping
outbound `live_input` WebSocket / HTTP frames from `useLiveEdgeCapture`, preventing the
20 Hz dual-producer race condition against Gazebo's 10 Hz `bridge_node.py` stream.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Optional

INIT_BLOCK_LIVE_INPUT_JS = """
(() => {
  const origSend = WebSocket.prototype.send;
  WebSocket.prototype.send = function(data) {
    if (typeof data === "string") {
      try {
        const parsed = JSON.parse(data);
        if (parsed && parsed.type === "live_input") {
          return;
        }
      } catch (_err) {
        // pass through non-JSON frames untouched
      }
    }
    return origSend.call(this, data);
  };
})();
"""


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SenseFusion Read-Only Gazebo Cockpit Viewer")
    parser.add_argument("--url", default="http://127.0.0.1:3000", help="Cockpit Next.js URL")
    args = parser.parse_args(argv)

    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=False)
        context = browser.new_context(viewport={"width": 1320, "height": 840})
        context.add_init_script(INIT_BLOCK_LIVE_INPUT_JS)
        page = context.new_page()
        page.route("**/api/live/ingest", lambda route: route.abort())
        print(f"[GazeboViewer] Opening read-only Cockpit at {args.url} (browser live_input suppressed)...")
        page.goto(args.url, wait_until="domcontentloaded")
        try:
            while browser.is_connected() and not page.is_closed():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            try:
                browser.close()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
