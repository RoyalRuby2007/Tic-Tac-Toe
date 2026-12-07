import json
import sys
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


WEB = Path(__file__).resolve().parent
sys.path.insert(0, str(WEB.parent))

from uctlab.scheduling.astar import AStar
from uctlab.scheduling.model import MENU, Order
from uctlab.scheduling.policies import FIFO, ShortestFirst
from uctlab.scheduling.simulator import KitchenSimulator


POLICIES = {
    "FIFO": FIFO(),
    "SPT": ShortestFirst(),
    "A*": AStar(),
}


def parse_orders(data):
    if not isinstance(data, list) or not 1 <= len(data) <= 12:
        raise ValueError("Mỗi ca cần từ 1 đến 12 đơn.")

    orders = []
    seen = set()

    for item in data:
        if not isinstance(item, dict):
            raise ValueError("Đơn không hợp lệ.")

        code = item.get("id")
        arrival = item.get("arrival")
        broth = item.get("broth")

        if not isinstance(code, str) or not 1 <= len(code.strip()) <= 30:
            raise ValueError("Mã đơn không hợp lệ.")

        code = code.strip()
        if code in seen:
            raise ValueError("Mã đơn bị trùng.")

        if type(arrival) is not int or not 0 <= arrival <= 120:
            raise ValueError("Phút gọi phải từ 0 đến 120.")

        if not isinstance(broth, str) or broth not in MENU:
            raise ValueError("Món không hợp lệ.")

        seen.add(code)
        orders.append(Order(code, arrival, broth))

    return orders


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def json_reply(self, status, value):
        data = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.reply(status, data, "application/json; charset=utf-8")

    def do_GET(self):
        if urlsplit(self.path).path != "/":
            self.send_error(404)
            return

        page = WEB / "static" / "hotpot.html"
        self.reply(200, page.read_bytes(), "text/html; charset=utf-8")

    def do_POST(self):
        if urlsplit(self.path).path != "/compare":
            self.send_error(404)
            return

        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 16_000:
                raise ValueError("Kích thước dữ liệu không hợp lệ.")

            data = json.loads(self.rfile.read(size))
            orders = parse_orders(data)

        except ValueError as error:
            self.json_reply(400, {"error": str(error)})
            return

        simulator = KitchenSimulator()
        plans = {
            name: [asdict(batch) for batch in simulator.run(orders, policy)]
            for name, policy in POLICIES.items()
        }
        self.json_reply(200, plans)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8001), Handler) as server:
        print("Mo http://localhost:8001 | Ctrl+C de dung.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass