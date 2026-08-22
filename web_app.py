"""
Zero-dependency HTTP Web Server and REST API for Aster & Row Support Agent.
Uses Python standard library http.server.
Usage:
    python web_app.py
"""

import http.server
import json
import os
import urllib.parse
from pathlib import Path

from agent.agent import SupportAgent
from agent.order_service import OrderService
from evaluation.run import run_evaluations
from agent.config import BASE_DIR, LOGS_DIR

agent = SupportAgent()
order_service = OrderService()


class AgentRequestHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/" or parsed.path == "/index.html":
            template_path = BASE_DIR / "templates" / "index.html"
            content = template_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        elif parsed.path == "/api/orders":
            safe_orders = []
            for order_id, order in order_service.orders_by_id.items():
                safe_orders.append(
                    {
                        "order_id": order_id,
                        "status": order.get("status"),
                        "carrier": order.get("carrier"),
                        "estimated_delivery": order.get("estimated_delivery")
                        if order.get("status") not in ("cancelled", "returned")
                        else None,
                        "items_count": len(order.get("items", [])),
                    }
                )
            body = json.dumps({"orders": sorted(safe_orders, key=lambda x: x["order_id"])}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        else:
            self.send_error(404, "Not Found")

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        content_length = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_length).decode("utf-8") if content_length > 0 else "{}"
        
        try:
            payload = json.loads(post_data) if post_data else {}
        except Exception:
            payload = {}

        if parsed.path == "/api/chat":
            message = payload.get("message", "").strip()
            session_id = payload.get("session_id")

            if not message:
                body = json.dumps({"error": "Message is required"}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            resp = agent.process_message(message, session_id=session_id)

            trace_file = sorted(LOGS_DIR.glob("*.jsonl"))
            last_trace = {}
            if trace_file:
                try:
                    with open(trace_file[-1], "r", encoding="utf-8") as f:
                        lines = f.readlines()
                        if lines:
                            last_trace = json.loads(lines[-1])
                except Exception:
                    pass

            result = {
                "response": resp.response,
                "citations": resp.citations,
                "handoff": resp.handoff,
                "tool_called": resp.tool_called,
                "tool_arguments": resp.tool_arguments,
                "trace_id": resp.trace_id,
                "trace": last_trace,
            }
            body = json.dumps(result).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        elif parsed.path == "/api/reset":
            session_id = payload.get("session_id")
            if session_id:
                agent.session_manager.reset_session(session_id)
            body = json.dumps({"status": "success"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        elif parsed.path == "/api/evaluate":
            report = run_evaluations(save_results=True)
            body = json.dumps(report).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        else:
            self.send_error(404, "Not Found")


def run_server():
    port = int(os.getenv("PORT", 8080))
    host = os.getenv("HOST", "127.0.0.1")
    server_address = (host, port)
    httpd = http.server.HTTPServer(server_address, AgentRequestHandler)
    print(f"🚀 Aster & Row Support Agent Web UI running on http://{host}:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        httpd.server_close()


if __name__ == "__main__":
    run_server()
