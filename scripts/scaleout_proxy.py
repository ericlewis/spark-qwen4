#!/usr/bin/env python3
"""Zero-buffering async least-inflight TCP/HTTP proxy across independent vLLM TP replicas.
Returns HTTP 503 on /health and /v1/models until ALL backend replicas report HTTP 200.
"""
import asyncio
import sys
import urllib.request

LISTEN_PORT = int(sys.argv[1])
BACKENDS = [b.strip() for b in sys.argv[2].split(",") if b.strip()]  # host:port,...
inflight = [0] * len(BACKENDS)
rr_cursor = 0
all_ready = False


def check_all_ready() -> bool:
    for hp in BACKENDS:
        try:
            with urllib.request.urlopen(f"http://{hp}/v1/models", timeout=1.5) as r:
                if r.status != 200:
                    return False
        except Exception:
            return False
    return True


async def readiness_poller():
    global all_ready
    while True:
        ok = await asyncio.to_thread(check_all_ready)
        all_ready = ok
        await asyncio.sleep(2.0 if not ok else 10.0)


def pick_backend() -> int:
    global rr_cursor
    best_idx = 0
    best_load = None
    n = len(BACKENDS)
    for offset in range(n):
        idx = (rr_cursor + offset) % n
        load = inflight[idx]
        if best_load is None or load < best_load:
            best_load = load
            best_idx = idx
    rr_cursor = (best_idx + 1) % n
    return best_idx


async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
    try:
        while True:
            chunk = await reader.read(65536)
            if not chunk:
                break
            writer.write(chunk)
            await writer.drain()
    except Exception:
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def handle_client(client_r: asyncio.StreamReader, client_w: asyncio.StreamWriter):
    global all_ready
    first = await client_r.read(65536)
    if not first:
        client_w.close()
        return

    if not all_ready and (b"GET /v1/models" in first[:128] or b"GET /health" in first[:128]):
        ok = await asyncio.to_thread(check_all_ready)
        all_ready = ok
        if not ok:
            body = b'{"status":"starting_replicas"}'
            resp = (
                b"HTTP/1.1 503 Service Unavailable\r\n"
                b"Content-Type: application/json\r\n"
                b"Connection: close\r\n"
                + f"Content-Length: {len(body)}\r\n\r\n".encode()
                + body
            )
            client_w.write(resp)
            await client_w.drain()
            client_w.close()
            return

    idx = pick_backend()
    host, port_s = BACKENDS[idx].split(":")
    inflight[idx] += 1
    try:
        up_r, up_w = await asyncio.open_connection(host, int(port_s))
        # Ensure Connection: close so each request cleanly load-balances
        if b"\r\nConnection:" not in first and b"\r\nconnection:" not in first:
            first = first.replace(b"\r\n", b"\r\nConnection: close\r\n", 1)
        up_w.write(first)
        await up_w.drain()
        await asyncio.gather(pipe(client_r, up_w), pipe(up_r, client_w))
    except Exception:
        try:
            client_w.close()
        except Exception:
            pass
    finally:
        inflight[idx] -= 1


async def main():
    asyncio.create_task(readiness_poller())
    srv = await asyncio.start_server(handle_client, "0.0.0.0", LISTEN_PORT, backlog=1024)
    print(f"Scale-out proxy listening on 0.0.0.0:{LISTEN_PORT} -> {BACKENDS}", flush=True)
    async with srv:
        await srv.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
