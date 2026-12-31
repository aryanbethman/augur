"""augur.verify.client: a network failure costs the call it hit, not the whole real-GPU run."""

import asyncio
import csv
import json

from augur.trace.workload import Workload
from augur.verify.client import Client, main


def trace(tmp_path, n=2):
    path = tmp_path / "trace.jsonl"
    path.write_text("".join(json.dumps({"input_toks": 8, "output_toks": 4, "arrival_time_ns": 0}) + "\n"
                            for _ in range(n)))
    return str(path)


async def with_server_that_hangs_up(run):
    async def hang_up(reader, writer):
        await reader.read(100)
        writer.close()

    server = await asyncio.start_server(hang_up, "127.0.0.1", 0)
    async with server:
        return await run(f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")


def test_dropped_connections_are_recorded_and_the_results_still_written(tmp_path, capsys):
    out = tmp_path / "new" / "folder" / "real.csv"

    async def run(url):
        return await asyncio.to_thread(main, ["--url", url, "--model", "m", "--workload", trace(tmp_path),
                                              "--output", str(out)])

    assert asyncio.run(with_server_that_hangs_up(run)) == 1
    with open(out) as f:
        assert list(csv.DictReader(f)) == []
    summary = json.loads(capsys.readouterr().out)
    assert summary["failed"] == 2
    assert summary["clock_start_ns"] > 0


def test_a_timeout_fails_only_its_call(tmp_path):
    class TimedOut:
        def post(self, url, json, headers):
            raise TimeoutError("no response")

    workload = Workload(trace(tmp_path, 1), filler_vocab=1000 + 1)
    client = Client("http://unused", "m", workload, None)
    asyncio.run(client._send(TimedOut(), next(iter(workload.entries()))))
    assert client.failed == [("req_0", "TimeoutError: no response")]
    assert client.recorder.done == []


def test_a_call_given_up_closes_its_connection_and_ends_its_session(tmp_path):
    """The server streams one token and then nothing: the client leaves after 0.2 s, and the session with it."""
    closed = []

    async def stall(reader, writer):
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
        line = b'data: {"choices": [{"token_ids": [5], "text": "a"}]}\n\n'
        writer.write(hex(len(line))[2:].encode() + b"\r\n" + line + b"\r\n")
        await writer.drain()
        while await reader.read(1000):  # the rest of the request, then the end of the connection
            pass
        closed.append(True)
        writer.close()

    path = tmp_path / "s.jsonl"
    call = {"input_toks": 8, "output_toks": 4, "tool_duration_ns": 0}
    path.write_text(json.dumps({"session_id": "s", "arrival_time_ns": 0, "sub_requests": [call, call]}) + "\n")

    async def go():
        server = await asyncio.start_server(stall, "127.0.0.1", 0)
        async with server:
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            client = Client(url, "m", Workload(str(path), filler_vocab=2000), None, request_timeout_s=0.2)
            rec = await client.run()
            await asyncio.sleep(0.1)
            return client, rec
    client, rec = asyncio.run(go())
    assert [(r.call_id, len(r.token_times)) for r in rec.cancelled] == [("s#0", 1)] and not rec.done and not client.failed
    assert closed == [True]


def test_the_call_id_travels_in_a_header_not_in_the_body(tmp_path):
    """vLLM reads both; the vLLM Router gives no cache credit to a request whose body has a field it does not know."""
    sent = []

    class Refuses:
        def post(self, url, json, headers):
            sent.append((json, headers))
            raise TimeoutError("no response")

    workload = Workload(trace(tmp_path, 1), filler_vocab=1000 + 1)
    client = Client("http://unused", "m", workload, None)
    asyncio.run(client._send(Refuses(), next(iter(workload.entries()))))
    body, headers = sent[0]
    assert headers == {"X-Request-Id": "augur.req_0."}
    assert "request_id" not in body
