#!/usr/bin/env python3
"""Exercise the Linux artifacts with a pre-staged GGUF under mrig."""

import errno
import fcntl
import http.client
import json
import os
import re
import select
import subprocess
import termios
import time
from pathlib import Path
from statistics import median

models = Path(os.environ["MRIG_MODELS"])
binary = models / "magnitude-engine"
model_args = [
    "--model", str(models / "qwen35.gguf"),
    "--device", "cpu", "--context-tokens", "1024", "--prefill-tokens", "32",
    "--no-projector", "--method", "plain", "--cache-dir", str(models / "kernels"),
    "--tuning-budget", "0.1",
]
prompt = "What is the capital of France? Reply with just the city name."


def check_answer(answer):
    assert re.search(r"\bParis\b", answer, re.IGNORECASE), repr(answer)


def terminal_chat():
    master, slave = os.openpty()

    def take_terminal():
        os.setsid()
        fcntl.ioctl(0, termios.TIOCSCTTY, 0)

    process = subprocess.Popen(
        [binary, "chat", *model_args, "--no-thinking", "--max-tokens", "512",
         "--temperature", "0.7", "--top-k", "1", "--top-p", "0.95",
         "--repetition-penalty", "1.05", "--seed", "42"],
        stdin=slave, stdout=slave, stderr=slave, preexec_fn=take_terminal,
    )
    os.close(slave)
    pending = b""

    def until(needle, seconds=90):
        nonlocal pending
        deadline = time.monotonic() + seconds
        while needle not in pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([master], [], [], remaining)[0]:
                raise AssertionError(f"waiting for {needle!r}: {pending[-4000:]!r}")
            try:
                chunk = os.read(master, 4096)
            except OSError as error:
                if error.errno != errno.EIO:
                    raise
                chunk = b""
            if not chunk:
                raise AssertionError(f"chat ended waiting for {needle!r}: {pending[-4000:]!r}")
            pending += chunk
        before, _, pending = pending.partition(needle)
        return before

    try:
        startup = until(b"> ", seconds=240)
        assert b" INFO " not in startup, startup
        os.write(master, b"/unknown\n")
        until(b"Unknown command.")
        until(b"> ")
        os.write(master, b"/help\n")
        until(b"Ctrl+C interrupts a reply.")
        until(b"> ")
        os.write(master, b"Write the numbers 1 through 1000 in order, one per line.\n")
        until(b"one per line.\r\n")
        time.sleep(0.5)
        os.write(master, b"\x03")
        until(b"[interrupted]")
        until(b"> ")
        os.write(master, prompt.encode() + b"\n")
        answer = until(b"> ").decode(errors="replace")
        check_answer(answer)
        assert "[thinking]" not in answer, answer
        assert "generated, TTFT" in answer, answer
        assert "[end of generation]" in answer, answer
        os.write(master, b"/exit\n")
        assert process.wait(timeout=30) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        os.close(master)
    print("Terminal chat returned Paris after Ctrl+C.")


def api_chat():
    refused = subprocess.run(
        [binary, "serve", "--host", "0.0.0.0"], capture_output=True, text=True, timeout=30,
    )
    assert refused.returncode and "loopback" in refused.stderr, refused.stderr
    process = subprocess.Popen(
        [binary, "serve", *model_args, "--served-model", "ci", "--port", "0"],
        stderr=subprocess.PIPE, text=True,
    )
    try:
        assert process.stderr is not None
        for line in process.stderr:
            match = re.search(r"serving http://127\.0\.0\.1:(\d+)/", line)
            if match:
                break
        else:
            raise AssertionError("server exited before opening the loopback listener")
        connection = http.client.HTTPConnection("127.0.0.1", int(match[1]), timeout=90)
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps({
                "model": "ci", "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0, "max_completion_tokens": 32, "reasoning_effort": "none",
            }), {"Content-Type": "application/json"})
            response = connection.getresponse()
            body = json.loads(response.read())
            assert response.status == 200, body
            check_answer(body["choices"][0]["message"]["content"])
            assert body["choices"][0]["finish_reason"] == "stop", body
        finally:
            connection.close()
    finally:
        process.terminate()
        process.communicate(timeout=30)
    print("Loopback chat completions returned Paris.")


if os.environ["MAGNITUDE_CI_VARIANT"] == "server-vulkan":
    api_chat()
else:
    terminal_chat()
    result = subprocess.run(
        [binary, "bench", *model_args, "--no-thinking", "--max-tokens", "128", "--runs", "3"],
        check=True, stdout=subprocess.PIPE, text=True, timeout=420,
    )
    rounds = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(rounds) == 3 and all(row["output_tokens"] == 128 for row in rounds), rounds
    assert all(row["termination"] == "token limit" for row in rounds), rounds
    print(result.stdout, end="")
    print(f'Warm rounds median decode {median(row["decode_tokens_per_second"] for row in rounds[1:]):.2f} tok/s')
    (Path(os.environ["MRIG_RUN"]) / "benchmark.jsonl").write_text(result.stdout)
