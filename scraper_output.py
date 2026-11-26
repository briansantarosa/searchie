"""Bounded scraper output and subprocess cleanup shared by full-page reads."""
import asyncio
import os
import signal


class ScraperOutputTooLarge(ValueError):
    pass


async def read_bounded(stream, max_bytes: int) -> bytes:
    body = bytearray()
    while True:
        chunk = await stream.read(min(65536, max_bytes + 1 - len(body)))
        if not chunk:
            return bytes(body)
        body.extend(chunk)
        if len(body) > max_bytes:
            raise ScraperOutputTooLarge(
                f"Scraper output exceeds {max_bytes} byte limit; no partial page returned"
            )


def public_browser_env() -> dict:
    # Do not inherit a private-network opt-in or a proxy that bypasses the
    # browser's connection-time DNS checks. Obscura's default protection stays on.
    return {k: v for k, v in os.environ.items()
            if k.upper() not in {"OBSCURA_ALLOW_PRIVATE_NETWORK", "HTTP_PROXY",
                                 "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"}}


async def bounded_process_output(proc, max_bytes: int) -> tuple[bytes, bytes]:
    readers = [asyncio.create_task(read_bounded(proc.stdout, max_bytes)),
               asyncio.create_task(read_bounded(proc.stderr, 65536))]
    try:
        stdout, stderr = await asyncio.gather(*readers)
        await proc.wait()
        return stdout, stderr
    finally:
        for task in readers:
            task.cancel()
        await asyncio.gather(*readers, return_exceptions=True)


async def stop_process_group(proc) -> None:
    # Full-page processes start in their own session. Kill the whole group,
    # including worker children, even if the parent has already exited.
    # P2.3 (2026-11-25): pid is validated so a non-int (mocked in tests,
    # already-reaped object) degrades to a plain wait instead of raising.
    pid = getattr(proc, "pid", None)
    if isinstance(pid, int) and pid > 0:
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    await proc.wait()
