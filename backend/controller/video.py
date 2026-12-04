"""Read-only scrcpy 5.0.1 video over the selected device's ADB tunnel."""
import asyncio
from contextlib import suppress
import os
from pathlib import Path
import secrets
import struct
import subprocess
import time

SCRCPY_VERSION = "5.0.1"
SESSION = 1 << 63
CONFIG = 1 << 62


class PhoneVideo:
    """Continuous USB video preview powered by scrcpy 5.0.1 and PyAV."""

    def __init__(self, adb):
        self.adb = adb
        self.frame = None
        self.last_frame_monotonic = 0.0
        self.sequence = 0
        self.changed = asyncio.Event()
        self.error = None
        self._pushed_server = False

    def server_path(self):
        """Locate the bundled or configured scrcpy-server executable."""
        configured = os.getenv("SCRCPY_SERVER_PATH")
        if configured:
            return Path(configured)
        exe = getattr(self.adb, "executable", None)
        return Path(exe).parent / "scrcpy-server" if exe else None

    async def wait_for_frame(self, after, timeout):
        """Wait for the next decoded H.264 frame beyond sequence `after`."""
        if self.sequence == after:
            self.changed.clear()
            await asyncio.wait_for(self.changed.wait(), timeout)
        return self.sequence, self.frame

    async def run(self):
        """Maintain the continuous video stream loop with reconnect backoff."""
        try:
            import av
        except ImportError:
            self.error = "Install PyAV to enable continuous USB video."
            return
        server = self.server_path()
        if server is None or not server.is_file():
            self.error = "Set SCRCPY_SERVER_PATH to the scrcpy 5.0.1 server to enable continuous video."
            return
        if self.adb is not None:
            with suppress(RuntimeError, OSError, TimeoutError):
                await self.adb.run("shell", "svc", "power", "stayon", "usb", timeout=3)
        while True:
            try:
                await self.read_stream(av, server)
            except (OSError, ValueError, RuntimeError, EOFError, TimeoutError, av.error.FFmpegError) as error:
                self.error = str(error) or "USB video disconnected."
                self._pushed_server = False
                if time.monotonic() - self.last_frame_monotonic > 4.0:
                    self.frame = None
                await asyncio.sleep(0.35)

    async def _connect_socket(self, process, port: int):
        reader = writer = None
        for _ in range(35):
            if process.returncode is not None:
                detail = ""
                if process.stderr:
                    detail = (await process.stderr.read()).decode(errors="replace").strip()
                raise RuntimeError(detail or "scrcpy-server exited before opening video.")
            with suppress(OSError, asyncio.IncompleteReadError, TimeoutError):
                reader, writer = await asyncio.open_connection("127.0.0.1", port)
                if await asyncio.wait_for(reader.readexactly(1), 0.35) == b"\0":
                    return reader, writer
            if writer:
                writer.close()
                with suppress(OSError):
                    await writer.wait_closed()
                writer = None
            await asyncio.sleep(0.08)
        raise RuntimeError("The phone did not open the scrcpy video socket.")

    async def _decode_stream(self, reader, process, av) -> None:
        decoder = None
        config = b""
        while True:
            try:
                header = await asyncio.wait_for(reader.readexactly(12), 12)
            except TimeoutError:
                if process.returncode is not None:
                    raise RuntimeError("scrcpy-server stopped unexpectedly.")
                continue
            marks, size = struct.unpack(">QI", header)
            if marks & SESSION:
                decoder = av.CodecContext.create("h264", "r")
                decoder.thread_count = 1
                config = b""
                continue
            if decoder is None or not 0 < size <= 8_000_000:
                raise RuntimeError("Invalid packet in the scrcpy video stream.")
            packet = await asyncio.wait_for(reader.readexactly(size), 8)
            if marks & CONFIG:
                config += packet
                continue
            received_at = time.time()
            pictures = await asyncio.to_thread(decoder.decode, av.Packet(config + packet))
            config = b""
            if pictures:
                self.frame = (pictures[-1], received_at)
                self.last_frame_monotonic = time.monotonic()
                self.sequence += 1
                self.error = None
                self.changed.set()

    async def _cleanup_stream(self, writer, process, port: int | None) -> None:
        if writer:
            writer.close()
            with suppress(OSError):
                await writer.wait_closed()
        if process and process.returncode is None:
            with suppress(ProcessLookupError):
                process.terminate()
            await process.wait()
        if port:
            with suppress(RuntimeError, OSError, TimeoutError):
                await self.adb.run("forward", "--remove", f"tcp:{port}")

    async def read_stream(self, av, server) -> None:
        """Launch scrcpy-server on ADB device, open tunnel socket, and decode H.264 video."""
        session = f"{secrets.randbits(31):08x}"
        remote = f"/data/local/tmp/autoclash-scrcpy-{SCRCPY_VERSION}.jar"
        port = process = writer = None
        try:
            if not self._pushed_server:
                await self.adb.run("push", str(server), remote, timeout=10)
                self._pushed_server = True
            response = await self.adb.run("forward", "tcp:0", f"localabstract:scrcpy_{session}")
            port = int(response.strip())
            process = await asyncio.create_subprocess_exec(
                self.adb.executable, "-s", self.adb.serial, "shell", f"CLASSPATH={remote}",
                "app_process", "/", "com.genymobile.scrcpy.Server", SCRCPY_VERSION, f"scid={session}",
                "tunnel_forward=true", "audio=false", "control=false", "cleanup=false",
                "send_device_meta=false", "video_codec=h264", "max_size=960", "max_fps=30",
                "video_bit_rate=2000000", "log_level=warn",
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            reader, writer = await self._connect_socket(process, port)
            if await asyncio.wait_for(reader.readexactly(4), 6) != b"h264":
                raise RuntimeError("The phone returned an unsupported video codec.")
            await self._decode_stream(reader, process, av)
        finally:
            await self._cleanup_stream(writer, process, port)
