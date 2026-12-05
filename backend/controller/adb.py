"""Async ADB bridge and RealGameController hardware execution & confirmation loop."""
import asyncio
from contextlib import suppress
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from time import monotonic, time

from backend.models import CalibrationConfig, GameState, HandCard, Position
from backend.utils import atomic_write_json

_SAFE_SERIAL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SAFE_ADDR_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,118}(:[0-9]{1,5})?$")

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CALIBRATION_PATH = DATA_DIR / "calibration.json"
LOCAL_CALIBRATION_PATH = DATA_DIR / "calibration.local.json"
GAME_PACKAGE = "com.supercell.clashroyale"


def load_calibration() -> dict:
    for path in (LOCAL_CALIBRATION_PATH, CALIBRATION_PATH):
        if path.is_file() and not path.is_symlink():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
    return CalibrationConfig(
        arena=[
            0.068,
            0.173,
            0.931,
            0.714,
        ],
        slots=[
            [0.23492063492063492, 0.8667642752562226, 0.3873015873015873, 0.9399707174231332],
            [0.4222222222222222, 0.8667642752562226, 0.5746031746031746, 0.9399707174231332],
            [0.6095238095238096, 0.8667642752562226, 0.7587301587301587, 0.9399707174231332],
            [0.8, 0.8667642752562226, 0.9492063492063492, 0.9399707174231332],
        ],
        elixir=[
            0.26666666666666666,
            0.9780380673499268,
            0.9619047619047619,
            0.9897510980966325,
        ],
        card_threshold=0.88,
        elixir_hsv=[[123, 85, 75], [179, 255, 255]],
    ).model_dump()


def reset_calibration() -> dict:
    if LOCAL_CALIBRATION_PATH.is_file():
        LOCAL_CALIBRATION_PATH.unlink()
    return load_calibration()


def save_calibration(config: CalibrationConfig) -> dict:
    data = config.model_dump()
    for bounds in [data["arena"], *data["slots"], data["elixir"]]:
        if len(bounds) != 4 or not (0 <= bounds[0] < bounds[2] <= 1 and 0 <= bounds[1] < bounds[3] <= 1):
            raise ValueError("Every calibration region must be a non-empty rectangle inside the phone frame.")
    atomic_write_json(LOCAL_CALIBRATION_PATH, data, indent=2)
    return data


def find_adb(explicit: str | None = None) -> str | None:
    """Locate adb.exe via explicit path, ADB env, PATH, or standard Android SDK locations."""
    if explicit:
        return explicit
    if os.getenv("ADB"):
        return os.getenv("ADB")
    on_path = shutil.which("adb")
    if on_path:
        return on_path
    candidates = [
        Path(os.getenv("LOCALAPPDATA", "")) / "Android" / "Sdk" / "platform-tools" / "adb.exe",
        Path("C:/platform-tools/adb.exe"),
        Path("C:/Android/platform-tools/adb.exe"),
        DATA_DIR.parent / "tools" / "platform-tools" / "adb.exe",
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


class AdbController:
    """Async ADB wrapper for device discovery, screen capture, and input injection."""

    def __init__(self, serial: str | None = None, executable: str | None = None):
        if serial is not None and not _SAFE_SERIAL_RE.fullmatch(serial):
            raise ValueError("Invalid ADB device serial.")
        self.serial = serial
        resolved = find_adb(executable)
        if resolved and resolved.startswith("-"):
            raise ValueError("Invalid ADB executable path.")
        self.executable = resolved

    def is_installed(self) -> bool:
        """Return True when an ADB executable has been resolved."""
        return bool(self.executable)

    async def run(self, *args: str, selected: bool = True, timeout: float = 5) -> bytes:
        """Execute an ADB subcommand with strict process cleanup on timeout/cancel."""
        if not self.executable:
            raise RuntimeError("ADB is missing. Add Android platform-tools to PATH.")
        if selected and not self.serial:
            raise RuntimeError("Select an ADB device first.")
        prefix = ["-s", self.serial] if selected else []
        process = await asyncio.create_subprocess_exec(
            self.executable,
            *prefix,
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout)
        except (TimeoutError, asyncio.CancelledError) as error:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
            await process.communicate()
            if isinstance(error, TimeoutError):
                raise TimeoutError(f"ADB {args[0]} timed out after {timeout:g} seconds.") from error
            raise
        if process.returncode:
            raise RuntimeError(stderr.decode(errors="replace").strip() or "ADB command failed.")
        return stdout

    async def start_server(self) -> None:
        await self.run("start-server", selected=False, timeout=20)

    async def devices(self) -> list[dict[str, str]]:
        try:
            output = await self.run("devices", "-l", selected=False)
        except (RuntimeError, TimeoutError) as error:
            if not isinstance(error, TimeoutError) and "protocol fault" not in str(error):
                raise
            await self.start_server()
            output = await self.run("devices", "-l", selected=False)
        devices = []
        for row in output.decode(errors="replace").splitlines()[1:]:
            fields = row.split()
            if len(fields) < 2:
                continue
            serial, status, *properties = fields
            metadata = dict(field.split(":", 1) for field in properties if ":" in field)
            devices.append({"serial": serial, "status": status, "model": metadata.get("model", "").replace("_", " ")})
        return devices

    async def connect(self, address: str) -> str:
        """Connect to a wireless or emulator ADB host[:port] endpoint."""
        cleaned = address.strip()
        if not _SAFE_ADDR_RE.fullmatch(cleaned):
            raise ValueError("Invalid ADB address.")
        return (await self.run("connect", cleaned, selected=False)).decode(errors="replace").strip()

    async def screen_size(self) -> tuple[int, int]:
        output = (await self.run("shell", "wm", "size")).decode(errors="replace")
        for line in reversed(output.splitlines()):
            if ":" in line and "x" in line:
                dims = line.split(":")[-1].strip().split("x")
                if len(dims) == 2 and dims[0].isdigit() and dims[1].isdigit():
                    return int(dims[0]), int(dims[1])
        raise RuntimeError(f"Could not parse screen size from: {output}")

    async def game_in_foreground(self) -> bool:
        details = (await self.run("shell", "dumpsys", "activity", "activities")).decode(errors="replace")
        return any(
            GAME_PACKAGE + "/" in line
            for line in details.splitlines()
            if "topResumedActivity" in line or "mResumedActivity" in line or "ResumedActivity" in line
        )

    async def capture(self) -> bytes:
        try:
            output = await self.run("exec-out", "screencap", "-p", timeout=8)
        except (RuntimeError, TimeoutError) as error:
            if "protocol fault" not in str(error) and not isinstance(error, TimeoutError):
                raise
            await self.start_server()
            output = await self.run("exec-out", "screencap", "-p", timeout=8)
        if not output.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError("ADB did not return a PNG.")
        return output

    async def tap(self, x: int, y: int) -> None:
        await self.run("shell", "input", "tap", str(x), str(y))

    async def tap_pair(self, sx: int, sy: int, ax: int, ay: int) -> None:
        await self.run("shell", f"input tap {sx} {sy} && sleep 0.04 && input tap {ax} {ay}", timeout=6)

    async def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 150) -> None:
        await self.run(
            "shell", "input", "swipe", str(x1), str(y1), str(x2), str(y2), str(duration_ms)
        )


def map_position(position: Position, arena: list[float], width: int, height: int) -> tuple[int, int]:
    """Convert normalized [0..1] arena coordinates into screen pixel coordinates."""
    left, top, right, bottom = arena
    px = round((left + position.x * (right - left)) * (width - 1))
    py = round((top + position.y * (bottom - top)) * (height - 1))
    return max(0, min(width - 1, px)), max(0, min(height - 1, py))


def slot_center(slot: int, slots: list[list[float]], width: int, height: int) -> tuple[int, int]:
    """Return the pixel center (x, y) of hand slot 1..4."""
    left, top, right, bottom = slots[slot - 1]
    return round(((left + right) / 2) * (width - 1)), round(((top + bottom) / 2) * (height - 1))


class RealGameController:
    """Connects AdbController and VisionEngine to execute Dry Run or Live deployments."""

    def __init__(self, adb: AdbController, calibration: dict, live: bool = False):
        self.adb = adb
        self.calibration = calibration
        self.live = live
        self.connected = True
        self.state_changed = asyncio.Event()
        self.slot_images = None
        self._fg_ok_until = 0.0
        self.latest_state = GameState(
            timestamp=time(),
            match_active=False,
            connected=False,
            simulated=False,
            elixir=0.0,
            elixir_confidence=0.0,
            hand=[HandCard(slot=i, card=None, cost=None, confidence=0.0) for i in range(1, 5)],
            screen_width=1080,
            screen_height=1920,
        )

    def state(self) -> GameState:
        return self.latest_state

    def publish(self, state: GameState, slot_images=None) -> None:
        self.latest_state = state
        self.slot_images = slot_images
        self.state_changed.set()

    async def _await_deploy_confirmation(self, slot: int, prev_card, prev_image, cost: int, prev_elixir: int, ax: int, ay: int, sent_at: float) -> tuple[str, str]:
        """Confirm card deployment using post-tap elixir drop and card slot rotation."""
        deadline = monotonic() + 1.4
        while self.live:
            self.state_changed.clear()
            after = self.latest_state
            after_card = after.hand[slot - 1].card
            if after.timestamp >= sent_at and after.connected and after.match_active:
                known_rotation = bool(after_card and after_card != prev_card)
                dropped = after.elixir_confidence >= 0.8 and after.elixir <= prev_elixir - max(1, cost - 1)
                changed_image = False
                if dropped and not after_card and prev_image is not None and self.slot_images:
                    import cv2

                    replacement = self.slot_images[slot - 1]
                    similarity = cv2.matchTemplate(replacement, prev_image, cv2.TM_CCOEFF_NORMED)[0, 0]
                    changed_image = replacement.std() >= 12 and similarity < 0.65
                if (cost == 0 and known_rotation) or (dropped and (known_rotation or changed_image)):
                    return "success", f"Verified slot {slot} at ({ax},{ay}) by card rotation and elixir."
            remaining = deadline - monotonic()
            if remaining <= 0:
                break
            try:
                await asyncio.wait_for(self.state_changed.wait(), timeout=remaining)
            except TimeoutError:
                break
        return "unconfirmed", f"Input sent to ({ax},{ay}); card rotation and elixir were not both confirmed."

    async def deploy(self, slot: int, position: Position) -> tuple[str, str]:
        st = self.latest_state
        sx, sy = slot_center(slot, self.calibration["slots"], st.screen_width, st.screen_height)
        ax, ay = map_position(position, self.calibration["arena"], st.screen_width, st.screen_height)
        if not self.live:
            return "input_sent", f"Dry Run: would tap slot {slot} ({sx},{sy}) then ({ax},{ay})."
        if os.getenv("ALLOW_LIVE_INPUT", "0") != "1":
            raise ValueError("Live input blocked: set ALLOW_LIVE_INPUT=1 in environment to enable.")
        started = monotonic()
        if started >= self._fg_ok_until:
            if not await self.adb.game_in_foreground():
                raise ValueError("Clash Royale must be in the foreground.")
            self._fg_ok_until = monotonic() + 10.0
        if not self.live or monotonic() - started > 2:
            raise ValueError("Live input was disabled or checking the phone timed out.")
        fresh = self.latest_state
        prev_card = st.hand[slot - 1].card
        cost = st.hand[slot - 1].cost or 0
        if (not fresh.match_active or not fresh.connected or time() - fresh.timestamp > 2
                or fresh.hand[slot - 1].card != prev_card or fresh.hand[slot - 1].confidence < 0.85
                or fresh.elixir < cost or fresh.elixir_confidence < 0.8
                or (fresh.screen_width, fresh.screen_height) != (st.screen_width, st.screen_height)):
            raise ValueError("The phone state changed before input. Repeat the command.")

        prev_elixir = fresh.elixir
        prev_image = self.slot_images[slot - 1] if self.slot_images else None
        if hasattr(self.adb, "tap_pair"):
            await self.adb.tap_pair(sx, sy, ax, ay)
        else:
            await self.adb.tap(sx, sy)
            await asyncio.sleep(0.06)
            if not self.live or not self.latest_state.match_active or not self.latest_state.connected:
                return "unconfirmed", "Card selected, but placement was held because the match or controller changed."
            await self.adb.tap(ax, ay)
        return await self._await_deploy_confirmation(slot, prev_card, prev_image, cost, prev_elixir, ax, ay, time())
