"""Text-to-audio and stem separation adapters for a private, supervised audio.cpp server.

Only a local recipe chooses the executable's model, weights and device. Web
requests can change a small set of generation controls, never paths or routes.
"""

import base64
from contextlib import contextmanager
import hashlib
from http.client import HTTPConnection, HTTPException
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
from tempfile import TemporaryDirectory
import threading
import time

import numpy as np

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
def current(): return None

MODEL = "audiocpp"
KINDS = {"music", "tts", "sfx"}
# Track tools never run as the generation engine. Each is started for one task on one
# song at a time, beside whatever model the service holds. Recipe kind to the task the
# model spec declares and the task of the server's model entry: singing synthesis is the
# "music" task of the singing families.
SEPARATION = "sep"
TOOLS = {
    "sep": ("sep", "sep"), "midi": ("midi", "midi"), "svc": ("svc", "svc"), "svs": ("music", "gen"),
    "asr": ("asr", "asr"), "vad": ("vad", "vad"),
}
STEM = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
# Bounds supplement incomplete upstream schemas. Do not forward arbitrary options,
# especially the file inputs and artifact outputs supported by some families.
NUMBERS = {
    "speed": (0.5, 2),
    "num_steps": (1, 150),
    "loop_depth": (1, 3),
    "num_inference_steps": (1, 100),
    "temperature": (0, 5),
    "top_k": (1, 1024),
    "guidance_scale": (0, 30),
    "stream_frames_per_event": (32, 768),
}
CHOICES = {"language", "voice_id", "sampler_mode", "stream_chunk_policy", "generate_score", "enable_thinking"}
MAX_REPLY = 256 * 1024 * 1024


def recipe(root, name, kinds=KINDS, *, config=None):
    """The same short ID is used in settings, CLI and model revision checks."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
        raise ValueError("Invalid audio.cpp model ID")
    directory = Path(root) / "audio.cpp"
    if config is None:
        config = json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
    if config.get("kind") == SEPARATION:
        # A previous installation may still contain the recipe under a custom ID.
        from .provision import retired_separator
        if retired_separator(name) or retired_separator(config.get("family")):
            raise ValueError("Ce séparateur a été retiré du Studio. Choisis un autre modèle dans Pistes.")
    if not re.fullmatch(r"[a-z0-9_]{1,80}", config["family"]) or config.get("kind", "music") not in kinds:
        raise ValueError(
            f"Choose an audio.cpp {'/'.join(sorted(kinds))} recipe" if kinds <= TOOLS.keys() else "Choose an audio.cpp music, tts or sfx recipe"
        )
    if config.get("kind") in TOOLS:
        # Music separators and transcribers take 44.1 kHz. Others declare their own rate.
        rate = config.setdefault("sample_rate", 44100)
        if type(rate) is not int or not 8000 <= rate <= 192000:
            raise ValueError("Invalid audio.cpp input sample rate")
    if config["backend"] not in {"metal", "cuda", "vulkan", "cpu", "hip"}:
        raise ValueError("Unsupported audio.cpp device")
    if config.get("mode", "offline") not in ("offline", "streaming"):
        raise ValueError("Expected offline or streaming")
    path = (directory / config["path"]).resolve(strict=True)
    if not path.is_dir() and (not path.is_file() or path.suffix != ".gguf"):
        raise ValueError("Choose a local GGUF file or model directory")
    config["path"] = str(path)
    return config


def controls(params, streaming):
    """Only expose options declared by this server for this particular model."""
    result = {}
    for key, item in params.items():
        if key.startswith("stream_") and not streaming:
            continue
        kind = item["type"]
        field = {"type": kind, "default": item.get("default")}
        if key in NUMBERS and kind in ("int", "float"):
            low, high = NUMBERS[key]
            field.update(min=max(low, item.get("min", low)), max=min(high, item.get("max", high)))
        elif key in CHOICES and kind == "enum" and item.get("values"):
            field["values"] = item["values"]
        elif key in {"negative_prompt", "instruct", "language"} and kind == "string":
            field["max_length"] = 512
        elif key not in CHOICES or kind != "bool":
            continue
        result[key] = field
    return result


def checked_options(values, fields):
    if not isinstance(values, dict):
        raise ValueError("audio.cpp options must be an object")
    result = {}
    for key, value in values.items():
        if key not in fields:
            raise ValueError(f"Unsupported audio.cpp parameter: {key}")
        spec = fields[key]
        kind = spec["type"]
        if kind == "string":
            valid = isinstance(value, str) and len(value) <= spec["max_length"]
        elif kind == "bool":
            valid = isinstance(value, bool)
        elif kind == "enum":
            valid = isinstance(value, str) and value in spec["values"]
        else:
            valid = type(value) in (int, float) and spec["min"] <= value <= spec["max"]
            valid = valid and (kind != "int" or isinstance(value, int))
        if not valid:
            raise ValueError(f"Invalid audio.cpp parameter: {key}")
        result[key] = value
    return result


def resample(pcm, rate, target):
    if rate == target:
        return pcm
    from scipy.signal import resample_poly

    unit = math.gcd(rate, target)
    return resample_poly(pcm, target // unit, rate // unit, axis=0).astype("float32")


def samples(encoded, seconds=601):
    """Normalize mono and non-48 kHz offline models to the library PCM format."""
    import soundfile as sf

    with sf.SoundFile(BytesIO(base64.b64decode(encoded, validate=True))) as audio:
        rate = audio.samplerate
        if not 8000 <= rate <= 192000 or audio.channels not in (1, 2) or not 0 < len(audio) <= seconds * rate:
            raise ValueError("Invalid audio.cpp audio format or length")
        pcm = audio.read(dtype="float32", always_2d=True)
    if not np.isfinite(pcm).all():
        raise ValueError("Non-finite audio.cpp samples")
    pcm = resample(pcm, rate, 48000)
    return np.repeat(pcm, 2, axis=1) if pcm.shape[1] == 1 else pcm


class LocalConnection(HTTPConnection):
    """Use a private Unix socket where available. Never follow redirects or proxies."""

    def connect(self):
        if not self.host.startswith("unix:"):
            return super().connect()
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.host[5:])


def server_environment(family, folder):
    """Pass the managed phonemizer only to the server, preserving explicit overrides."""
    env = os.environ.copy()
    if family == "kokoro_tts":
        try:
            import espeakng_loader
        except ImportError:
            # External Python installations may already provide eSpeak NG.
            return env
        env.setdefault("AUDIOCPP_ESPEAK_LIBRARY", espeakng_loader.get_library_path())
        if not env.get("AUDIOCPP_ESPEAK_DATA"):
            # eSpeak silently falls back to the build machine's path when
            # the managed venv path is too long. Use the server's private
            # short-lived directory, keeping the required basename intact.
            data = Path(espeakng_loader.get_data_path())
            alias = folder / "espeak-ng-data"
            try:
                alias.symlink_to(data, target_is_directory=True)
            except OSError:
                # Windows installations can lack permission to create links.
                shutil.copytree(data, alias)
            env["AUDIOCPP_ESPEAK_DATA"] = str(alias)
    return env


class Server:
    def __init__(self, config, binary=None):
        # Rust resolves the selected build. Never search cwd or PATH for executables.
        self.binary = Path(binary or os.environ.get("ACEMUSIC_AUDIOCPP_SERVER", ""))
        if not self.binary.is_absolute() or not self.binary.is_file():
            raise ValueError("Install audiocpp_server or set ACEMUSIC_AUDIOCPP_SERVER")
        self.config = config
        self.child = None
        self.temp = None

    @contextmanager
    def request(self, route, body=None):
        # Timeouts here are socket inactivity limits, not generated song durations.
        conn = LocalConnection(self.host, self.port, timeout=1800 if body else 5)
        try:
            payload = json.dumps(body).encode() if body is not None else None
            conn.request("POST" if body else "GET", route, payload, {"Content-Type": "application/json"})
            response = conn.getresponse()
            if response.status != 200:
                reason = response.read(2048).decode(errors="replace")
                raise RuntimeError(f"audio.cpp HTTP {response.status}: {reason}")
            yield response
        finally:
            conn.close()

    def start(self):
        self.close()
        self.temp = TemporaryDirectory(prefix="ace-")
        folder = Path(self.temp.name)
        self.port = 8080
        tcp = os.name == "nt"
        if not tcp and (self.config.get("family") == "dettato" or self.config.get("kind") == SEPARATION):
            try:
                with socket.socket(socket.AF_UNIX):
                    pass
            except PermissionError:
                tcp = True
        if tcp:
            self.host = "127.0.0.1"
            with socket.socket() as probe:
                probe.bind((self.host, 0))
                self.port = probe.getsockname()[1]
        else:
            self.host = "unix:" + str(folder / "s")
        entry = {k: self.config[k] for k in ("family", "mode", "path", "session_options") if k in self.config}
        kind = self.config.get("kind", "music")
        # MiniMax-H3 uses the generation API even for spoken prompts.
        speech = kind == "tts" and entry["family"] != "minimax_h3"
        entry.update(id="output", task=TOOLS[kind][1] if kind in TOOLS else "tts" if speech else "gen")
        config = dict(
            host=self.host, port=self.port, backend=self.config["backend"], threads=self.config.get("_det_threads", 4), lazy_load=False, models=[entry]
        )
        if "_gpu_device" in self.config:
            config["device"] = self.config["_gpu_device"]
        extra = []
        if "_det_log" in self.config:
            extra = ["--log-file", self.config["_det_log"]]
            if self.config.get("_det_optimized"):
                config["backend_impl"] = "optimized_v1"
        spec = self.binary.parent / "model_specs" / (entry["family"] + ".json")
        # Tauri seals the model specifications under Contents/Resources.
        if not spec.is_file() and self.binary.parent.name == "MacOS":
            spec = self.binary.parent.parent / "Resources" / "audiocpp" / "model_specs" / spec.name
        if spec.is_file():
            entry["model_spec_override"] = str(spec)
        path = folder / "server.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        try:
            self.child = subprocess.Popen(
                [str(self.binary), "--config", str(path), "--no-ui", *extra],
                cwd=folder,
                env=server_environment(entry["family"], folder),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                creationflags=NO_WINDOW,
            )
            until = time.monotonic() + 600
            while self.child.poll() is None and time.monotonic() < until:
                try:
                    with self.request("/v1/models?include_params=true&include_spec=true") as response:
                        (model,) = json.loads(response.read(1024 * 1024))["data"]
                    if model["id"] != "output" or model["family"] != entry["family"] or "params" not in model:
                        raise ValueError("Incompatible audio.cpp server or missing model spec")
                    if kind == SEPARATION and "device" in config:
                        # v0.9.9 exposes the server backend and per-model device separately.
                        with self.request("/health") as response:
                            backend = json.loads(response.read(65536)).get("backend")
                        if backend != config["backend"] or model.get("device") != config["device"] or not model.get("loaded"):
                            raise RuntimeError(f"Moteur inattendu · {backend} · périphérique {model.get('device')}")
                    spec = model.get("spec") or {}
                    tasks = spec.get("tasks", [])
                    modes = spec.get("modes", [])
                    if modes and entry.get("mode", "offline") not in modes:
                        raise ValueError(f"Unsupported audio.cpp delivery mode for {model['family']}")
                    if tasks and TOOLS.get(kind, (kind,))[0] not in tasks:
                        raise ValueError(f"audio.cpp {model['family']} does not declare {kind} support")
                    return {field["name"]: field for field in model["params"]}
                except (ConnectionRefusedError, FileNotFoundError):
                    time.sleep(0.15)
            raise RuntimeError("audio.cpp failed to load the selected model. Check the service log")
        except BaseException:
            self.close()
            raise

    def interrupt(self):
        # Stop only the server started by this executor. A new request reloads it.
        child=self.child
        if child is not None and child.poll() is None:
            child.kill()

    def close(self):
        self.interrupt()
        if self.child is not None:
            self.child.wait()
            self.child = None
        if self.temp is not None:
            self.temp.cleanup()
            self.temp = None

    def audio(self, request, streaming):
        body = {"model": "output", "request": request}
        if not streaming:
            with self.request("/v1/tasks/run", body) as response:
                packet = response.read(MAX_REPLY + 1)
                if len(packet) > MAX_REPLY:
                    raise ValueError("Oversized audio.cpp response")
                result = json.loads(packet)
                del packet
                yield samples(result["audio"])
            return
        body["stream_format"] = "sse"
        with self.request("/v1/tasks/stream", body) as response:
            # The done event repeats the entire recording. Drain it in bounded
            # blocks without base64 decoding or appending the samples twice.
            while line := response.readline(1024 * 1024):
                if not line.startswith(b"data: "):
                    if line.strip() and not line.startswith(b":"):
                        raise ValueError("Invalid audio.cpp stream")
                    continue
                done = b'"task.stream.done"' in line[:100]
                size = len(line)
                parts = [line]
                while not line.endswith(b"\n"):
                    line = response.readline(1024 * 1024)
                    size += len(line)
                    if not line or size > MAX_REPLY:
                        raise ValueError("Truncated or oversized audio.cpp event")
                    if not done:
                        parts.append(line)
                if done:
                    return
                message = json.loads(b"".join(parts)[6:])
                if message.get("type") != "task.stream.event":
                    raise RuntimeError(f"audio.cpp stream failed: {str(message)[:500]}")
                if audio := message["event"].get("audio"):
                    yield samples(audio)
        raise RuntimeError("audio.cpp stream closed before completion")


def write_input(pcm, rate, path, channels=2):
    """48 kHz stereo library PCM as a 24-bit WAV at a model's input rate and channel count."""
    import soundfile as sf

    pcm = resample(np.asarray(pcm, dtype="float32"), 48000, rate)
    if channels == 1:
        pcm = pcm.mean(axis=1, keepdims=True)
    sf.write(str(path), np.clip(pcm, -1, 1), rate, subtype="PCM_24")
    return path


# Families whose counter is a fixed list of stages, not chunks of the audio: ROSVOT reports
# its four phases. Their counts fill the bar but give no estimate of the time left.
PHASED = {"rosvot"}


class Watcher(threading.Thread):
    """Copy the server's chunk counter of the running task into the task's progress.

    An engine without the progress route answers 404 once, and nothing more is asked.
    """

    def __init__(self, server, progress, every=0.5, unit="chunk"):
        super().__init__(daemon=True)
        self.server, self.progress, self.every, self.unit = server, progress, every, unit
        self.stopped = threading.Event()

    def run(self):
        while not self.stopped.wait(self.every):
            try:
                with self.server.request("/v1/tasks/progress") as response:
                    state = json.loads(response.read(4096))
            except RuntimeError as error:
                if "HTTP 404" in str(error):
                    return
                continue
            except (OSError, ValueError, HTTPException):
                continue
            if not isinstance(state, dict) or not isinstance(state.get("data"), list):
                continue
            # {"data": [{"model", "stage", "done", "total", "elapsed_ms"}]}: this server runs one task.
            runs = [r for r in state.get("data") or [] if isinstance(r, dict) and r.get("model") == "output"]
            if runs and isinstance(runs[0].get("total"), int) and runs[0]["total"] > 0:
                stage = runs[0].get("stage")
                self.progress.chunks(
                    runs[0].get("done") or 0, runs[0]["total"], stage if isinstance(stage, str) else None, self.unit
                )

    def stop(self):
        self.stopped.set()
        self.join(timeout=2)


def run(config, binary, request, started=None, limit=4 * MAX_REPLY, optional=()):
    """One request to a private server that runs only for this call.

    `started` receives the server before it loads, so a cancel can stop it. Request
    options named in `optional` are sent only to a model that declares them. While
    a task's progress is being tracked, the server's chunk counter feeds it.
    """

    server = Server(config, binary)
    if started is not None:
        started(server)
    watcher = None
    try:
        params = server.start()
        if optional and request.get("options"):
            options = {k: v for k, v in request["options"].items() if k not in optional or k in params}
            request = {**request, "options": options}
        monitor = config.get("_split_monitor") if config.get("kind") == SEPARATION else None
        progress = current()
        if monitor is not None:
            monitor.events.put(("Calcul", 0, 0))
            if not config.get("_split_portable"):
                progress = monitor
        if progress is not None:
            watcher = Watcher(server, progress, unit="phase" if config.get("family") in PHASED else "chunk")
            watcher.start()
        with server.request("/v1/tasks/run", {"model": "output", "request": request}) as response:
            if monitor is not None:
                monitor.events.put(("Réception des pistes", 0, 0))
            packet = response.read(limit + 1)
            if len(packet) > limit:
                raise ValueError("Oversized audio.cpp response")
        return json.loads(packet)
    finally:
        if watcher is not None:
            watcher.stop()
        server.close()


def piece(index, count):
    """Tell the tracked task that the model now runs on piece `index` of `count`."""

    if (progress := current()) is not None:
        progress.pieces(index, count)


def fit(pcm, length):
    """Trim or pad PCM to a song's length."""
    pcm = pcm[:length]
    if len(pcm) < length:
        pcm = np.pad(pcm, ((0, length - len(pcm)), (0, 0)))
    return np.ascontiguousarray(pcm, dtype="float32")


def separate(config, binary, audio, folder, started=None):
    """Split 48 kHz stereo PCM into the named stems of one audio.cpp `sep` model.

    The server runs only for this call. Every stem comes back as 48 kHz stereo
    float PCM with the input's length, in the order the model returns them.
    """
    if config.get("kind") != SEPARATION:
        raise ValueError("Choose an audio.cpp separation recipe")
    source = write_input(audio, config["sample_rate"], Path(folder) / "mix.wav")
    try:
        result = run(config, binary, {"audio": str(source)}, started)
    finally:
        source.unlink(missing_ok=True)
    outputs = result.get("named_audio_outputs") or []
    if not outputs and result.get("audio"):
        outputs = [{"id": "output", "audio": result["audio"]}]
    if not outputs:
        raise RuntimeError("audio.cpp returned no stems")
    stems = {}
    for item in outputs:
        name = str(item.get("id", "")).strip().lower().replace(" ", "_")
        if not STEM.fullmatch(name) or name in stems:
            raise ValueError(f"Invalid or repeated audio.cpp stem name: {name[:40]!r}")
        stems[name] = fit(samples(item["audio"], seconds=len(audio) / 48000 + 2), len(audio))
        if (monitor := config.get("_split_monitor")) is not None:
            monitor.events.put(("Décodage des pistes", len(stems), len(outputs)))
    if len(stems) > 16:
        raise ValueError("audio.cpp returned more than 16 stems")
    return stems


# Families that read only a bounded window per request: the window in seconds.
WINDOWS = {"rosvot": 150.0}


def windows(pcm, seconds, rate=48000):
    """Cut points at most `seconds` apart, each moved to the quietest moment of its last 10 s."""
    size, cuts, start = int(seconds * rate), [0], 0
    mono = np.abs(np.asarray(pcm, dtype="float32")).mean(axis=1)
    while len(pcm) - start > size:
        search = mono[start + size - 10 * rate : start + size]
        hop = rate // 20
        energy = search[: len(search) // hop * hop].reshape(-1, hop).mean(axis=1)
        start += size - 10 * rate + int(np.argmin(energy)) * hop
        cuts.append(start)
    return cuts + [len(pcm)]


# Lead-sheet families answer with timed note events instead of a MIDI file: track names by index.
EVENT_TRACKS = {0: ("Vocal melody", 53), 1: ("Instrument melody", 0)}


def event_parts(result):
    """Parts from a `*-events-json` artifact ({events: [{time, notes: [{pitch, track, end_time}]}]}), or None."""
    for item in result.get("artifacts") or []:
        if not str((item.get("meta") or {}).get("format", "")).endswith("events-json") or not item.get("payload"):
            continue
        events = json.loads(base64.b64decode(item["payload"], validate=True)).get("events", [])
        parts = {}
        for event in events:
            for note in event.get("notes") or []:
                start, end = float(event["time"]), float(note["end_time"])
                if end > start:
                    parts.setdefault(int(note.get("track", 0)), []).append([start, end, int(note["pitch"]), 100])
        return [
            {"name": EVENT_TRACKS.get(track, (f"Track {track + 1}", 0))[0],
             "program": EVENT_TRACKS.get(track, ("", 0))[1], "drums": False, "notes": sorted(notes)}
            for track, notes in sorted(parts.items())
        ]
    return None


def transcribe(config, binary, audio, folder, started=None):
    """A track's notes from one audio.cpp `midi` model, as a Standard MIDI File.

    Every family is asked for MIDI, so one reader serves them all. A family with a
    bounded window gets the track in pieces cut at quiet moments, merged into one file.
    """
    from . import midi

    if config.get("kind") != "midi":
        raise ValueError("Choose an audio.cpp transcription recipe")
    window = WINDOWS.get(config["family"])
    cuts = windows(audio, window) if window else [0, len(audio)]
    pieces = []
    for index, (begin, end) in enumerate(zip(cuts, cuts[1:])):
        piece(index, len(cuts) - 1)
        source = write_input(audio[begin:end], config["sample_rate"], Path(folder) / "track.wav")
        try:
            request = {"audio": str(source), "options": {"output_format": "midi"}}
            result = run(config, binary, request, started, optional=("output_format",))
        finally:
            source.unlink(missing_ok=True)
        data = next(
            (a["payload"] for a in result.get("artifacts") or [] if a.get("kind") == "midi" and a.get("payload")), None
        )
        if data is not None:
            data = base64.b64decode(data.split(",", 1)[1] if data.startswith("data:") else data, validate=True)
        elif (parts := event_parts(result)) is not None:
            data = midi.write(parts)
        else:
            raise RuntimeError(f"audio.cpp returned no MIDI (fields: {', '.join(sorted(result))})")
        if len(cuts) == 2:
            return data
        pieces.append((begin / 48000, midi.read(data)))
    return midi.write(midi.merge(pieces)["parts"])


# Silero VAD is a speech model: at its default threshold of 0.5 it marked 51 s of a 180 s
# sung vocal and would have dropped 57% of the notes ROSVOT read in it. At 0.15, with every
# frame within 20 dB of the track's loud level also counted as sung, it dropped 0 to 4
# notes of 328 to 418 on three vocals (HTDemucs and BS-RoFormer stems).
VAD_THRESHOLD = 0.15
LOUD_DB = 20.0
# Without a VAD model, only near silence counts as not sung.
QUIET_DB = 40.0


def levels(pcm, rate=48000, frame=100):
    """Level in dB of each 1/frame second of 48 kHz PCM, and the track's loud level (95th percentile)."""
    mono = np.asarray(pcm, dtype="float32").mean(axis=1)
    hop = rate // frame
    mono = mono[: len(mono) // hop * hop].reshape(-1, hop)
    db = 20 * np.log10(np.sqrt((mono.astype("float64") ** 2).mean(axis=1)) + 1e-9)
    return db, float(np.percentile(db, 95)) if len(db) else 0.0


def voiced(vad, binary, audio, folder, started=None):
    """Where a vocal track is sung: one flag per 10 ms, and the method that found it.

    `vad` is the Silero VAD folder the engine build ships, or None for a level gate only.
    """
    db, loud = levels(audio)
    if not vad:
        return db >= loud - QUIET_DB, "level"
    source = write_input(audio, 16000, Path(folder) / "vad.wav", channels=1)
    try:
        config = {"family": "silero_vad", "kind": "vad", "backend": "cpu", "mode": "offline", "path": str(vad)}
        result = run(config, binary, {"audio": str(source), "options": {"threshold": VAD_THRESHOLD}}, started)
    finally:
        source.unlink(missing_ok=True)
    found = np.zeros(len(db), dtype=bool)
    for segment in result.get("segments") or []:
        found[int(segment["start_sample"]) * 100 // 16000 : -(-int(segment["end_sample"]) * 100 // 16000)] = True
    return found | (db >= loud - LOUD_DB), "silero_vad"


class TimestampError(RuntimeError):
    """Recognition reached the word alignment stage but could not return timings."""


def lyrics(config, binary, audio, folder, started=None, vad=None, language=None, trim_overlap=False, timestamps=True):
    """The words a recognizer hears in a vocal track: {text, language, words: [{word, start, end}]}.

    Word times come from the forced aligner named in the recipe's session options; long
    vocals are cut at the pauses Silero VAD finds, or into fixed windows without it.
    """
    if config.get("kind") != "asr":
        raise ValueError("Choose an audio.cpp lyrics transcription recipe")
    config = {**config, "session_options": dict(config.get("session_options") or {})}
    options = {"return_timestamps": timestamps, "preserve_punctuation": True}
    if not timestamps:
        # Keep the installed recipe intact. Do not initialize a failed aligner again.
        for key in ("forced_aligner_path", "forced_aligner_model_path", "aligner_model_path"):
            config["session_options"].pop("qwen3_asr." + key, None)
    if vad:
        config["session_options"]["qwen3_asr.vad_model_path"] = str(vad)
    else:
        options["audio_chunk_mode"] = "fixed"
    if language:
        options["language"] = language
    # With timestamps, newer Qwen3-ASR engines can omit words in overlapping margins.
    if timestamps and trim_overlap and config.get("family") == "qwen3_asr":
        options["trim_chunk_overlap"] = True
    source = write_input(audio, 16000, Path(folder) / "vocal.wav", channels=1)
    try:
        result = run(config, binary, {"audio": str(source), "options": options}, started,
                     optional=("trim_chunk_overlap",))
    except RuntimeError as error:
        if timestamps and re.search(r"time[ _-]?stamp|forced[ _-]?align|\balign(?:er|ment)\b", str(error), re.I):
            raise TimestampError(str(error)) from error
        raise
    finally:
        source.unlink(missing_ok=True)
    transcript = {"text": str(result.get("text") or ""), "language": result.get("language"), "words": []}
    if timestamps:
        try:
            rate = float(result.get("sample_rate") or 16000)
            transcript["words"] = [
                {"word": str(item["word"]), "start": round(item["start_sample"] / rate, 3), "end": round(item["end_sample"] / rate, 3)}
                for item in result.get("words") or []
                if str(item.get("word", "")).strip()
            ]
        except (KeyError, AttributeError, TypeError, ValueError, OverflowError, ZeroDivisionError) as error:
            raise TimestampError("Horodatage des mots invalide.") from error
    return transcript


def sung_notes(config, binary, audio, folder, started=None):
    """A vocal's notes with word boundaries from ROSVOT: [{pitch, start, end, word_index}].

    Times are seconds in the track; word indices run on across ROSVOT's windows.
    """
    if config.get("family") != "rosvot":
        raise ValueError("Singing synthesis reads the vocal's notes with ROSVOT; install it first")
    cuts = windows(audio, WINDOWS["rosvot"])
    notes, words = [], 0
    for index, (begin, end) in enumerate(zip(cuts, cuts[1:])):
        piece(index, len(cuts) - 1)
        source = write_input(audio[begin:end], config["sample_rate"], Path(folder) / "vocal.wav")
        try:
            result = run(config, binary, {"audio": str(source), "options": {"output_format": "json"}}, started)
        finally:
            source.unlink(missing_ok=True)
        data = (result.get("custom_schema_output") or {}).get("data") or json.loads(result.get("text") or "{}")
        offset, last = begin / 48000, words
        for note in data.get("notes", []):
            index = int(note.get("word_index") or 0)
            notes.append({
                "pitch": int(note["pitch"]), "start": float(note["start"]) + offset,
                "end": float(note["end"]) + offset, "word_index": index + words if index else 0,
            })
            last = max(last, index + words)
        words = last
    return notes


# Voice conversion families that stay faithful only within one context: the window in
# seconds. Seed-VC's own long-input path leaves sound in the source's silences (measured:
# -7 dB against its sung level over 60 s, -24 dB within one 20 s window).
CONVERSION_WINDOWS = {"seed_vc": 25.0}
# The request option each family reads as a pitch shift in semitones.
PITCH_OPTION = {"soulx_singer": "pitch_shift", "seed_vc": "semitone_shift"}


def convert(config, binary, source, reference, folder, started=None, options=None):
    """A vocal sung again in the voice of a reference recording, by one `svc` model.

    Both inputs are 48 kHz stereo; the result is 48 kHz stereo with the source's length.
    `options` may carry `pitch_shift` in semitones, renamed for the family.
    """
    if config.get("kind") != "svc":
        raise ValueError("Choose an audio.cpp voice conversion recipe")
    rate = config["sample_rate"]
    folder = Path(folder)
    options = dict(options or {})
    if "pitch_shift" in options:
        shift = options.pop("pitch_shift")
        name = PITCH_OPTION.get(config["family"])
        if name and shift:
            options[name] = int(round(shift)) if name == "semitone_shift" else shift
    voice = write_input(reference, rate, folder / "reference.wav", 1)
    window = CONVERSION_WINDOWS.get(config["family"])
    cuts = windows(source, window) if window else [0, len(source)]
    out = np.zeros((len(source), 2), dtype="float32")
    fade = 480
    for index, (begin, end) in enumerate(zip(cuts, cuts[1:])):
        segment = source[begin:end]
        piece(index, len(cuts) - 1)
        if np.abs(segment).max(initial=0) < 1e-4:
            continue  # Nothing sung: keep the silence instead of asking the model for one.
        request = {"audio": str(write_input(segment, rate, folder / "source.wav", 1)), "voice_ref": str(voice)}
        if options:
            request["options"] = options
        result = run(config, binary, request, started)
        if not result.get("audio"):
            raise RuntimeError("audio.cpp returned no audio")
        converted = fit(samples(result["audio"], seconds=len(segment) / 48000 + 5), len(segment))
        if len(cuts) > 2 and len(converted) > 2 * fade:
            ramp = np.linspace(0, 1, fade, dtype="float32")[:, None]
            converted[:fade] *= ramp
            converted[-fade:] *= ramp[::-1]
        out[begin:end] = converted
    return out


def synthesize(config, binary, reference, reference_metadata, target_metadata, length, folder, started=None, options=None):
    """Singing from aligned phonemes and notes by one `svs` model, in a reference voice.

    Metadata are the family's own JSON segment lists; the result is 48 kHz stereo of `length`.
    """
    if config.get("kind") != "svs":
        raise ValueError("Choose an audio.cpp singing synthesis recipe")
    folder = Path(folder)
    meta_ref = folder / "reference.json"
    meta_target = folder / "target.json"
    meta_ref.write_text(json.dumps(reference_metadata, ensure_ascii=False), encoding="utf-8")
    meta_target.write_text(json.dumps(target_metadata, ensure_ascii=False), encoding="utf-8")
    request = {
        "text": "singing",
        "voice_ref": str(write_input(reference, config["sample_rate"], folder / "reference.wav", 1)),
        "options": {
            "reference_metadata_file": str(meta_ref),
            "target_metadata_file": str(meta_target),
            "control": "score",
            **(options or {}),
        },
    }
    result = run(config, binary, request, started)
    if not result.get("audio"):
        raise RuntimeError("audio.cpp returned no audio")
    return fit(samples(result["audio"], seconds=length / 48000 + 5), length)


