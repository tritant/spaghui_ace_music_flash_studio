"""Optional WinMM preview. No driver is loaded on other platforms."""
import atexit
import ctypes as ct
from functools import lru_cache
import re
import sys
import threading
import time


class _Caps(ct.Structure):
    _fields_ = [('mid', ct.c_uint16), ('pid', ct.c_uint16), ('version', ct.c_uint32),
                ('name', ct.c_wchar * 32), ('technology', ct.c_uint16),
                ('voices', ct.c_uint16), ('notes', ct.c_uint16),
                ('channels', ct.c_uint16), ('support', ct.c_uint32)]


@lru_cache(maxsize=1)
def _driver():
    if sys.platform != 'win32':
        return None
    dll = ct.WinDLL('winmm.dll')
    handle, uint = ct.c_void_p, ct.c_uint32
    for name, args in (
        ('midiOutGetNumDevs', []),
        ('midiOutGetDevCapsW', [ct.c_size_t, ct.POINTER(_Caps), uint]),
        ('midiOutOpen', [ct.POINTER(handle), uint, ct.c_size_t, ct.c_size_t, uint]),
        ('midiOutShortMsg', [handle, uint]),
        ('midiOutReset', [handle]),
        ('midiOutClose', [handle]),
    ):
        fn = getattr(dll, name)
        fn.argtypes, fn.restype = args, uint
    return dll


def devices():
    driver = _driver()
    if driver is None:
        return []
    found, counts = [], {}
    for index in range(driver.midiOutGetNumDevs()):
        caps = _Caps()
        if driver.midiOutGetDevCapsW(index, ct.byref(caps), ct.sizeof(caps)):
            continue
        name = caps.name.strip() or 'MIDI'
        key = f'{caps.mid}.{caps.pid}.{caps.technology}.{name}'
        occurrence = counts[key] = counts.get(key, 0) + 1
        found.append(dict(index=index, id=f'{key}.{occurrence}', name=name,
                          label=name if occurrence == 1 else f'{name} ({occurrence})'))
    return found


def _schedule(events):
    # The browser can only submit timed notes and instrument selections.
    if not isinstance(events, list) or not 1 <= len(events) <= 64016:
        raise ValueError('Séquence MIDI vide ou trop longue.')
    result = []
    previous = 0
    for event in events:
        if not isinstance(event, list) or len(event) != 4:
            raise ValueError('Événement MIDI invalide.')
        at, status, a, b = event
        if not (type(at) in (float, int) and 0 <= at <= 601 and previous <= at
                and all(type(v) is int for v in (status, a, b))
                and 0 <= status <= 255 and status >> 4 in (8, 9, 12)
                and 0 <= a <= 127 and 0 <= b <= 127 and (status >> 4 != 12 or not b)):
            raise ValueError('Événement MIDI invalide.')
        result.append((at, status | a << 8 | b << 16))
        previous = at
    return result


class _Playback:
    def __init__(self, device, seq):
        self.device = device['id']
        self.seq = seq
        self.stop = threading.Event()
        self.closed = threading.Event()
        self.error = ''
        self.handle = ct.c_void_p()
        self.driver = _driver()
        if self.driver.midiOutOpen(ct.byref(self.handle), device['index'], 0, 0, 0):
            raise ValueError('Sortie MIDI indisponible ou déjà utilisée.')
        self.start = time.monotonic() + 0.10
        self.deadline = self.start + 15

    def close(self):
        try:
            self.driver.midiOutReset(self.handle)
        finally:
            try:
                self.driver.midiOutClose(self.handle)
            finally:
                self.closed.set()

    def run(self, events):
        try:
            for at, message in events:
                due = self.start + at
                while True:
                    now = time.monotonic()
                    if self.stop.is_set() or now >= self.deadline:
                        return
                    if now >= due:
                        break
                    self.stop.wait(min(due, self.deadline) - now)
                if self.driver.midiOutShortMsg(self.handle, message):
                    self.error = 'Sortie MIDI déconnectée.'
                    return
            self.stop.wait(0.12)
        except OSError:
            self.error = 'Erreur du pilote MIDI Windows.'
        finally:
            self.close()

    def cancel(self):
        self.stop.set()
        self.closed.wait(0.5)


_lock = threading.Lock()
_players = {}
_latest = {}


def command(data):
    if not isinstance(data, dict):
        raise ValueError('Commande MIDI invalide.')
    owner, seq, action = (data.get(k) for k in ('owner', 'seq', 'action'))
    if not (isinstance(owner, str) and re.fullmatch('[a-f0-9]{32}', owner)
            and type(seq) is int and seq > 0 and action in ('start', 'stop', 'status')):
        raise ValueError('Commande MIDI invalide.')
    events = _schedule(data.get('events')) if action == 'start' else None
    with _lock:
        now = time.monotonic()
        # A late response or Stop must never restart or stop a newer seek.
        for key, (_, stamp) in list(_latest.items()):
            if now - stamp > 60 and (key not in _players or _players[key].closed.is_set()):
                _players.pop(key, None)
                del _latest[key]
        old = _players.get(owner)
        if action == 'status':
            if not old or old.seq != seq:
                return dict(ended=True)
            old.deadline = now + 15
            _latest[owner] = (seq, now)
            return dict(ended=old.closed.is_set(), error=old.error, elapsed=now-old.start)
        last = _latest.get(owner, (0, 0))[0]
        if seq < last or (action == 'start' and seq == last):
            return dict(ended=True)
        _latest[owner] = (seq, now)
        if old:
            old.cancel()
            _players.pop(owner, None)
        if action == 'stop':
            return dict(ended=True)
        device = next((d for d in devices() if d['id'] == data.get('device')), None)
        if not device:
            raise ValueError('Sortie MIDI Windows introuvable.')
        if any(p.device == device['id'] and not p.closed.is_set() for p in _players.values()):
            raise ValueError('Cette sortie MIDI joue déjà dans un autre Studio.')
        player = _Playback(device, seq)
        try:
            threading.Thread(target=player.run, args=(events,), daemon=True, name='ACE MIDI').start()
        except Exception:
            player.close()
            raise
        _players[owner] = player
        return dict(elapsed=time.monotonic()-player.start)


@atexit.register
def _shutdown():
    with _lock:
        for player in _players.values():
            player.cancel()
