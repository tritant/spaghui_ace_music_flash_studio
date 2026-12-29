"""Private process for SheetSage2-Refined 0.5.2. No imports from SpaghUI."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback


def _analyse(pipe, wave, engine, folder, device):
    """Keep the upstream decoding windows, sharing the short-track encoding."""
    if engine == 'refined':
        return pipe.transcribe([wave], batch_size=1)[0], None, None

    import torch
    from sheetsage2_refined.model import WINDOW_SECONDS
    from sheetsage2_refined.heads import load_head
    from sheetsage2_refined.beats import HeadBeats
    encoder = pipe.model.encoder
    config = encoder.config
    common = (not pipe.model.pad_encoder and
              config.n_fft // 2 < len(wave) <= round(WINDOW_SECONDS * config.sample_rate))
    # HeadBeats and HeadMelody use non-overlapping windows. Only a single,
    # unpadded window is identical to the decoder's input for every tracker.
    captured = []
    def remember(module, args, states):
        if not captured and args[0].shape == (1, len(wave)):
            captured.append(states)
    hook = encoder.register_forward_hook(remember) if common else None
    try:
        events = pipe.transcribe([wave], batch_size=1)[0]
    finally:
        if hook is not None:
            hook.remove()

    if captured:
        class SharedWindow:
            def __init__(self):
                self.config = config
            def __call__(self, _):
                return captured[0]
        encoder = SharedWindow()

    with torch.inference_mode():
        bh = load_head(folder/pipe.config['beat_tracker']['head'], device)
        tracker = HeadBeats(encoder, bh, device)
        bars = tracker.track_probabilities(tracker.probabilities(wave))
        notes = None
        if engine == 'refined_beats_melody':
            from sheetsage2_refined.melody import HeadMelody
            from sheetsage2_refined.heads import BeatInformed
            spec = pipe.config['melody_tracker']
            head = load_head(folder/spec['head'], device)
            line = head.line is not None
            if head.extra is not None:
                head = BeatInformed(bh, head).eval()
            melody = HeadMelody(encoder, head, device, line, **spec.get('decoding', {}))
            notes = melody.notes(melody.probabilities(wave))
    return events, bars, notes


def transcribe(args):
    # -I omits the script directory. Add only the pinned runtime and this node.
    sys.path.extend([str(Path(__file__).resolve().parent), str(args.modules)])
    if args.extra:
        sys.path.append(str(args.extra))
    import torch
    from ss2 import exports_sheetsage2
    from sheetsage2_refined import SheetSage2Refined
    from sheetsage2_refined.transcribe import load_waveform
    from sheetsage2_runner import listening_flac
    from sheet_notation import convert
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    start = time.perf_counter()
    # Build weights outside inference_mode: BatchDecoder checks tensor versions.
    pipe = SheetSage2Refined.load(folder=args.out, device=str(device))
    loaded = time.perf_counter()
    source = listening_flac(args.listening_pcm, args.out) if args.listening_pcm else args.audio
    wave = load_waveform(source, pipe.model.sample_rate)
    if len(wave) <= pipe.model.encoder.config.n_fft // 2:
        raise ValueError('Extrait trop court pour détecter une partition.')
    duration = len(wave) / pipe.model.sample_rate
    events, bars, notes = _analyse(pipe, wave, args.engine, args.out, device)
    abc, warnings = convert(exports_sheetsage2, events, duration, args.melody_only,
                            bars=bars, notes=notes)
    return dict(abc=abc, warnings=warnings, device=str(device), seconds=duration,
                load_seconds=round(loaded-start, 1),
                transcribe_seconds=round(time.perf_counter()-loaded, 1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', choices=('refined', 'refined_beats', 'refined_beats_melody'), required=True)
    for opt in ('modules', 'audio', 'out', 'result'):
        parser.add_argument('--'+opt, required=True, type=Path)
    parser.add_argument('--extra', type=Path)
    parser.add_argument('--listening-pcm', type=Path)
    parser.add_argument('--melody-only', action='store_true')
    args = parser.parse_args()
    try:
        result = transcribe(args)
    except Exception as exc:
        traceback.print_exc()
        result = dict(abc_error=f'Refined · {type(exc).__name__} · {str(exc)[:450]}')
    args.result.write_text(json.dumps(result, ensure_ascii=False), 'utf8')
