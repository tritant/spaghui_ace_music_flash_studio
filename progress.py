"""Translate Studio stage counters to SpaghUI's per-node fraction."""
from contextlib import contextmanager


class StudioProgress:
    # Estimated shares of one generation. Actual counters drive each range.
    _ranges = {
        'LM': (0, 3), 'plan': (3, 5), 'abc': (5, 10),
        'Influence · lecture musicale': (10, 12), 'Édition · lecture musicale': (10, 12),
        'music': (12, 72), 'Encodage': (72, 74),
        'DiT': (74, 85), 'Décodage': (85, 100),
    }

    def __init__(self, checkpoint, mode):
        self.report = getattr(checkpoint, 'report', None)
        self.mode = mode
        self.last = 0
        self.index = None
        self.split_high = None

    @contextmanager
    def separating(self):
        self.split_high = 0
        try:
            yield
        finally:
            self.split_high = None

    def split_stage(self, label, ratio, total):
        # The host uses the same stage boundaries for each item in a batch.
        if label.endswith(' s écoulées'):
            return
        fraction = None
        if label == 'Séparation · Écriture des pistes':
            fraction = .94 + .06 * ratio
        elif label.endswith(' pistes calculées'):
            fraction = .94
        elif label.endswith(' · Décodage des pistes'):
            fraction = .86 + .08 * ratio
        elif label.endswith(' · Réception des pistes'):
            fraction = .86
        elif label == 'HDemucs' or label.endswith(' · Calcul'):
            if total:
                fraction = .10 + .76 * ratio
            else:
                self.split_high = max(self.split_high, .10)
        elif ' · Chargement · ' in label:
            self.split_high = max(self.split_high, .08)
        elif ' · Détection GPU' in label:
            self.split_high = max(self.split_high, .06)
        elif label.startswith('Téléchargement · ') and label.endswith('%'):
            value = label.rsplit(' · ', 1)[-1][:-1]
            if value.isdecimal():
                fraction = .05 * min(100, int(value)) / 100
        if fraction is not None:
            self.split_high = max(self.split_high, fraction)
        if self.index is not None:
            self.item(self.render_end + (100 - self.render_end) * self.split_high)
        else:
            # Leave room for transcription on a combined action.
            self.advance(2 + (53 if self.mode == 'asr' else 96) * self.split_high)

    def advance(self, percent):
        # Keep retries monotonic and let the host mark the job complete.
        percent = min(99, percent)
        if self.report and percent > self.last:
            self.report(percent / 100)
            self.last = percent

    def begin(self, index, count, separate):
        self.index = index
        self.count = count
        self.render_end = 90 if separate else 100
        self.item(0)

    def item(self, percent):
        # Reserve 8% once for shared preparation, 1% for publishing outputs.
        self.advance(8 + 91 * (self.index + percent / 100) / self.count)

    def stage(self, label, done, total):
        ratio = min(1, max(0, done / total)) if total else 0
        if self.split_high is not None:
            self.split_stage(label, ratio, total)
            return
        if not self.report:
            return
        if self.index is None and self.mode == 'midi':
            midi = None
            if label.startswith('Téléchargement · audio-v'):
                midi = 3 + 9 * (int(label.split(' · ')[-1][:-1])/100 if label.endswith('%') else 0)
            elif label.startswith('Dettato · '):
                midi = 20 + 61 * ratio if total else {
                    'Installation du moteur Vulkan': 13, 'Détection GPU': 14,
                    'Chargement': 15, 'Accordage': 20, 'Notes': 82,
                    'Correction': 85, 'Instruments': 91, 'Batterie': 94,
                    'Transcription terminée': 96, 'Écriture MIDI': 98,
                }.get(label.split(' · ')[1], 0)
            elif label.startswith('Traitement · '):
                midi = 15
            if midi is not None:
                self.advance(midi)
                return
        if self.index is None:
            if label == 'Partition · Lecture de la source':
                self.advance(2)
            elif label == 'SheetSage2':
                self.advance(15 if self.mode == 'transcribe' else 5 if self.mode == 'partition' else 2)
            elif label == 'HDemucs':
                # HDemucs also runs on B before the first cover.
                self.advance(10 + 87 * ratio if self.mode == 'separate' else 4 + 2 * ratio)
            elif label in ('Influence · analyse de B','Édition · encodage'):
                self.advance(6 + 2 * ratio)
            elif self.mode == 'asr' and label.startswith('Édition · Paroles · '):
                self.advance(60)
            elif label.startswith(('Séparation · ', 'Traitement · ')):
                self.advance(15)
            return
        if label in ('Pistes', 'HDemucs'):
            self.item(self.render_end + (100 - self.render_end) * ratio)
            return
        if self.mode == 'plan' and label == 'plan':
            start, end = 3, 100
        elif self.mode == 'score' and label in ('plan', 'abc'):
            start, end = (3, 18) if label == 'plan' else (18, 100)
        elif label in self._ranges:
            start, end = self._ranges[label]
        else:
            return
        self.item((start + (end - start) * ratio) * self.render_end / 100)
