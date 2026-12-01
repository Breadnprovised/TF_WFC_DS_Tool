#!/usr/bin/env python3
"""
Transformers: War for Cybertron (DS) - audio browser.

Lists every sound in the game, sorted into categories (dialogue by speaker,
music, player characters, enemies, sound effects) or by the folder it is
stored in. Sounds can be previewed and exported as standard 16-bit WAV files.

Usage:
    python wfc_audio_gui.py ["path to the game folder"]

Keys: Space = play / stop, Enter = play, Ctrl+E = export selected,
      click the waveform to play from that point.
"""
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
from PySide6.QtCore import Qt, QTimer, QSettings, QElapsedTimer, QBuffer, QByteArray, QIODevice, QEvent
from PySide6.QtGui import QImage, QPainter, QColor, QPen, QFont, QKeySequence, QShortcut, QBrush, QFontDatabase
from PySide6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
                               QComboBox, QLineEdit, QTreeWidget, QTreeWidgetItem, QSplitter, QCheckBox,
                               QProgressBar, QFileDialog, QMessageBox, QAbstractItemView, QMainWindow,
                               QSizePolicy, QHeaderView)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wfc_audio as wa  # noqa: E402
from wfc_theme import apply_light_theme  # noqa: E402

APP_TITLE = 'War for Cybertron DS - Audio Browser'
WAVE_W, WAVE_H = 640, 170
CACHE_BYTES = 300 * 1024 * 1024
WAVE_BG = QColor(30, 34, 40)          # #1e2228
WAVE_MID = QColor(60, 66, 76)
WAVE_FG = QColor(110, 170, 235)
PLAYHEAD = QColor('#ffcc44')
ORDER = {'Dialogue': 0, 'Music': 1, 'Characters': 2, 'Enemies': 3, 'Sound effects': 4, 'Other': 10}


def fmt_time(t):
    if t is None:
        return ''
    m, s = divmod(t, 60)
    return f'{int(m)}:{s:04.1f}'


def fmt_size(n):
    return f'{n / 1024:,.0f} KB' if n >= 1024 else f'{n} B'


def _safe(name):
    bad = '<>:"/\\|?*'
    return ''.join('_' if c in bad or ord(c) < 32 else c for c in name).strip(' .') or '_'


# ------------------------------------------------------------- playback --
class Player:
    """Plays int16 PCM. Uses Qt Multimedia (QAudioSink) when available,
    otherwise the system player (winsound on Windows, afplay on macOS,
    paplay/aplay/ffplay on Linux) with a temporary WAV file."""

    def __init__(self):
        self.playing = False
        self.loop = False
        self.pcm = None
        self.rate = 32000
        self.length = 0.0
        self.start_pos = 0.0
        self.clock = QElapsedTimer()
        self.sink = None
        self.buf = None
        self.proc = None
        self.tmpdir = None
        self.flip = 0
        self.backend = None            # chosen on first play (see _ensure_backend)
        self.device = None

    def _ensure_backend(self):
        """Pick the output on first use, so a broken audio setup can never
        stop the viewer from starting. WFC_AUDIO_BACKEND=system forces the
        system player."""
        if self.backend is not None:
            return
        if os.environ.get('WFC_AUDIO_BACKEND', '').lower() != 'system':
            try:
                from PySide6.QtMultimedia import QMediaDevices
                dev = QMediaDevices.defaultAudioOutput()
                if not dev.isNull():
                    self.device = dev
                    self.backend = 'qt'
                    return
            except Exception:
                pass
        self.backend = self._system_backend() or 'none'

    @staticmethod
    def _system_backend():
        if os.name == 'nt':
            try:
                import winsound  # noqa: F401
                return 'winsound'
            except ImportError:
                return None
        cands = ['afplay'] if sys.platform == 'darwin' else ['paplay', 'aplay', 'ffplay']
        for c in cands:
            if shutil.which(c):
                return c
        return None

    # --- Qt Multimedia ---------------------------------------------------
    def _qt_format(self):
        from PySide6.QtMultimedia import QAudioFormat
        pref = self.device.preferredFormat()
        fmt = QAudioFormat()
        fmt.setSampleRate(pref.sampleRate() or 48000)
        fmt.setChannelCount(max(1, min(2, pref.channelCount() or 2)))
        fmt.setSampleFormat(QAudioFormat.Int16)
        if not self.device.isFormatSupported(fmt):
            fmt.setSampleFormat(QAudioFormat.Float)
        return fmt

    def _qt_play(self, pcm, rate, pos):
        from PySide6.QtMultimedia import QAudioSink, QAudioFormat
        fmt = self._qt_format()
        out_rate = fmt.sampleRate()
        mono = pcm.astype(np.float32).mean(axis=1) if pcm.shape[1] > 1 else pcm[:, 0].astype(np.float32)
        start = int(pos * rate)
        mono = mono[start:]
        if out_rate != rate and len(mono):
            n_out = max(1, int(round(len(mono) * out_rate / rate)))
            x = np.linspace(0, len(mono) - 1, n_out)
            mono = np.interp(x, np.arange(len(mono)), mono)
        data = np.repeat(mono[:, None], fmt.channelCount(), axis=1)
        if fmt.sampleFormat() == QAudioFormat.Float:
            raw = (data / 32768.0).astype('<f4').tobytes()
        else:
            raw = np.clip(data, -32768, 32767).astype('<i2').tobytes()
        self.buf = QBuffer()
        self.buf.setData(QByteArray(raw))
        self.buf.open(QIODevice.ReadOnly)
        self.sink = QAudioSink(self.device, fmt)
        self.sink.start(self.buf)

    # --- system player ---------------------------------------------------
    def _sys_play(self, pcm, rate, pos):
        if self.tmpdir is None:
            self.tmpdir = tempfile.mkdtemp(prefix='wfc_audio_')
        self.flip ^= 1
        path = os.path.join(self.tmpdir, f'preview{self.flip}.wav')
        start = int(pos * rate)
        wa.write_wav(path, pcm[start:] if start else pcm, rate)
        if self.backend == 'winsound':
            import winsound
            winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
        else:
            cmd = {'afplay': ['afplay', path], 'paplay': ['paplay', path], 'aplay': ['aplay', '-q', path],
                   'ffplay': ['ffplay', '-nodisp', '-autoexit', '-loglevel', 'quiet', path]}[self.backend]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)

    # --- common ------------------------------------------------------------
    def play(self, pcm, rate, pos=0.0, loop=False):
        """Play from `pos` seconds."""
        self.stop()
        self._ensure_backend()
        if self.backend == 'none':
            raise RuntimeError('No audio output found on this system.\n'
                               'Sounds can still be exported to WAV.')
        self.pcm, self.rate, self.loop = pcm, rate, loop
        self.length = len(pcm) / rate if rate else 0.0
        pos = max(0.0, min(pos, self.length))
        if self.backend == 'qt':
            self._qt_play(pcm, rate, pos)
        else:
            self._sys_play(pcm, rate, pos)
        self.playing = True
        self.start_pos = pos
        self.clock.start()

    def stop(self):
        if self.sink is not None:
            try:
                self.sink.stop()
            except Exception:
                pass
            self.sink = None
        if self.buf is not None:
            self.buf.close()
            self.buf = None
        if self.backend == 'winsound':
            try:
                import winsound
                winsound.PlaySound(None, 0)
            except Exception:
                pass
        if self.proc is not None:
            try:
                self.proc.terminate()
            except Exception:
                pass
            self.proc = None
        self.playing = False

    def position(self):
        """Current position in seconds, or None when stopped. Restarts
        looping sounds from the beginning when they reach the end."""
        if not self.playing:
            return None
        pos = self.start_pos + self.clock.elapsed() / 1000.0
        if pos >= self.length:
            if self.loop and self.length > 0:
                self.play(self.pcm, self.rate, 0.0, True)
                return 0.0
            self.stop()
            return None
        return pos

    def close(self):
        self.stop()
        if self.tmpdir:
            shutil.rmtree(self.tmpdir, ignore_errors=True)


# ------------------------------------------------------------- waveform --
class WaveView(QWidget):
    """Dark waveform strip with a playhead; click to seek."""

    def __init__(self, on_click):
        super().__init__()
        self.on_click = on_click
        self.peaks = None          # (lo, hi) arrays per pixel column for the current width
        self.mono = None
        self.text = ''
        self.playhead = None       # 0..1 or None
        self.setFixedHeight(WAVE_H)
        self.setMinimumWidth(WAVE_W // 2)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setCursor(Qt.PointingHandCursor)

    def set_empty(self, text=''):
        self.mono = None
        self.peaks = None
        self.text = text
        self.playhead = None
        self.update()

    def set_pcm(self, pcm):
        m = pcm.astype(np.float32)
        self.mono = m[:, 0] if m.shape[1] == 1 else m.mean(axis=1)
        self.peaks = None
        self.text = ''
        self.playhead = None
        self.update()

    def _compute_peaks(self, w):
        n = len(self.mono)
        if not n:
            return np.zeros(w), np.zeros(w)
        edges = np.linspace(0, n, w + 1).astype(int)
        starts = np.minimum(edges[:-1], n - 1)
        # reduceat over [start_i, start_i+1); a repeated start gives that single sample
        return np.minimum.reduceat(self.mono, starts), np.maximum.reduceat(self.mono, starts)

    def set_playhead(self, frac):
        if frac != self.playhead:
            self.playhead = frac
            self.update()

    def resizeEvent(self, e):
        self.peaks = None
        super().resizeEvent(e)

    def paintEvent(self, e):
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, WAVE_BG)
        if self.mono is None:
            if self.text:
                p.setPen(QColor('#99aaaa'))
                p.drawText(self.rect(), Qt.AlignCenter, self.text)
            p.end()
            return
        mid = h // 2
        p.setPen(WAVE_MID)
        p.drawLine(0, mid, w, mid)
        if self.peaks is None or len(self.peaks[0]) != w:
            self.peaks = self._compute_peaks(w)
        lo, hi = self.peaks
        p.setPen(WAVE_FG)
        scale = (mid - 4) / 32768.0
        for x in range(w):
            p.drawLine(x, int(mid - hi[x] * scale), x, int(mid - lo[x] * scale))
        if self.playhead is not None:
            x = int(self.playhead * w)
            p.setPen(QPen(PLAYHEAD, 2))
            p.drawLine(x, 0, x, h)
        p.end()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.mono is not None and self.width():
            self.on_click(max(0.0, min(1.0, e.position().x() / self.width())))


# ------------------------------------------------------------ browser --
class AudioBrowser(QWidget):
    """The audio browser (list, waveform, playback, export)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.index = None
        self.index_folder = None
        self.leaf = {}                 # id(QTreeWidgetItem) -> Sound
        self.items = {}                # id(item) -> item (keeps Python wrappers stable)
        self.cache = {}                # path -> (pcm, info)
        self.cache_order = []
        self.current = None
        self.current_pcm = None
        self.q = queue.Queue()
        self.busy = False
        self.stop_flag = threading.Event()
        self.player = Player()
        self.settings = QSettings('wfc-ds-tools', 'viewer')
        self._build_ui()
        self._poll_timer = QTimer(self, interval=50, timeout=self._poll)
        self._poll_timer.start()
        self._tick_timer = QTimer(self, interval=40, timeout=self._tick)
        self._tick_timer.start()
        self._search_timer = QTimer(self, singleShot=True, interval=250, timeout=self.rebuild)

    # ---------------------------------------------------------- layout --
    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 2)
        lay.setSpacing(4)

        top = QHBoxLayout()
        b = QPushButton('Open game folder...')
        b.clicked.connect(self.ask_folder)
        top.addWidget(b)
        top.addWidget(QLabel('  Language:'))
        self.lang_cb = QComboBox()
        self.lang_cb.setMinimumWidth(130)
        self.lang_cb.currentIndexChanged.connect(lambda *_: self.rebuild())
        top.addWidget(self.lang_cb)
        top.addWidget(QLabel('  Sort by:'))
        self.group_cb = QComboBox()
        self.group_cb.addItems(['Category', 'Folder'])
        self.group_cb.currentIndexChanged.connect(lambda *_: self.rebuild())
        top.addWidget(self.group_cb)
        top.addWidget(QLabel('  Search:'))
        self.search = QLineEdit()
        self.search.setMinimumWidth(220)
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda *_: self._search_timer.start())
        top.addWidget(self.search)
        top.addStretch(1)
        b = QPushButton('Export selected...')
        b.clicked.connect(lambda: self.export(False))
        top.addWidget(b)
        b = QPushButton('Export all listed...')
        b.clicked.connect(lambda: self.export(True))
        top.addWidget(b)
        lay.addLayout(top)

        self.path_lbl = QLabel('')
        self.path_lbl.setStyleSheet('color:#666; padding-left:2px')
        lay.addWidget(self.path_lbl)

        split = QSplitter(Qt.Horizontal)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(5)
        self.tree.setHeaderLabels(['Sound', 'Length', 'Format', 'Stored in', 'Size'])
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setUniformRowHeights(True)
        hdr = self.tree.header()
        hdr.setStretchLastSection(False)
        hdr.setSectionResizeMode(0, QHeaderView.Stretch)
        for col, w in ((1, 60), (2, 150), (3, 170), (4, 70)):
            hdr.setSectionResizeMode(col, QHeaderView.Interactive)
            self.tree.setColumnWidth(col, w)
        self.tree.itemSelectionChanged.connect(self._on_select)
        self.tree.itemActivated.connect(self._on_activate)            # double-click / Enter
        self.tree.installEventFilter(self)          # Space would otherwise go to type-to-search
        split.addWidget(self.tree)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(8, 0, 0, 0)
        self.title_lbl = QLabel('')
        f = self.title_lbl.font()
        f.setPointSize(f.pointSize() + 3)
        f.setBold(True)
        self.title_lbl.setFont(f)
        self.title_lbl.setWordWrap(True)
        rl.addWidget(self.title_lbl)
        self.info_lbl = QLabel('')
        self.info_lbl.setWordWrap(True)
        self.info_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        rl.addWidget(self.info_lbl)
        rl.addSpacing(6)
        self.wave = WaveView(self._on_wave_click)
        rl.addWidget(self.wave)
        ctl = QHBoxLayout()
        self.play_btn = QPushButton('Play  (Space)')
        self.play_btn.setMinimumWidth(120)
        self.play_btn.clicked.connect(self.toggle_play)
        ctl.addWidget(self.play_btn)
        ctl.addSpacing(10)
        self.loop_cb = QCheckBox('Loop')
        ctl.addWidget(self.loop_cb)
        ctl.addSpacing(6)
        b = QPushButton('Export this sound...')
        b.clicked.connect(self.export_current)
        ctl.addWidget(b)
        ctl.addStretch(1)
        self.time_lbl = QLabel('')
        self.time_lbl.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        ctl.addWidget(self.time_lbl)
        rl.addLayout(ctl)
        hint = QLabel('Click the waveform to play from that point.')
        hint.setStyleSheet('color:#777')
        rl.addWidget(hint)
        rl.addStretch(1)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([700, WAVE_W + 20])
        lay.addWidget(split, 1)

        sb = QHBoxLayout()
        self.status = QLabel('Open the game folder (or its data folder) to begin.')
        sb.addWidget(self.status, 1)
        self.prog = QProgressBar()
        self.prog.setFixedWidth(220)
        self.prog.setTextVisible(False)
        self.prog.setRange(0, 1)
        self.prog.setValue(0)
        sb.addWidget(self.prog)
        lay.addLayout(sb)

        for key, fn in ((Qt.Key_Space, self._space), ('Ctrl+E', lambda: self.export(False))):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.WidgetWithChildrenShortcut)
            sc.activated.connect(fn)
        self.wave.set_empty()

    def eventFilter(self, obj, e):
        if obj is self.tree and e.type() == QEvent.KeyPress and e.key() == Qt.Key_Space \
                and not e.modifiers():
            self.toggle_play()
            return True
        return super().eventFilter(obj, e)

    # ----------------------------------------------------------- folder --
    def ask_folder(self):
        d = QFileDialog.getExistingDirectory(self, 'Game folder (or its data folder)',
                                             self.settings.value('folder', '') or '')
        if d:
            self.settings.setValue('folder', d)
            self.open_folder(d)

    def open_folder(self, folder, force=False):
        if self.busy:
            QMessageBox.information(self, APP_TITLE, 'Please wait for the current job to finish.')
            return
        if not force and self.index is not None and folder == self.index_folder:
            return
        self.player.stop()
        self.status.setText('Reading the audio folders...')
        self.prog.setRange(0, 0)               # indeterminate
        self.busy = True
        self.index_folder = folder

        def work():
            try:
                self.q.put(('index', wa.AudioIndex(folder)))
            except Exception as ex:
                self.q.put(('index_err', ex))
        threading.Thread(target=work, daemon=True).start()

    def _index_ready(self, ix):
        self.busy = False
        self.prog.setRange(0, 1)
        self.prog.setValue(0)
        self.index = ix
        self.cache.clear()
        self.cache_order.clear()
        self.path_lbl.setText(ix.dir)
        self.lang_cb.blockSignals(True)
        prev = self.lang_cb.currentData()
        self.lang_cb.clear()
        for l in ix.languages or ['SFX']:
            self.lang_cb.addItem(wa.LANGS.get(l, l), l)
        k = self.lang_cb.findData(prev)
        self.lang_cb.setCurrentIndex(k if k >= 0 else 0)
        self.lang_cb.blockSignals(False)
        self.rebuild()

    # ------------------------------------------------------------- tree --
    def _lang(self):
        return self.lang_cb.currentData() or 'US'

    def _visible_sounds(self):
        if not self.index:
            return []
        terms = self.search.text().lower().split()
        out = []
        for s in self.index.for_language(self._lang()):
            if terms:
                hay = f'{s.name} {" ".join(s.category)} {s.folder} {s.campaign or ""}'.lower()
                if not all(t in hay for t in terms):
                    continue
            out.append(s)
        return out

    def rebuild(self):
        sel_path = self.current.path if self.current else None
        self.tree.blockSignals(True)
        self.tree.clear()
        self.leaf.clear()
        self.items.clear()
        sounds = self._visible_sounds()
        by_folder = self.group_cb.currentText() == 'Folder'
        groups = {}
        for s in sounds:
            path = tuple(s.folder.split('/')) if by_folder else s.category
            groups.setdefault(path, []).append(s)
        searching = bool(self.search.text().strip())
        nodes = {}
        bold = self.tree.font()
        bold.setBold(True)

        def node(path):
            if path in nodes:
                return nodes[path]
            parent = node(path[:-1]) if len(path) > 1 else None
            it = QTreeWidgetItem([path[-1]])
            if parent is None:
                self.tree.addTopLevelItem(it)
                it.setFont(0, bold)
            else:
                parent.addChild(it)
            self.items[id(it)] = it
            it.setExpanded(searching and len(sounds) < 400)
            nodes[path] = it
            return it

        if by_folder:
            key = lambda p: [x.lower() for x in p]
        else:
            key = lambda p: (ORDER.get(p[0], 50), [x.lower() for x in p])
        count = 0
        select_item = None
        bad = QBrush(QColor('#aa3333'))
        for path in sorted(groups, key=key):
            g = node(path)
            for s in sorted(groups[path], key=lambda s: s.name.lower()):
                it = QTreeWidgetItem(self._row(s))
                for c in (1, 4):
                    it.setTextAlignment(c, Qt.AlignRight | Qt.AlignVCenter)
                if s.fmt == 'unreadable':
                    it.setForeground(0, bad)
                if s.standin:
                    it.setToolTip(0, 'Not in this language: uses the English recording')
                g.addChild(it)
                self.leaf[id(it)] = s
                self.items[id(it)] = it
                count += 1
                if sel_path and s.path == sel_path and select_item is None:
                    select_item = it
        for path, it in nodes.items():
            it.setText(0, f'{path[-1]}  ({self._count_leaves(it)})')
        self.tree.blockSignals(False)
        if select_item is not None:
            self.tree.scrollToItem(select_item)
            select_item.setSelected(True)
            self.tree.setCurrentItem(select_item)
        lang = wa.LANGS.get(self._lang(), self._lang())
        standins = sum(1 for s in sounds if s.standin)
        self.status.setText(f'{count:,} sounds listed ({lang} + non-localized)'
                            + (f' - {standins} use the English recording' if standins else ''))

    def _count_leaves(self, it):
        n = 0
        for i in range(it.childCount()):
            c = it.child(i)
            n += 1 if id(c) in self.leaf else self._count_leaves(c)
        return n

    def _row(self, s):
        name = os.path.splitext(s.name)[0] + ('  (English)' if s.standin else '')
        return [name, fmt_time(s.duration), s.fmt, s.folder, fmt_size(s.size)]

    # ------------------------------------------------------- selection --
    def _selected_sound(self):
        cur = self.tree.currentItem()
        if cur is not None and cur.isSelected() and id(cur) in self.leaf:
            return self.leaf[id(cur)]
        for it in self.tree.selectedItems():
            if id(it) in self.leaf:
                return self.leaf[id(it)]
        return None

    def _on_select(self):
        s = self._selected_sound()
        if s is None or s is self.current:
            return
        self.player.stop()
        self.current = s
        self.current_pcm = None
        self.title_lbl.setText(os.path.splitext(s.name)[0])
        self.info_lbl.setText(self._info_text(s))
        self.wave.set_empty('Loading...')
        self.time_lbl.setText('')
        self._load(s, autoplay=False)

    def _info_text(self, s, audio=''):
        cat = ' / '.join(s.category)
        lang = 'not localized' if s.lang == 'SFX' else f'language {wa.LANGS.get(s.lang, s.lang)}'
        lines = [f'Category: {cat}']
        if s.campaign:
            lines.append(f'Campaign: {s.campaign}')
        lines.append(f'Folder: {s.folder}   ({lang})')
        lines.append(f'File: {s.path}')
        if s.standin:
            lines.append('(uses the English recording)')
        if audio:
            lines.append(audio)
        return '\n'.join(lines)

    def _load(self, s, autoplay):
        if s.path in self.cache:
            self._loaded(s, *self.cache[s.path], autoplay=autoplay)
            return

        def work():
            try:
                pcm, info = s.load()
                self.q.put(('loaded', s, pcm, info, autoplay))
            except Exception as ex:
                self.q.put(('load_err', s, ex))
        threading.Thread(target=work, daemon=True).start()

    def _loaded(self, s, pcm, info, autoplay=False):
        if s.path not in self.cache:
            self.cache[s.path] = (pcm, info)
            self.cache_order.append(s.path)
            while (sum(self.cache[k][0].nbytes for k in self.cache_order) > CACHE_BYTES
                   and len(self.cache_order) > 1):
                self.cache.pop(self.cache_order.pop(0), None)
        if s is not self.current:
            return
        self.current_pcm = (pcm, info)
        s.duration = len(pcm) / info['rate'] if info['rate'] else 0
        self.wave.set_pcm(pcm)
        self.time_lbl.setText(f'0:00.0 / {fmt_time(s.duration)}')
        ch = 'mono' if info['channels'] == 1 else f"{info['channels']} channels"
        loop = ''
        if info.get('loops'):
            lp = info['loops'][0]
            loop = f", loops {fmt_time(lp[2] / info['rate'])}-{fmt_time((lp[3] + 1) / info['rate'])}"
        self.info_lbl.setText(self._info_text(
            s, f"Audio: {info['codec']}, {info['rate']:,} Hz {ch}, {fmt_time(s.duration)}{loop}"))
        if info.get('loops'):
            self.loop_cb.setChecked(True)
        if autoplay:
            self.play()

    # ---------------------------------------------------------- playback --
    def _on_activate(self, item, _col=0):
        # only sounds play; double-clicking a group just opens / closes it
        if item is not None and id(item) in self.leaf:
            self.play()

    def _on_wave_click(self, frac):
        if not self.current_pcm:
            return
        pcm, info = self.current_pcm
        self.play(pos=frac * len(pcm) / info['rate'])

    def _space(self):
        if isinstance(QApplication.focusWidget(), QLineEdit):
            return
        self.toggle_play()

    def toggle_play(self):
        if self.player.playing:
            self.player.stop()
        else:
            self.play()

    def play(self, pos=0.0):
        s = self._selected_sound() or self.current
        if s is None:
            return
        if s is not self.current:
            self._on_select()
        if not self.current_pcm:
            self._load(s, autoplay=True)
            return
        pcm, info = self.current_pcm
        try:
            self.player.play(pcm, info['rate'], pos, self.loop_cb.isChecked())
        except Exception as ex:
            QMessageBox.critical(self, APP_TITLE, f'Could not play the sound:\n{ex}')

    def _tick(self):
        pos = self.player.position()
        self.play_btn.setText('Stop  (Space)' if pos is not None else 'Play  (Space)')
        if self.current_pcm:
            pcm, info = self.current_pcm
            dur = len(pcm) / info['rate'] if info['rate'] else 0
            if pos is None:
                self.wave.set_playhead(None)
            else:
                self.wave.set_playhead(pos / dur if dur else 0)
                self.time_lbl.setText(f'{fmt_time(pos)} / {fmt_time(dur)}')

    # ------------------------------------------------------------ export --
    def _sounds_under(self, items):
        out, seen, used = [], set(), set()

        def walk(it):
            if id(it) in self.leaf:
                s = self.leaf[id(it)]
                if s.path not in seen:
                    seen.add(s.path)
                    rel = self._export_path(it, s)
                    if rel.lower() in used:
                        rel = rel[:-4] + '_' + _safe(s.folder.replace('/', '_')) + '.wav'
                    used.add(rel.lower())
                    out.append((s, rel))
            else:
                for i in range(it.childCount()):
                    walk(it.child(i))
        for it in items:
            walk(it)
        return out

    def _export_path(self, it, s):
        parts = []
        p = it.parent()
        while p is not None:
            parts.insert(0, p.text(0).rsplit('  (', 1)[0])
            p = p.parent()
        safe = [_safe(x) for x in parts]
        if s.lang != 'SFX':
            safe.insert(0, _safe(wa.LANGS.get(s.lang, s.lang)))
        return os.path.join(*safe, _safe(os.path.splitext(s.name)[0]) + '.wav')

    def export_current(self):
        if self.current is None:
            QMessageBox.information(self, APP_TITLE, 'Select a sound first.')
            return
        s = self.current
        start = os.path.join(self.settings.value('audio_export_dir', '') or '',
                             _safe(os.path.splitext(s.name)[0]) + '.wav')
        path, _ = QFileDialog.getSaveFileName(self, 'Export sound', start, 'WAV audio (*.wav)')
        if path:
            if not path.lower().endswith('.wav'):
                path += '.wav'
            self.settings.setValue('audio_export_dir', os.path.dirname(path))
            self._run_export([(s, os.path.basename(path))], os.path.dirname(path))

    def export(self, all_listed=False):
        if self.busy or not self.index:
            return
        if all_listed:
            items = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        else:
            items = self.tree.selectedItems()
        todo = self._sounds_under(items)
        if not todo:
            QMessageBox.information(self, APP_TITLE, 'Nothing is listed.' if all_listed else
                                    'Select sounds or folders in the list first.')
            return
        d = QFileDialog.getExistingDirectory(self, f'Export {len(todo):,} sound(s) to...',
                                             self.settings.value('audio_export_dir', '') or '')
        if d:
            self.settings.setValue('audio_export_dir', d)
            self._run_export(todo, d)

    def _run_export(self, todo, out_dir):
        self.busy = True
        self.stop_flag.clear()
        self.prog.setRange(0, len(todo))
        self.prog.setValue(0)

        def work():
            fails, done = [], 0
            for i, (s, rel) in enumerate(todo):
                if self.stop_flag.is_set():
                    break
                dst = os.path.join(out_dir, rel)
                try:
                    if s.path in self.cache:
                        pcm, info = self.cache[s.path]
                    else:
                        pcm, info = s.load()
                    os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
                    wa.write_wav(dst, pcm, info['rate'], info.get('loops') or ())
                    done += 1
                except Exception as ex:
                    fails.append(f'{s.name}: {ex}')
                if i % 10 == 0:
                    self.q.put(('export_progress', i + 1, len(todo)))
            self.q.put(('export_done', done, fails, out_dir))
        threading.Thread(target=work, daemon=True).start()

    # -------------------------------------------------------------- queue --
    def _poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == 'index':
                    self._index_ready(msg[1])
                elif kind == 'index_err':
                    self.busy = False
                    self.index_folder = None
                    self.prog.setRange(0, 1)
                    self.prog.setValue(0)
                    self.index = None
                    self.tree.clear()
                    self.leaf.clear()
                    self.status.setText('')
                    QMessageBox.critical(self, APP_TITLE, f"Could not read the game's audio:\n{msg[1]}")
                elif kind == 'loaded':
                    self._loaded(msg[1], msg[2], msg[3], msg[4])
                elif kind == 'load_err':
                    if msg[1] is self.current:
                        self.wave.set_empty(f'Cannot play: {msg[2]}')
                elif kind == 'export_progress':
                    self.prog.setValue(msg[1])
                    self.status.setText(f'Exporting... {msg[1]:,} / {msg[2]:,}')
                elif kind == 'export_done':
                    self.busy = False
                    done, fails, out_dir = msg[1], msg[2], msg[3]
                    self.prog.setRange(0, 1)
                    self.prog.setValue(0)
                    self.status.setText(f'Exported {done:,} sound(s) to {out_dir}'
                                        + (f' - {len(fails)} failed' if fails else ''))
                    if fails:
                        QMessageBox.warning(self, APP_TITLE, f'{len(fails)} sound(s) could not be exported:\n\n'
                                            + '\n'.join(fails[:15]) + ('\n...' if len(fails) > 15 else ''))
        except queue.Empty:
            pass

    def stop_audio(self):
        self.player.stop()

    def close_audio(self):
        self.stop_flag.set()
        self.player.close()


# ------------------------------------------------------------ standalone --
class AudioWindow(QMainWindow):
    def __init__(self, folder=None):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1400, 800)
        self.setMinimumSize(900, 500)
        self.browser = AudioBrowser(self)
        self.setCentralWidget(self.browser)
        m = self.menuBar().addMenu('&File')
        a = m.addAction('Open game folder...')
        a.triggered.connect(self.browser.ask_folder)
        m.addSeparator()
        a = m.addAction('Exit')
        a.triggered.connect(self.close)
        # A folder given on the command line (e.g. dragged onto the .bat) opens directly;
        # otherwise ask every launch. The last folder is only the dialog's starting point.
        if folder and os.path.isdir(folder) and wa.find_audio_root(folder):
            QTimer.singleShot(100, lambda: self.browser.open_folder(folder))
        else:
            QTimer.singleShot(0, self._ask)

    def _ask(self):
        while True:
            d = QFileDialog.getExistingDirectory(self, 'Select the extracted game folder (the one containing "data")',
                                                 self.browser.settings.value('folder', '') or '')
            if not d:
                return
            if wa.find_audio_root(d):
                self.browser.settings.setValue('folder', d)
                self.browser.open_folder(d)
                return
            if QMessageBox.question(self, APP_TITLE, f'No audio folders (Tracks, sfx, StrmUS, VoUS...) were found in\n'
                                    f'{d}\n\nChoose a different folder?') != QMessageBox.Yes:
                return

    def closeEvent(self, e):
        self.browser.close_audio()
        super().closeEvent(e)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName('WFC DS Viewer')
    apply_light_theme(app)
    w = AudioWindow(sys.argv[1] if len(sys.argv) > 1 else None)
    w.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
