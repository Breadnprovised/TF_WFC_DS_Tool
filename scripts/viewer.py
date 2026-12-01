"""
Transformers: War for Cybertron (DS) - model & texture viewer.

    pip install PySide6 PyOpenGL numpy
    python viewer.py ["path/to/game folder"]

Point it at the extracted ROM folder (the one containing `data`), or at `data`.
"""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QSettings, QStandardPaths, QPoint, QTimer, QEvent, QElapsedTimer
from PySide6.QtGui import (QShortcut, QSurfaceFormat, QImage, QPixmap, QPainter, QColor, QAction,
                           QKeySequence, QBrush)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (QApplication, QMainWindow, QTreeWidget, QTreeWidgetItem, QLineEdit,
                               QVBoxLayout, QHBoxLayout, QWidget, QSplitter, QTabWidget, QLabel,
                               QScrollArea, QComboBox, QFileDialog, QMessageBox, QProgressBar,
                               QCheckBox, QPushButton, QPlainTextEdit, QStackedWidget, QListWidget,
                               QListWidgetItem, QSlider, QGroupBox, QMenu, QSizePolicy)
from OpenGL import GL as gl

import wfc_formats as W
import wfc_anim as WA
import wfc_gltf
from wfc_theme import apply_light_theme

APP = 'WFC DS Model & Texture Viewer'


# ==========================================================================
# Game folder index
# ==========================================================================

def find_data_dir(folder):
    for cand in (os.path.join(folder, 'data'), os.path.join(folder, 'Data'), folder):
        if os.path.isdir(cand):
            try:
                names = os.listdir(cand)
            except OSError:
                continue
            if any(n.lower().endswith(('.model', '.gcb', '.texture', '.sac')) for n in names):
                return cand
    return None


# list layout: top-level groups and their sub-groups, in display order
CATEGORY_ORDER = ['Characters', 'Levels', 'Weapons', 'Props', 'Effects', 'Projectiles', 'Portraits', 'Sprites',
                  'Textures']
SUBGROUP_ORDER = {'Characters': ['Robot', 'Vehicle', 'Boss'], 'Weapons': ['Ranged', 'Melee']}


def categorize(fname):
    """-> (category, subcategory or None, display name)"""
    low = fname.lower()
    stem = fname.rsplit('.', 1)[0]
    if low.endswith('.model'):
        parts = stem.split('.', 1)
        prefix, name = (parts[0], parts[1]) if len(parts) == 2 else ('', stem)
        pl = prefix.lower()
        if pl in ('rig01', 'rig02'):
            return 'Characters', 'Robot', f'{name}  ({prefix})'
        if pl in ('rig03', 'rig04'):
            return 'Characters', 'Boss', f'{name}  ({prefix})'
        if pl.endswith('vehicle'):
            return 'Characters', 'Vehicle', name
        return 'Props', None, stem
    if low.endswith('.gcb'):
        if low.startswith('level'):
            return 'Levels', None, stem
        if low.startswith('fx_'):
            return 'Effects', None, stem
        if low.startswith('projectile'):
            return 'Projectiles', None, stem
        if low.startswith(('range', 'ranged_')):
            return 'Weapons', 'Ranged', stem
        if low.startswith('melee_'):
            return 'Weapons', 'Melee', stem
        return 'Props', None, stem
    if low.endswith('.texture'):
        return 'Textures', None, fname[:-len('.texture')]
    if low.endswith('.sac'):
        if low in ('portraitsab.sac', 'portraitsdc.sac'):
            return 'Portraits', None, stem
        if low.startswith('portrait'):
            name = stem[len('portrait'):]
            return 'Portraits', None, name[:1].upper() + name[1:]
        return 'Sprites', None, stem
    return None


class TexIndexer(QThread):
    """Scans every .model/.gcb for texture-info objects (format + palette) and
    notes the files that contain no mesh data."""
    progress = Signal(int, int)
    done = Signal(dict, dict, list)

    def __init__(self, paths):
        super().__init__()
        self.paths = paths
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        infos, src, nomesh = {}, {}, []
        n = len(self.paths)
        for i, p in enumerate(self.paths):
            if self._stop:
                return
            try:
                data = W.load_file(p)
                blob = W.Blob(data)
                if not W.find_meshes(blob):
                    nomesh.append(os.path.basename(p).lower())
                for ti in W.find_texinfos(blob):
                    old = infos.get(ti.key)
                    if old is None or len(ti.palette) > len(old.palette):
                        infos[ti.key] = ti
                        src[ti.key] = os.path.basename(p)
            except Exception:
                pass
            if i % 10 == 0 or i == n - 1:
                self.progress.emit(i + 1, n)
        self.done.emit(infos, src, nomesh)


# ==========================================================================
# 3D view
# ==========================================================================

def perspective(fovy, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fovy) / 2)
    return np.array([[f / aspect, 0, 0, 0],
                     [0, f, 0, 0],
                     [0, 0, (far + near) / (near - far), -1],
                     [0, 0, 2 * far * near / (near - far), 0]], np.float32)


class ModelView(QOpenGLWidget):
    def __init__(self, get_texture, parent=None):
        super().__init__(parent)
        self.get_texture = get_texture      # key -> (rgba ndarray, TexInfo) or None
        self.meshes = []
        self.visible = []
        self.gl_tex = {}
        self.pending_delete = []
        self.yaw, self.pitch, self.dist = -60.0, 20.0, 10.0
        self.target = np.zeros(3, np.float32)
        self.radius = 5.0
        self.last = None
        self.wireframe = False
        self.textured = True
        self.smooth = False
        self.bg = (0.16, 0.17, 0.19)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(200, 200)

    # ---- data -------------------------------------------------------------
    def set_meshes(self, meshes):
        self.pending_delete += list(self.gl_tex.values())
        self.gl_tex = {}
        self.meshes = meshes
        self.visible = [True] * len(meshes)
        for m in meshes:
            for g in m.groups:
                if 'col4' not in g:
                    n = len(g['pos'])
                    c = np.empty((n, 4), np.float32)
                    c[:, :3] = np.clip(g['col'], 0, 1)
                    c[:, 3] = g['alpha']
                    g['col4'] = c
        self.fit()

    def update_pose(self, meshes):
        """Swap in a new pose of the same model: keeps camera, textures and
        mesh visibility."""
        vis = self.visible if len(self.visible) == len(meshes) else [True] * len(meshes)
        for m in meshes:
            for g in m.groups:
                n = len(g['pos'])
                c = np.empty((n, 4), np.float32)
                c[:, :3] = np.clip(g['col'], 0, 1)
                c[:, 3] = g['alpha']
                g['col4'] = c
        self.meshes = meshes
        self.visible = vis
        self.update()

    def refresh_textures(self):
        self.pending_delete += list(self.gl_tex.values())
        self.gl_tex = {}
        self.update()

    def bounds(self, only=None):
        bs = [m.bounds for i, m in enumerate(self.meshes)
              if m.bounds is not None and self.visible[i] and (only is None or i == only)]
        if not bs:
            return None
        return np.min([b[0] for b in bs], 0), np.max([b[1] for b in bs], 0)

    def fit(self, only=None):
        b = self.bounds(only)
        if b is None:
            self.target = np.zeros(3, np.float32); self.radius = 5.0
        else:
            self.target = ((b[0] + b[1]) / 2).astype(np.float32)
            self.radius = max(float(np.linalg.norm(b[1] - b[0])) / 2, 1e-3)
        self.dist = self.radius * 2.4
        self.update()

    # ---- GL ---------------------------------------------------------------
    def initializeGL(self):
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glTexEnvi(gl.GL_TEXTURE_ENV, gl.GL_TEXTURE_ENV_MODE, gl.GL_MODULATE)

    def _texture(self, ti):
        if ti is None or not self.textured:
            return None
        if ti.key in self.gl_tex:
            return self.gl_tex[ti.key]
        res = self.get_texture(ti.key, ti)
        tid = None
        if res is not None:
            rgba = res[0]
            tid = gl.glGenTextures(1)
            gl.glBindTexture(gl.GL_TEXTURE_2D, tid)
            filt = gl.GL_LINEAR if self.smooth else gl.GL_NEAREST
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, filt)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, filt)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_REPEAT)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_REPEAT)
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA, rgba.shape[1], rgba.shape[0], 0,
                            gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, rgba)
        self.gl_tex[ti.key] = tid
        return tid

    def paintGL(self):
        if self.pending_delete:
            ids = [t for t in self.pending_delete if t]
            if ids:
                gl.glDeleteTextures(ids)
            self.pending_delete = []
        dpr = self.devicePixelRatioF()
        w, h = max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr))
        gl.glViewport(0, 0, w, h)
        gl.glClearColor(*self.bg, 1.0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        if not self.meshes:
            return
        near = max(self.dist * 0.005, self.radius * 0.0005)
        far = self.dist + self.radius * 4
        gl.glMatrixMode(gl.GL_PROJECTION)
        gl.glLoadMatrixf(perspective(45.0, w / h, near, far))
        gl.glMatrixMode(gl.GL_MODELVIEW)
        gl.glLoadIdentity()
        gl.glTranslatef(0, 0, -self.dist)
        gl.glRotatef(-90 + self.pitch, 1, 0, 0)  # Z-up world
        gl.glRotatef(self.yaw, 0, 0, 1)
        gl.glTranslatef(*(-self.target))

        gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_LINE if self.wireframe else gl.GL_FILL)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glEnableClientState(gl.GL_VERTEX_ARRAY)
        gl.glEnableClientState(gl.GL_COLOR_ARRAY)
        gl.glEnableClientState(gl.GL_TEXTURE_COORD_ARRAY)

        opaque, trans = [], []
        for i, m in enumerate(self.meshes):
            if not self.visible[i]:
                continue
            for g in m.groups:
                t = g['tex']
                (trans if (g['alpha'] < 0.999 or (t is not None and t.translucent)) else opaque).append(g)

        gl.glEnable(gl.GL_ALPHA_TEST)
        gl.glAlphaFunc(gl.GL_GREATER, 0.5)
        gl.glDisable(gl.GL_BLEND)
        gl.glDepthMask(gl.GL_TRUE)
        for g in opaque:
            self._draw(g)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glAlphaFunc(gl.GL_GREATER, 0.02)
        gl.glDepthMask(gl.GL_FALSE)
        for g in trans:
            self._draw(g)
        gl.glDepthMask(gl.GL_TRUE)
        gl.glDisable(gl.GL_BLEND)
        gl.glDisable(gl.GL_ALPHA_TEST)
        gl.glDisableClientState(gl.GL_VERTEX_ARRAY)
        gl.glDisableClientState(gl.GL_COLOR_ARRAY)
        gl.glDisableClientState(gl.GL_TEXTURE_COORD_ARRAY)
        gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)

    def _draw(self, g):
        tid = self._texture(g['tex'])
        if tid:
            gl.glEnable(gl.GL_TEXTURE_2D)
            gl.glBindTexture(gl.GL_TEXTURE_2D, tid)
        else:
            gl.glDisable(gl.GL_TEXTURE_2D)
        gl.glVertexPointer(3, gl.GL_FLOAT, 0, g['pos'])
        gl.glColorPointer(4, gl.GL_FLOAT, 0, g['col4'])
        gl.glTexCoordPointer(2, gl.GL_FLOAT, 0, g['uv'])
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, len(g['pos']))
        gl.glDisable(gl.GL_TEXTURE_2D)

    # ---- input ------------------------------------------------------------
    def mousePressEvent(self, e):
        self.last = e.position()

    def mouseMoveEvent(self, e):
        if self.last is None:
            return
        d = e.position() - self.last
        self.last = e.position()
        if e.buttons() & Qt.LeftButton and not (e.modifiers() & Qt.ShiftModifier):
            self.yaw += d.x() * 0.4
            self.pitch = max(-89.0, min(89.0, self.pitch + d.y() * 0.4))
        elif e.buttons() & (Qt.RightButton | Qt.MiddleButton | Qt.LeftButton):
            s = self.dist * 0.0015
            yaw = math.radians(self.yaw)
            pitch = math.radians(self.pitch)
            right = np.array([math.cos(yaw), -math.sin(yaw), 0], np.float32)
            up = np.array([math.sin(yaw) * math.sin(pitch), math.cos(yaw) * math.sin(pitch),
                           math.cos(pitch)], np.float32)
            self.target += (-d.x() * right + d.y() * up) * s
        self.update()

    def mouseReleaseEvent(self, e):
        self.last = None

    def wheelEvent(self, e):
        steps = e.angleDelta().y() / 120.0
        self.dist = max(self.radius * 0.01, self.dist * (0.87 ** steps))
        self.update()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_F:
            self.fit()
        else:
            super().keyPressEvent(e)


# ==========================================================================
# Texture view
# ==========================================================================

def checker(w, h, cell=8):
    img = QImage(w, h, QImage.Format_RGB32)
    p = QPainter(img)
    p.fillRect(0, 0, w, h, QColor(90, 90, 90))
    c2 = QColor(60, 60, 60)
    for y in range(0, h, cell):
        for x in range((y // cell % 2) * cell, w, cell * 2):
            p.fillRect(x, y, cell, cell, c2)
    p.end()
    return img


class TextureView(QWidget):
    def __init__(self):
        super().__init__()
        self.img = None
        self.palette_img = None
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.info = QLabel('No texture selected')
        self.info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.info.setWordWrap(True)
        # never let the info text or the palette force the panel wider
        self.info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.zoom = QComboBox()
        self.zoom.addItems(['Fit', '1x', '2x', '4x', '8x'])
        self.zoom.setCurrentIndex(0)
        self.zoom.currentIndexChanged.connect(self.redraw)
        top.addWidget(self.info, 1)
        top.addWidget(QLabel('Zoom'))
        top.addWidget(self.zoom)
        lay.addLayout(top)
        self.pal_label = QLabel()
        self.pal_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.pal_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        lay.addWidget(self.pal_label)
        self.scroll = QScrollArea()
        self.scroll.setAlignment(Qt.AlignCenter)
        self.scroll.setStyleSheet('background:#202226')
        self.label = QLabel()
        self.label.setAlignment(Qt.AlignCenter)
        self.scroll.setWidget(self.label)
        self.scroll.setWidgetResizable(True)
        lay.addWidget(self.scroll, 1)

    def show_texture(self, rgba, info, source, note=''):
        h, w = rgba.shape[:2]
        self.img = QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()
        txt = (f'<b>{info.key}</b> &nbsp; {info.width}×{info.height} &nbsp; '
               f'{W.FMT_NAMES.get(info.fmt, info.fmt)} &nbsp; palette: {len(info.palette)} colours'
               f'{" (colour 0 transparent)" if info.color0_transparent and info.fmt in (2, 3, 4) else ""} '
               f'<span style="color:#999">({source})</span>')
        if note:
            txt += f' &nbsp; <span style="color:#e88">{note}</span>'
        self.info.setText(txt)
        pal = info.palette
        if pal:
            # swatches wrap onto rows of 32, so a 256-colour palette is 8 short rows
            sw = 12
            per_row = min(32, len(pal))
            rows = (len(pal) + per_row - 1) // per_row
            pi = QImage(sw * per_row, sw * rows, QImage.Format_RGB32)
            pi.fill(QColor(255, 255, 255))
            p = QPainter(pi)
            for i, c in enumerate(pal):
                r, g, b = W._bgr555(c)
                p.fillRect((i % per_row) * sw, (i // per_row) * sw, sw - 1, sw - 1, QColor(r, g, b))
            p.end()
            self.pal_label.setPixmap(QPixmap.fromImage(pi))
            self.pal_label.setFixedHeight(sw * rows)
        else:
            self.pal_label.clear()
        self.redraw()

    def clear(self, msg=''):
        self.img = None
        self.info.setText(msg)
        self.pal_label.clear()
        self.label.clear()

    def redraw(self):
        if self.img is None:
            return
        w, h = self.img.width(), self.img.height()
        z = self.zoom.currentText()
        if z == 'Fit':
            vw = max(64, self.scroll.viewport().width() - 20)
            vh = max(64, self.scroll.viewport().height() - 20)
            s = max(1, min(vw // w, vh // h))
        else:
            s = int(z[:-1])
        bg = checker(w * s, h * s, 8)
        p = QPainter(bg)
        p.drawImage(0, 0, self.img.scaled(w * s, h * s, Qt.IgnoreAspectRatio, Qt.FastTransformation))
        p.end()
        self.label.setPixmap(QPixmap.fromImage(bg))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.zoom.currentText() == 'Fit':
            self.redraw()


# ==========================================================================
# Main window
# ==========================================================================

class StayOpenMenu(QMenu):
    """A menu whose tick-box items toggle without closing the menu, so several
    can be changed in one go."""

    def _toggle(self, act):
        if act is not None and act.isCheckable() and act.isEnabled():
            act.trigger()
            return True
        return False

    def mouseReleaseEvent(self, e):
        if self._toggle(self.actionAt(e.position().toPoint())):
            return
        super().mouseReleaseEvent(e)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space) and self._toggle(self.activeAction()):
            return
        super().keyPressEvent(e)


class Main(QMainWindow):
    def __init__(self, folder=None):
        super().__init__()
        self.setWindowTitle(APP)
        self.resize(1400, 860)
        self.settings = QSettings('wfc-ds-tools', 'viewer')
        self.data_dir = None
        self.textures = {}       # key(lower basename) -> path
        self.tex_infos = {}      # key -> TexInfo
        self.tex_src = {}        # key -> filename that supplied the palette
        self.tex_cache = {}      # key -> (rgba, info)
        self.indexer = None
        self.nomesh = set()            # lower-case names of .model/.gcb files without meshes
        self.current_path = None
        self.current_meshes = []

        # left: file tree
        left = QWidget()
        ll = QVBoxLayout(left); ll.setContentsMargins(4, 4, 4, 4)
        self.filter = QLineEdit(); self.filter.setPlaceholderText('Search')
        self.filter.textChanged.connect(self.apply_filter)
        self.tree = QTreeWidget(); self.tree.setHeaderHidden(True)
        self.tree.currentItemChanged.connect(self.on_select)
        ll.addWidget(self.filter); ll.addWidget(self.tree)

        # centre: tabs
        self.view = ModelView(self.get_texture)
        self.view3d = QStackedWidget()
        self.empty3d = QLabel('Open a game folder, then pick a model or level.')
        self.empty3d.setAlignment(Qt.AlignCenter)
        self.strings = QPlainTextEdit(); self.strings.setReadOnly(True)
        self.view3d.addWidget(self.empty3d)
        self.view3d.addWidget(self.view)
        self.view3d.addWidget(self.strings)
        self.texview = TextureView()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.view3d, '3D view')
        self.tabs.addTab(self.texview, 'Texture')

        # right: contents of current file
        right = QWidget()
        rl = QVBoxLayout(right); rl.setContentsMargins(4, 4, 4, 4)
        self.contents = QTreeWidget(); self.contents.setHeaderLabels(['In this file', 'Info'])
        self.contents.setColumnWidth(0, 165)
        self.contents.itemChanged.connect(self.on_mesh_toggle)
        self.contents.itemDoubleClicked.connect(self.on_contents_dbl)
        self.contents.currentItemChanged.connect(self.on_contents_select)
        btns = QHBoxLayout()
        b_all = QPushButton('All'); b_none = QPushButton('None')
        b_all.clicked.connect(lambda: self.set_all_meshes(True))
        b_none.clicked.connect(lambda: self.set_all_meshes(False))
        btns.addWidget(QLabel('Meshes:')); btns.addWidget(b_all); btns.addWidget(b_none); btns.addStretch()
        rl.addLayout(btns)
        rl.addWidget(self.contents, 1)
        rl.addWidget(self._build_anim_panel(), 2)

        split = QSplitter()
        split.addWidget(left); split.addWidget(self.tabs); split.addWidget(right)
        split.setSizes([300, 820, 280])
        split.setStretchFactor(1, 1)

        self.setCentralWidget(split)

        # menus
        m = self.menuBar().addMenu('&File')
        a = QAction('Open Game Folder', self); a.setShortcut(QKeySequence.Open)
        a.triggered.connect(self.choose_folder); m.addAction(a)
        vm = StayOpenMenu('&View', self)
        self.menuBar().addMenu(vm)
        self.act_tex = vm.addAction('Textures')
        self.act_wire = vm.addAction('Wireframe')
        self.act_smooth = vm.addAction('Smooth Filtering')
        for a in (self.act_tex, self.act_wire, self.act_smooth):
            a.setCheckable(True)
            a.toggled.connect(self.on_opts)
        self.act_tex.setChecked(True)

        self.status = QLabel()
        self.statusBar().addWidget(self.status, 1)
        self.progress = QProgressBar(); self.progress.setFixedWidth(240); self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)

        self.status.setText('File ▸ Open Game Folder (the extracted ROM folder containing "data")')
        # A folder given on the command line (e.g. dragged onto the .bat) opens directly;
        # otherwise ask for the game folder every launch. The last folder is only used as
        # the dialog's starting location, never reopened automatically.
        if not (folder and os.path.isdir(folder) and find_data_dir(folder) and self.open_folder(folder)):
            QTimer.singleShot(0, self.choose_folder)

    # ---- folder ------------------------------------------------------------
    def choose_folder(self):
        start = self.settings.value('folder', '') or ''
        while True:
            f = QFileDialog.getExistingDirectory(
                self, 'Select the extracted Transformers WFC game folder (the one containing "data")', start)
            if not f:
                return False
            if find_data_dir(f):
                return self.open_folder(f)
            start = f
            again = QMessageBox.question(
                self, APP,
                f'No .model, .gcb or .texture files were found in\n{f}\nor its "data" folder.\n\n'
                'Choose a different folder?',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if again != QMessageBox.Yes:
                return False

    def open_folder(self, folder):
        d = find_data_dir(folder)
        if not d:
            QMessageBox.warning(self, APP, f'No .model/.gcb/.texture files found in\n{folder}\nor its "data" folder.')
            return False
        self.settings.setValue('folder', folder)
        self.data_dir = d
        self.setWindowTitle(f'{APP} — {folder}')
        self.tex_cache.clear()
        self.textures.clear()
        cached = self._load_cache()          # also fills self.nomesh when valid
        cats = {}
        files = sorted(os.listdir(d), key=str.lower)
        for f in files:
            c = categorize(f)
            if not c or f.lower() in self.nomesh:
                continue
            if f.lower().endswith('.texture'):
                self.textures[f.lower()] = os.path.join(d, f)
            cats.setdefault(c[0], []).append((c[1], c[2], f))
        self.tree.clear()
        order = CATEGORY_ORDER + sorted(c for c in cats if c not in CATEGORY_ORDER)
        for cat in order:
            if cat not in cats:
                continue
            top = QTreeWidgetItem([f'{cat}  ({len(cats[cat])})'])
            top.setData(0, Qt.UserRole + 1, cat)
            self.tree.addTopLevelItem(top)
            subs = {}
            sub_order = SUBGROUP_ORDER.get(cat, [])
            for sub in sub_order + sorted({x[0] for x in cats[cat] if x[0] and x[0] not in sub_order}):
                if any(x[0] == sub for x in cats[cat]):
                    subs[sub] = QTreeWidgetItem(top, [sub])
            # items: alphabetical by the name shown
            for sub, disp, f in sorted(cats[cat], key=lambda x: (x[1].lower(), x[2].lower())):
                parent = subs[sub] if sub else top
                it = QTreeWidgetItem(parent, [disp])
                path = os.path.join(d, f)
                it.setData(0, Qt.UserRole, path)
                it.setToolTip(0, f'{f}\n{os.path.getsize(path):,} bytes')
            # every group starts collapsed
        n = sum(len(v) for v in cats.values())
        self.status.setText(f'{n} files in {d}')
        if cached:
            self.status.setText(self.status.text() + f' · {len(self.tex_infos)} texture palettes (cached)')
        else:
            self.start_indexer()
        return True

    def _load_cache(self):
        """Use the saved palette / mesh index if it matches this folder."""
        self.nomesh = set()
        paths = [os.path.join(self.data_dir, f) for f in os.listdir(self.data_dir)
                 if f.lower().endswith(('.model', '.gcb'))]
        try:
            with open(self._cache_path()) as fh:
                j = json.load(fh)
            if j.get('sig') != self._signature(paths) or 'nomesh' not in j:
                return False
            self.tex_infos = {k: W.TexInfo.from_json(v[:4]) for k, v in j['tex'].items()}
            self.tex_src = {k: v[4] if len(v) > 4 else v[3] for k, v in j['tex'].items()}
            self.nomesh = set(j['nomesh'])
            return True
        except Exception:
            return False

    def prune_tree(self):
        """Remove files without mesh data from the list and update the counts."""
        def walk(item):
            for i in reversed(range(item.childCount())):
                c = item.child(i)
                path = c.data(0, Qt.UserRole)
                if path:
                    if os.path.basename(path).lower() in self.nomesh:
                        item.removeChild(c)
                else:
                    walk(c)
                    if c.childCount() == 0:
                        item.removeChild(c)

        def leaves(item):
            return sum(1 if item.child(i).data(0, Qt.UserRole) else leaves(item.child(i))
                       for i in range(item.childCount()))
        for i in reversed(range(self.tree.topLevelItemCount())):
            top = self.tree.topLevelItem(i)
            walk(top)
            n = leaves(top)
            if n == 0:
                self.tree.takeTopLevelItem(i)
            else:
                top.setText(0, f'{top.data(0, Qt.UserRole + 1)}  ({n})')

    # ---- texture palette index ---------------------------------------------
    def _cache_path(self):
        base = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation) or os.path.expanduser('~')
        os.makedirs(base, exist_ok=True)
        h = hashlib.md5(os.path.abspath(self.data_dir).encode()).hexdigest()[:12]
        return os.path.join(base, f'texindex3_{h}.json')

    def _signature(self, paths):
        return [len(paths), sum(os.path.getsize(p) for p in paths)]

    def start_indexer(self, force=False):
        if self.indexer:
            self.indexer.stop(); self.indexer.wait()
            self.indexer = None
        paths = [os.path.join(self.data_dir, f) for f in os.listdir(self.data_dir)
                 if f.lower().endswith(('.model', '.gcb'))]
        sig = self._signature(paths)
        self._sig = sig
        self.progress.setRange(0, len(paths)); self.progress.setValue(0); self.progress.show()
        self.progress.setFormat('Indexing palettes %v/%m')
        self.indexer = TexIndexer(paths)
        self.indexer.progress.connect(lambda i, n: self.progress.setValue(i))
        self.indexer.done.connect(self.on_index_done)
        self.indexer.start()

    def on_index_done(self, infos, src, nomesh):
        # keep anything already learned from opened files
        for k, v in infos.items():
            self.tex_infos[k] = v
            self.tex_src[k] = src[k]
        self.nomesh = set(nomesh)
        self.prune_tree()
        self.progress.hide()
        try:
            with open(self._cache_path(), 'w') as fh:
                json.dump({'sig': self._sig, 'nomesh': sorted(self.nomesh),
                           'tex': {k: v.to_json() + [self.tex_src.get(k, '')] for k, v in self.tex_infos.items()}},
                          fh)
        except Exception:
            pass
        self.tex_cache = {k: v for k, v in self.tex_cache.items() if v[2] != 'guessed'}
        self.statusBar().showMessage(f'Palette index ready: {len(self.tex_infos)} textures', 5000)
        it = self.tree.currentItem()
        if it and (it.data(0, Qt.UserRole) or '').lower().endswith('.texture'):
            self.on_select(it, None)
        self.view.refresh_textures()

    def get_texture(self, key, info=None):
        """-> (rgba, TexInfo, source) or None if the file is missing."""
        if key in self.tex_cache:
            return self.tex_cache[key]
        path = self.textures.get(key)
        if not path:
            return None
        raw = open(path, 'rb').read()
        if info is None:
            info = self.tex_infos.get(key)
        source = self.tex_src.get(key, 'this file') if info else 'guessed'
        if info is None:
            info = W.guess_texinfo(key, len(raw))
        rgba, note = W.decode_texture(raw, info)
        res = (rgba, info, source, note)
        self.tex_cache[key] = res
        return res

    # ---- selection ---------------------------------------------------------
    def apply_filter(self, text):
        t = text.lower().strip()

        def walk(item):
            path = item.data(0, Qt.UserRole)
            if path:
                ok = not t or t in item.text(0).lower() or t in os.path.basename(path).lower()
                item.setHidden(not ok)
                return ok
            any_ok = False
            for i in range(item.childCount()):
                any_ok |= walk(item.child(i))
            item.setHidden(not any_ok)
            if t and any_ok:
                item.setExpanded(True)
            return any_ok
        for i in range(self.tree.topLevelItemCount()):
            walk(self.tree.topLevelItem(i))

    def on_select(self, item, _prev):
        if item is None:
            return
        path = item.data(0, Qt.UserRole)
        if not path:
            return
        if path.lower().endswith('.texture'):
            self.show_texture_key(os.path.basename(path).lower())
            self.tabs.setCurrentWidget(self.texview)
            return
        if path.lower().endswith('.sac'):
            self.open_sac(path)
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            t0 = time.time()
            data = W.load_file(path)
            meshes = W.load_meshes(data)
            for ti in W.find_texinfos(W.Blob(data)):
                if ti.key not in self.tex_infos:
                    self.tex_infos[ti.key] = ti
                    self.tex_src[ti.key] = os.path.basename(path)
            dt = time.time() - t0
        except Exception as e:
            QApplication.restoreOverrideCursor()
            self.status.setText(f'{os.path.basename(path)}: failed to load ({e})')
            return
        QApplication.restoreOverrideCursor()
        self.current_path = path
        self.current_meshes = meshes
        self.populate_contents(meshes)
        self._setup_anims(path, data)
        if meshes:
            self.view.set_meshes(meshes)
            self.view3d.setCurrentWidget(self.view)
            tris = sum(m.tri_count for m in meshes)
            texkeys = {g['tex'].key for m in meshes for g in m.groups if g['tex']}
            missing = [k for k in texkeys if k not in self.textures]
            msg = (f'{os.path.basename(path)} · {len(meshes)} mesh{"es" if len(meshes) != 1 else ""} · '
                   f'{tris:,} triangles · {len(texkeys)} textures')
            if missing:
                msg += f' ({len(missing)} missing)'
            self.status.setText(msg + f' · {len(data):,} bytes unpacked · {dt * 1000:.0f} ms')
        else:
            self.view.set_meshes([])
            strs = W.list_strings(data)
            self.strings.setPlainText(
                f'{os.path.basename(path)} contains no meshes ({len(data):,} bytes unpacked).\n'
                f'It is probably logic/UI/placement data. Strings found:\n\n' + '\n'.join(strs))
            self.view3d.setCurrentWidget(self.strings)
            self.status.setText(f'{os.path.basename(path)} · no meshes')
        self.tabs.setCurrentIndex(0)

    def populate_contents(self, meshes):
        self.contents.blockSignals(True)
        self.contents.clear()
        mtop = QTreeWidgetItem([f'Meshes ({len(meshes)})'])
        self.contents.addTopLevelItem(mtop)
        for i, m in enumerate(meshes):
            it = QTreeWidgetItem(mtop, [m.name, f'{m.tri_count} tris'])
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(0, Qt.Checked)
            it.setData(0, Qt.UserRole, ('mesh', i))
        mtop.setExpanded(len(meshes) <= 40)
        texkeys = []
        for m in meshes:
            for g in m.groups:
                if g['tex'] and g['tex'].key not in texkeys:
                    texkeys.append(g['tex'].key)
        ttop = QTreeWidgetItem([f'Textures ({len(texkeys)})'])
        self.contents.addTopLevelItem(ttop)
        for k in sorted(texkeys):
            ti = next(g['tex'] for m in meshes for g in m.groups if g['tex'] and g['tex'].key == k)
            it = QTreeWidgetItem(ttop, [k.replace('.tga.texture', ''),
                                        f'{ti.width}×{ti.height}' + ('' if k in self.textures else ' (missing)')])
            it.setData(0, Qt.UserRole, ('tex', k))
            if k not in self.textures:
                it.setForeground(0, QBrush(QColor('#c66')))
        ttop.setExpanded(True)
        self.contents.blockSignals(False)

    # ---- animations ---------------------------------------------------------
    def _build_anim_panel(self):
        self.rigs = {}                 # rig path -> WA.Rig
        self.anim_model = None         # WA.AnimatedModel of the current file
        self.anim_clips = []           # WA.Clip list for the current file
        self.anim = None               # selected WA.Clip
        self.anim_path = None
        self.anim_frame = 0.0
        self.anim_timer = QTimer(self, timeout=self._anim_tick)
        self.anim_timer.setInterval(15)
        self.anim_clock = QElapsedTimer()
        self.anim_clock_start = 0
        box = QGroupBox('Animations')
        lay = QVBoxLayout(box); lay.setContentsMargins(6, 6, 6, 6)
        self.anim_search = QLineEdit(); self.anim_search.setPlaceholderText('Search')
        self.anim_search.setClearButtonEnabled(True)
        self.anim_search.textChanged.connect(self._fill_anim_list)
        lay.addWidget(self.anim_search)
        self.anim_list = QListWidget()
        self.anim_list.currentItemChanged.connect(self._on_anim_select)
        lay.addWidget(self.anim_list, 1)
        row = QHBoxLayout()
        self.anim_play = QPushButton('Play')
        self.anim_play.clicked.connect(self.toggle_anim)
        self.anim_bind = QPushButton('Bind pose')
        self.anim_bind.clicked.connect(self.show_bind_pose)
        row.addWidget(self.anim_play); row.addWidget(self.anim_bind)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.anim_export = QPushButton('Export')
        self.anim_export.setToolTip('Export the model as glTF (.glb), which opens in Blender')
        self.anim_export.clicked.connect(self.export_gltf)
        # unchecked by default; never reset when another model is opened
        self.anim_export_anims = QCheckBox('Export Animations')
        self.anim_export_anims.setToolTip('Also export the skeleton and animations')
        row.addWidget(self.anim_export)
        row.addWidget(self.anim_export_anims)
        row.addStretch()
        lay.addLayout(row)
        row = QHBoxLayout()
        self.anim_slider = QSlider(Qt.Horizontal)
        self.anim_slider.setRange(0, 0)
        self.anim_slider.valueChanged.connect(self._on_anim_slider)
        self.anim_lbl = QLabel('')
        self.anim_lbl.setMinimumWidth(64)
        self.anim_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(self.anim_slider, 1); row.addWidget(self.anim_lbl)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.anim_loop = QCheckBox('Loop'); self.anim_loop.setChecked(True)
        row.addWidget(self.anim_loop)
        row.addStretch()
        row.addWidget(QLabel('Speed'))
        self.anim_speed = QComboBox()
        self.anim_speed.addItems(['0.25x', '0.5x', '1x', '2x'])
        self.anim_speed.setCurrentIndex(2)
        self.anim_speed.currentIndexChanged.connect(self._anim_interval)
        row.addWidget(self.anim_speed)
        lay.addLayout(row)
        self.anim_info = QLabel('')
        self.anim_info.setWordWrap(True)
        self.anim_info.setStyleSheet('color:#666')
        lay.addWidget(self.anim_info)
        self.anim_box = box
        for w in (self.tree, self.contents, self.anim_list):
            w.installEventFilter(self)
        sc = QShortcut(QKeySequence(Qt.Key_Space), self)
        sc.activated.connect(self.toggle_anim)
        self._set_anim_enabled(False, 'Select a robot, vehicle or prop to see its animations.')
        return box

    def eventFilter(self, obj, e):
        # Space plays/pauses even when a list has focus (lists use it for type-ahead)
        if e.type() == QEvent.KeyPress and e.key() == Qt.Key_Space and not e.modifiers() \
                and obj in (self.tree, self.contents, self.anim_list):
            self.toggle_anim()
            return True
        return super().eventFilter(obj, e)

    def _set_anim_enabled(self, on, msg=''):
        for w in (self.anim_search, self.anim_list, self.anim_play, self.anim_bind, self.anim_slider,
                  self.anim_loop, self.anim_speed, self.anim_export_anims):
            w.setEnabled(on)
        self.anim_info.setText(msg)

    def _setup_anims(self, path, data):
        """Called when a model/level is opened."""
        self.anim_timer.stop()
        self.anim = None
        self.anim_clips = []
        self.anim_model = None
        self.anim_path = path
        self.anim_list.clear()
        self.anim_slider.blockSignals(True); self.anim_slider.setRange(0, 0); self.anim_slider.blockSignals(False)
        self.anim_lbl.setText('')
        self.anim_play.setText('Play')
        self.anim_export.setEnabled(True)
        try:
            self.anim_model = WA.AnimatedModel(data)
            clips, desc = WA.clips_for(path, self.rigs)
        except Exception as e:
            self._set_anim_enabled(False, f'Could not read the animations ({e}).')
            return
        hashes = self.anim_model.channel_hashes
        if not clips or not hashes:
            self._set_anim_enabled(False, desc if not clips else 'No animations: this file has no animated parts.')
            return
        self.anim_clips = clips
        self._set_anim_enabled(True, f'{desc} · {len(hashes)} channels')
        self._fill_anim_list()

    def _fill_anim_list(self):
        if not self.anim_clips:
            return
        terms = self.anim_search.text().lower().split()
        cur = self.anim
        self.anim_list.blockSignals(True)
        self.anim_list.clear()
        sel = None
        for c in self.anim_clips:
            if terms and not all(t in (c.name + ' ' + c.label).lower() for t in terms):
                continue
            it = QListWidgetItem(f'{c.label}  ({c.frames})' + ('  (no motion)' if c.static else ''))
            it.setData(Qt.UserRole, c)
            it.setToolTip(f'{c.name}\n{c.frames} frames · {c.file}')
            if c.static:
                it.setForeground(QBrush(QColor('#888')))
            self.anim_list.addItem(it)
            if c is cur:
                sel = it
        if sel is not None:
            self.anim_list.setCurrentItem(sel)
        self.anim_list.blockSignals(False)

    def _nframes(self):
        return self.anim.frames if self.anim else 0

    def _on_anim_select(self, item, _prev):
        if item is None or self.anim_model is None:
            return
        c = item.data(Qt.UserRole)
        try:
            c.load()
        except Exception as e:
            self.anim_info.setText(f'Could not read {c.file}: {e}')
            return
        self.anim = c
        self.anim_slider.blockSignals(True)
        self.anim_slider.setRange(0, max(0, c.frames - 1))
        self.anim_slider.setValue(0)
        self.anim_slider.blockSignals(False)
        self._show_anim_frame(0)
        self.anim_info.setText(f'{c.name}\n{c.frames} frames · {c.frames / WA.DEFAULT_FPS:.1f} s at '
                               f'{WA.DEFAULT_FPS} fps' + (' · interpolated' if c.smooth else ''))
        self.play_anim()

    def _show_anim_frame(self, f):
        n = self._nframes()
        if not n:
            return
        f = max(0.0, min(float(f), n - 1))
        if not self.anim.smooth:
            f = float(int(f))
        self.anim_frame = f
        meshes = self.anim_model.pose(pose=self.anim.pose(f))
        self.current_meshes = meshes
        self.view.update_pose(meshes)
        i = int(f)
        self.anim_lbl.setText(f'{i + 1} / {n}')
        if self.anim_slider.value() != i:
            self.anim_slider.blockSignals(True)
            self.anim_slider.setValue(i)
            self.anim_slider.blockSignals(False)

    def _on_anim_slider(self, v):
        self._show_anim_frame(v)
        self.anim_clock.start()
        self.anim_clock_start = self.anim_frame

    def _speed(self):
        return float(self.anim_speed.currentText()[:-1])

    def _anim_interval(self):
        # restart the clock from the current frame so a speed change doesn't jump
        self.anim_clock.start()
        self.anim_clock_start = self.anim_frame

    def play_anim(self):
        n = self._nframes()
        if not n:
            return
        if self.anim_frame >= n - 1 and not self.anim_loop.isChecked():
            self._show_anim_frame(0)
        self.anim_clock.start()
        self.anim_clock_start = self.anim_frame
        self.anim_timer.start()
        self.anim_play.setText('Pause')

    def pause_anim(self):
        self.anim_timer.stop()
        self.anim_play.setText('Play')

    def toggle_anim(self):
        if isinstance(QApplication.focusWidget(), QLineEdit):
            return
        if self.anim_timer.isActive():
            self.pause_anim()
        elif self._nframes():
            self.play_anim()

    def _anim_tick(self):
        """Time-based: the frame follows the clock, so playback speed stays
        right even if drawing can't keep up (frames are skipped instead).
        Prop animations are interpolated between frames for smooth motion."""
        n = self._nframes()
        if not n:
            self.pause_anim()
            return
        f = self.anim_clock_start + self.anim_clock.elapsed() * WA.DEFAULT_FPS * self._speed() / 1000.0
        if not self.anim.smooth:
            f = float(int(f))
        if f > n - 1:
            if not self.anim_loop.isChecked() or n == 1:
                self._show_anim_frame(n - 1)
                self.pause_anim()
                return
            f = f % n if not self.anim.smooth else f % (n - 1)
        if f != self.anim_frame:
            self._show_anim_frame(f)

    def show_bind_pose(self):
        self.pause_anim()
        if self.anim_model is None:
            return
        self.anim_list.blockSignals(True)
        self.anim_list.setCurrentItem(None)
        self.anim_list.clearSelection()
        self.anim_list.blockSignals(False)
        self.anim = None
        self.anim_frame = 0
        self.anim_slider.setRange(0, 0)
        self.anim_lbl.setText('')
        meshes = self.anim_model.pose()
        self.current_meshes = meshes
        self.view.update_pose(meshes)
        self.anim_info.setText('Bind pose (as stored in the model file).')

    # ---- glTF export ----------------------------------------------------------
    def export_gltf(self):
        if not self.current_meshes or self.anim_model is None:
            QMessageBox.information(self, APP, 'Open a model, prop or level first.')
            return
        self.pause_anim()
        moving = [c for c in self.anim_clips if not c.static]
        clips = []
        if self.anim_export_anims.isChecked() and self.anim_export_anims.isEnabled() and moving:
            if self.anim is not None and not self.anim.static and len(moving) > 1:
                # an animation is selected: this one, or all of them?
                from PySide6.QtWidgets import QInputDialog
                choices = [f'This animation ({self.anim.label})', f'All {len(moving)} animations']
                pick, ok = QInputDialog.getItem(self, 'Export', 'Animations to export:', choices, 0, False)
                if not ok:
                    return
                clips = [self.anim] if pick.startswith('This') else moving
            elif self.anim is not None and not self.anim.static:
                clips = [self.anim]
            else:
                clips = moving
        stem = os.path.basename(self.current_path).rsplit('.', 1)[0]
        if len(clips) == 1:
            stem += '_' + clips[0].label
        start = os.path.join(self.settings.value('gltf_dir', '') or '', stem + '.glb')
        fn, _ = QFileDialog.getSaveFileName(self, 'Export', start, 'glTF binary (*.glb)')
        if not fn:
            return
        if not fn.lower().endswith('.glb'):
            fn += '.glb'
        self.settings.setValue('gltf_dir', os.path.dirname(fn))
        # decode textures here (the export runs in a worker thread)
        texs = {}
        for m in self.current_meshes:
            for g in m.groups:
                t = g['tex']
                if t is not None and t.key not in texs:
                    texs[t.key] = self.get_texture(t.key, self.tex_infos.get(t.key, t))
        am = self.anim_model
        name = stem
        from PySide6.QtWidgets import QProgressDialog
        total = max(1, sum(max(1, c.frames) for c in clips))
        dlg = QProgressDialog(f'Exporting {os.path.basename(fn)}…', 'Cancel', 0, total, self)
        dlg.setWindowTitle('Export')
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(300)
        state = {'done': 0, 'result': None, 'error': None, 'finished': False}

        def work():
            try:
                for c in clips:
                    c.load()
                spec = [(c.label, c.frames, c.pose) for c in clips]
                state['result'] = wfc_gltf.export_glb(
                    fn, am, spec, lambda k, t: texs.get(k), name=name,
                    progress=lambda d, n: state.__setitem__('done', d),
                    cancelled=lambda: dlg.wasCanceled())
            except InterruptedError:
                state['error'] = 'cancelled'
            except Exception as e:
                state['error'] = str(e)
            state['finished'] = True

        import threading
        threading.Thread(target=work, daemon=True).start()
        while not state['finished']:
            dlg.setValue(min(state['done'], total - 1))
            QApplication.processEvents()
            time.sleep(0.03)
        dlg.close()
        if state['error'] == 'cancelled':
            try:
                os.remove(fn)
            except OSError:
                pass
            self.statusBar().showMessage('Export cancelled', 5000)
        elif state['error']:
            QMessageBox.warning(self, APP, f'Export failed:\n{state["error"]}')
        else:
            self.statusBar().showMessage(f'Exported {fn}: {state["result"]}', 10000)

    def on_mesh_toggle(self, item, col):
        d = item.data(0, Qt.UserRole)
        if d and d[0] == 'mesh':
            self.view.visible[d[1]] = item.checkState(0) == Qt.Checked
            self.view.update()

    def set_all_meshes(self, on):
        top = self.contents.topLevelItem(0)
        if not top:
            return
        self.contents.blockSignals(True)
        for i in range(top.childCount()):
            top.child(i).setCheckState(0, Qt.Checked if on else Qt.Unchecked)
        self.contents.blockSignals(False)
        self.view.visible = [on] * len(self.view.meshes)
        self.view.update()

    def on_contents_dbl(self, item, col):
        d = item.data(0, Qt.UserRole)
        if d and d[0] == 'mesh':
            self.tabs.setCurrentIndex(0)
            self.view.fit(only=d[1])

    def on_contents_select(self, item, _prev):
        if item is None:
            return
        d = item.data(0, Qt.UserRole)
        if d and d[0] == 'frame':
            self.show_frame(d[1])
            return
        if d and d[0] == 'tex':
            self.show_texture_key(d[1])
            self.tabs.setCurrentWidget(self.texview)

    # ---- 2D sprites (.SAC) -------------------------------------------------
    def open_sac(self, path):
        name = os.path.basename(path)
        err = 'unknown layout'
        try:
            frames = W.parse_sac(W.load_file(path))
        except Exception as e:
            frames = []
            err = str(e)
        self.sac_frames = frames
        self.sac_name = name
        self.contents.blockSignals(True)
        self.contents.clear()
        top = QTreeWidgetItem([f'Frames ({len(frames)})'])
        self.contents.addTopLevelItem(top)
        for i, f in enumerate(frames):
            label = f'Frame {i}' + (f"  #{f['name_hash']:08x}" if f.get('name_hash') is not None else '')
            it = QTreeWidgetItem(top, [label, f"{f['w']}×{f['h']} @ ({f['x']}, {f['y']})"])
            it.setData(0, Qt.UserRole, ('frame', i))
        top.setExpanded(True)
        self.contents.blockSignals(False)
        self.tabs.setCurrentWidget(self.texview)
        if frames:
            self.show_frame(0)
            self.status.setText(f'{name} · {len(frames)} sprite frame{"s" if len(frames) != 1 else ""}')
        else:
            self.texview.clear(f'<b>{name}</b> — no sprite frames decoded ({err})')
            self.status.setText(f'{name} · could not decode')

    def show_frame(self, i):
        f = self.sac_frames[i]
        pal = f['palette'][:16] if f['bpp'] == 4 else f['palette']
        info = W.TexInfo(f"{self.sac_name}  frame {i}", 3 if f['bpp'] == 4 else 4, pal, True)
        info.key = f"{self.sac_name}  frame {i}"
        info.width, info.height = f['w'], f['h']
        self.texview.show_texture(f['rgba'], info,
                                  f"sprite, anchor ({f['x']}, {f['y']}), data at {f['offset']:#x}")
        self.current_texture = (f"{self.sac_name.rsplit('.', 1)[0]}_{i}", f['rgba'])

    def show_texture_key(self, key):
        info = None
        for m in self.current_meshes:
            for g in m.groups:
                if g['tex'] and g['tex'].key == key:
                    info = g['tex']
        res = self.get_texture(key, None if info is None else self.tex_infos.get(key, info))
        if res is None:
            self.texview.clear(f'<b>{key}</b> — file not found in the data folder')
            return
        rgba, info, source, note = res
        if source == 'guessed':
            note = (note + ' ' if note else '') + ('palette not found yet (still indexing)' if self.indexer and
                                                   self.indexer.isRunning() else
                                                   'no model references this texture; showing 4bpp greyscale guess')
        self.texview.show_texture(rgba, info, f'palette from {source}' if source != 'guessed' else 'guessed', note)
        self.current_texture = (key, rgba)

    def on_opts(self):
        v = self.view
        v.textured = self.act_tex.isChecked()
        v.wireframe = self.act_wire.isChecked()
        smooth = self.act_smooth.isChecked()
        if smooth != v.smooth:
            v.smooth = smooth
            v.refresh_textures()
        v.update()

    # ---- export ------------------------------------------------------------
    def export_png(self):
        cur = getattr(self, 'current_texture', None)
        if not cur:
            QMessageBox.information(self, APP, 'Select a texture first.')
            return
        key, rgba = cur
        fn, _ = QFileDialog.getSaveFileName(self, 'Export PNG', key.replace('.tga.texture', '').replace('.png.texture', '') + '.png' if key.endswith('.texture') else key + '.png', 'PNG (*.png)')
        if fn:
            h, w = rgba.shape[:2]
            QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888).save(fn)

    def export_obj(self):
        if not self.current_meshes:
            QMessageBox.information(self, APP, 'Open a model or level first.')
            return
        stem = os.path.basename(self.current_path).rsplit('.', 1)[0]
        fn, _ = QFileDialog.getSaveFileName(self, 'Export OBJ', stem + '.obj', 'Wavefront OBJ (*.obj)')
        if not fn:
            return
        export_obj(fn, [m for i, m in enumerate(self.current_meshes) if self.view.visible[i]], self.get_texture)
        self.statusBar().showMessage(f'Exported {fn}', 6000)

    def closeEvent(self, e):
        if self.indexer:
            self.indexer.stop(); self.indexer.wait()
        super().closeEvent(e)


def export_obj(fn, meshes, get_texture):
    """OBJ + MTL + PNG textures. Converts the game's Z-up to OBJ's Y-up."""
    folder = os.path.dirname(fn)
    stem = os.path.splitext(os.path.basename(fn))[0]
    mtl_name = stem + '.mtl'
    mats = {}
    lines = [f'# Exported by {APP}', f'mtllib {mtl_name}']
    vi = 1
    for m in meshes:
        lines.append(f'o {m.name}')
        for g in m.groups:
            t = g['tex']
            mat = (t.key.replace('.tga.texture', '').replace('.png.texture', '') if t else 'untextured')
            if g['alpha'] < 0.999:
                mat += f'_a{int(g["alpha"] * 100)}'
            mats[mat] = (t, g['alpha'])
            lines.append(f'usemtl {mat}')
            for (x, y, z), (r, gg, b) in zip(g['pos'].tolist(), np.clip(g['col'], 0, 1).tolist()):
                lines.append(f'v {x:.5f} {z:.5f} {-y:.5f} {r:.3f} {gg:.3f} {b:.3f}')
            for s, tt in g['uv'].tolist():
                lines.append(f'vt {s:.5f} {1 - tt:.5f}')
            n = len(g['pos'])
            for k in range(0, n, 3):
                a = vi + k
                lines.append(f'f {a}/{a} {a + 1}/{a + 1} {a + 2}/{a + 2}')
            vi += n
    with open(fn, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    ml = []
    for mat, (t, alpha) in mats.items():
        ml += [f'newmtl {mat}', 'Kd 1 1 1', f'd {alpha:.3f}']
        if t:
            res = get_texture(t.key, t)
            if res is not None:
                png = t.key.replace('.tga.texture', '').replace('.png.texture', '') + '.png'
                rgba = res[0]
                h, w = rgba.shape[:2]
                QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888).save(os.path.join(folder, png))
                ml += [f'map_Kd {png}', f'map_d {png}']
        ml.append('')
    with open(os.path.join(folder, mtl_name), 'w') as fh:
        fh.write('\n'.join(ml))


def main():
    fmt = QSurfaceFormat()
    fmt.setVersion(2, 1)
    fmt.setProfile(QSurfaceFormat.NoProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QApplication(sys.argv)
    app.setApplicationName('WFC DS Viewer')
    apply_light_theme(app)
    w = Main(sys.argv[1] if len(sys.argv) > 1 else None)
    w.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
