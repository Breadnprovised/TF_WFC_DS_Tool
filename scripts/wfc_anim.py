"""
Transformers: War for Cybertron (DS) - skeletal animation.

Rigs (rig01.gcb .. rig04.gcb, same 'L'/'0'/'E' container as everything else)
hold the animation index:

  Animation record (0x99925F86):
    +0x04 u32 first frame   +0x08 u32 last frame   (a range on the source
                                                     timeline; count = last-first+1)
    +0x0C -> name           +0x10 u32 name hash
    +0x14 -> channel layout +0x18 u32 frame size in bytes
    +0x1C -> file name object (+0x08 -> ".\\rig01.<name>.uanimation")

  Channel layout: array of 0x90D4086F entries
    +0x04 u32 channel name hash (same hash the model uses)
    +0x08 u32 type: 0x101 rotation, 0x302 translation, 0x300 scale
    +0x0C u32 size in bytes, +0x10 u32 offset inside a frame

.uanimation files have no header: frame_count x frame_size bytes. Per channel:
  rotation     4 x s16 quaternion (x, y, z, w), 1.0 = 4096
  translation  3 x s32, 1.0 = 4096
  scale        3 x s32, 1.0 = 4096

Model channels (mesh header +0x48 -> array of 0xCB2D29EA):
    +0x04 -> name ("Bip01_L_Thigh-rot")  +0x08 -> {u32 n, u32 offsets[n]}
    +0x0C u32 name hash   +0x10 u32 type (1 rot, 2 trans, 0 scale)
  The offsets are parameters in the mesh's display list (relative to its
  start) that the game overwrites every frame: MTX_MULT_3x3 for rotations
  (the quaternion's matrix, transposed - row-vector convention), MTX_TRANS
  for translations and MTX_SCALE for scales. Playing an animation is just
  patching those values and running the display list again.

Prop / vehicle animations (<prefix>.<name>.animation, e.g. RoadSign.opening):
  Header (0x987A053E): +0x04 first frame, +0x08 last frame (keys can run past it),
    +0x0C -> name, +0x10 name hash, +0x14 -> array of tracks.
  Track (0xEB3C8208 = u8 key frames, 0x8A36614F = u16 key frames):
    +0x04 channel name hash, +0x08 type, +0x0C bytes per key,
    +0x10 -> {u32 byte count, values}, +0x14 -> {u32 key count, frame numbers}
  Track type bytes: [0] channel kind (0 scale, 1 rotation, 2 translation, 3 alpha,
    4 texture translation, 10 texture scale), [1] layout (1 quaternion 4 x s16,
    3 full vector 3 x s32, 2 one s32 component, 0 one u8), [2] byte offset of
    that component (0/4/8 = x/y/z). Values between keys are interpolated.
  Model channel kinds 3/4/10 patch POLYGON_ATTR alpha and the texture matrix
  (MTX_TRANS / MTX_SCALE issued in MTX_MODE 3).
"""
import os
import struct
from array import array

import numpy as np

import wfc_formats as W

T_ANIM = 0x99925F86
T_LAYOUT = 0x90D4086F
T_CHANNEL = 0xCB2D29EA

ROT, TRANS, SCALE = 0x101, 0x302, 0x300
DEFAULT_FPS = 30


class Animation:
    __slots__ = ('name', 'first', 'last', 'frame_size', 'file', 'layout', 'path')

    @property
    def frames(self):
        return self.last - self.first + 1


class Rig:
    """Animation index of one rig (rig01.gcb ...)."""

    def __init__(self, path):
        self.path = path
        self.name = os.path.basename(path).rsplit('.', 1)[0]
        data = W.load_file(path)
        b = W.Blob(data)
        u = b.u32
        folder = os.path.dirname(path)
        files = {f.lower(): f for f in os.listdir(folder)}
        self.anims = []
        layouts = {}
        for o in b.find_type(T_ANIM):
            name = b.cstr(u(o + 0x0C))
            lay = u(o + 0x14)
            fsize = u(o + 0x18)
            fobj = u(o + 0x1C)
            fname = b.cstr(u(fobj + 8)) if fobj is not None else None
            if not name or lay is None or not fsize or not fname:
                continue
            if lay not in layouts:
                layouts[lay] = self._layout(b, lay)
            a = Animation()
            a.name = name
            a.first, a.last = u(o + 4), u(o + 8)
            a.frame_size = fsize
            a.file = fname.replace('\\', '/').split('/')[-1]
            real = files.get(a.file.lower())
            a.path = os.path.join(folder, real) if real else None
            a.layout = layouts[lay]
            self.anims.append(a)
        self.anims.sort(key=lambda a: a.name.lower())

    @staticmethod
    def _layout(b, ptr):
        u = b.u32
        n = (u(ptr) or 0) & 0x7FFFFFFF
        out = {}
        for k in range(n):
            o = u(ptr + 4 + 4 * k)
            if o is None or u(o) != T_LAYOUT:
                continue
            out[u(o + 4)] = (u(o + 8), u(o + 12), u(o + 16))   # type, size, offset
        return out


def rig_for_model(model_path):
    """'rig01.Megatron.model' -> path of rig01.gcb (or None)."""
    base = os.path.basename(model_path)
    prefix = base.split('.', 1)[0]
    if not prefix.lower().startswith('rig'):
        return None
    folder = os.path.dirname(model_path)
    for f in os.listdir(folder):
        if f.lower() == prefix.lower() + '.gcb':
            return os.path.join(folder, f)
    return None


def load_frames(anim):
    with open(anim.path, 'rb') as f:
        raw = f.read()
    n = min(anim.frames, len(raw) // anim.frame_size)
    return [raw[i * anim.frame_size:(i + 1) * anim.frame_size] for i in range(n)]


def quat_to_dl(qx, qy, qz, qw):
    """s16 quaternion (1.0 = 4096) -> the 9 MTX_MULT_3x3 words."""
    x, y, z, w = qx / 4096.0, qy / 4096.0, qz / 4096.0, qw / 4096.0
    n = (x * x + y * y + z * z + w * w) ** 0.5 or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    # standard column-vector matrix, written transposed (DS row vectors)
    m = (1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
         2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
         2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y))
    return [int(round(v * 4096)) & 0xFFFFFFFF for v in m]


T_PANIM = 0x987A053E
T_TRACK8 = 0xEB3C8208
T_TRACK16 = 0x8A36614F


class Pose:
    """Values to write for one frame: hash -> list of (byte offset inside the
    channel's parameters, [u32 words]) or ('alpha', value 0..31)."""

    def __init__(self):
        self.patches = {}

    def add(self, h, off, words):
        self.patches.setdefault(h, []).append((off, words))


def frame_pose(frame, layout):
    """Pose for one frame of a rig (.uanimation) animation."""
    pose = Pose()
    for h, (typ, size, foff) in layout.items():
        if typ == ROT:
            pose.add(h, 0, quat_to_dl(*struct.unpack_from('<4h', frame, foff)))
        elif typ in (TRANS, SCALE):
            pose.add(h, 0, [v & 0xFFFFFFFF for v in struct.unpack_from('<3i', frame, foff)])
    return pose


class Track:
    __slots__ = ('hash', 'type', 'kind', 'layout', 'comp', 'frames', 'values')


class PropAnimation:
    """A keyframed .animation file."""

    def __init__(self, path):
        self.path = path
        base = os.path.basename(path)
        parts = base.split('.')
        self.prefix = parts[0]
        data = W.load_file(path)
        b = W.Blob(data)
        u = b.u32
        if u(0) != T_PANIM:
            raise ValueError('not a prop animation')
        self.first, self.last = u(4) or 0, u(8) or 0
        self.name = b.cstr(u(0x0C)) or (parts[1] if len(parts) > 2 else base)
        self.tracks = []
        arr = u(0x14)
        n = (u(arr) or 0) & 0x7FFFFFFF if arr else 0
        for i in range(min(n, 1024)):
            o = u(arr + 4 + 4 * i)
            kind_hash = u(o) if o is not None else None
            if kind_hash not in (T_TRACK8, T_TRACK16):
                continue
            t = Track()
            t.hash, t.type, size = u(o + 4), u(o + 8), u(o + 12)
            vp, fp = u(o + 16), u(o + 20)
            if vp is None or fp is None or not size:
                continue
            nk = u(fp) or 0
            if kind_hash == T_TRACK8:
                t.frames = list(data[fp + 4:fp + 4 + nk])
            else:
                t.frames = list(struct.unpack_from(f'<{nk}H', data, fp + 4))
            t.kind, t.layout, t.comp = t.type & 0xFF, (t.type >> 8) & 0xFF, (t.type >> 16) & 0xFF
            vals = []
            for k in range(nk):
                q = vp + 4 + k * size
                if t.layout == 1:
                    vals.append(struct.unpack_from('<4h', data, q))
                elif t.layout == 3:
                    vals.append(struct.unpack_from('<3i', data, q))
                elif t.layout == 2:
                    vals.append(struct.unpack_from('<i', data, q))
                else:
                    vals.append((data[q],))
            t.values = vals
            if nk:
                self.tracks.append(t)
        last_key = max((max(t.frames) for t in self.tracks), default=0)
        self.end = max(self.last, last_key, self.first)

    @property
    def frames(self):
        return self.end - self.first + 1

    def pose(self, f):
        """Pose at (fractional) frame f, counted from the start of the file's timeline."""
        pose = Pose()
        for t in self.tracks:
            fr = t.frames
            if f <= fr[0] or len(fr) == 1:
                a = b_ = 0
                w = 0.0
            elif f >= fr[-1]:
                a = b_ = len(fr) - 1
                w = 0.0
            else:
                b_ = next(k for k in range(1, len(fr)) if fr[k] >= f)
                a = b_ - 1
                span = fr[b_] - fr[a]
                w = (f - fr[a]) / span if span else 1.0
            va, vb = t.values[a], t.values[b_]
            if t.layout == 1:
                if sum(x * y for x, y in zip(va, vb)) < 0:
                    vb = tuple(-x for x in vb)
                q = [x + (y - x) * w for x, y in zip(va, vb)]
                pose.add(t.hash, 0, quat_to_dl(*q))
            elif t.layout == 0:
                pose.patches.setdefault(t.hash, []).append(('alpha', int(round(va[0] + (vb[0] - va[0]) * w))))
            else:
                words = [int(round(x + (y - x) * w)) & 0xFFFFFFFF for x, y in zip(va, vb)]
                pose.add(t.hash, t.comp if t.layout == 2 else 0, words)
        return pose


def prop_animations(model_path):
    """All <prefix>.<name>.animation files for a .gcb/.model (sorted by name)."""
    base = os.path.basename(model_path)
    prefix = base.split('.', 1)[0].lower()
    folder = os.path.dirname(model_path)
    out = []
    for f in sorted(os.listdir(folder), key=str.lower):
        fl = f.lower()
        if fl.endswith('.animation') and fl.split('.', 1)[0] == prefix:
            out.append(os.path.join(folder, f))
    return out


class AnimatedModel:
    """A model/prop file whose meshes can be posed through their channels."""

    def __init__(self, data):
        if len(data) % 4:
            data = data + b'\0' * (4 - len(data) % 4)
        self.data = data
        self.blob = W.Blob(data)
        b = self.blob
        u = b.u32
        self.meshes = []   # (name, dl_start, dl_end, section_tex, channels)
        for off, name, s, e, bind_ptr in W.find_meshes(b):
            sect = W._parse_bindings(b, bind_ptr)
            chans = []
            arr = u(off + 0x48)
            n = (u(arr) or 0) & 0x7FFFFFFF if arr is not None else 0
            for i in range(n if n < 4096 else 0):
                o = u(arr + 4 + 4 * i)
                if o is None or u(o) != T_CHANNEL:
                    continue
                pl = u(o + 8)
                cnt = u(pl) if pl is not None else 0
                offs = [s + u(pl + 4 + 4 * k) for k in range(cnt or 0) if u(pl + 4 + 4 * k) is not None]
                chans.append((b.cstr(u(o + 4)) or '', u(o + 0x0C), u(o + 0x10), offs))
            self.meshes.append((name, s, e, sect, chans))

    @property
    def channel_names(self):
        return [c[0] for m in self.meshes for c in m[4]]

    @property
    def channel_hashes(self):
        return {c[1] for m in self.meshes for c in m[4]}

    def _patched_blob(self, pose):
        if pose is None or not pose.patches:
            return self.blob
        words = array(self.blob.words.typecode, self.blob.words)
        nwords = len(words)
        for _, s, e, _, chans in self.meshes:
            for _, h, _, offs in chans:
                plist = pose.patches.get(h)
                if not plist:
                    continue
                for o in offs:
                    for off, vals in plist:
                        if off == 'alpha':
                            i = o >> 2
                            if i < nwords:
                                words[i] = (words[i] & ~(31 << 16) & 0xFFFFFFFF) | ((max(0, min(31, vals)) & 31) << 16)
                            continue
                        i = (o + off) >> 2
                        if i + len(vals) <= nwords:
                            words[i:i + len(vals)] = array(words.typecode, vals)
        b = W.Blob.__new__(W.Blob)
        b.data = words.tobytes()
        b.words = words
        b.n = len(b.data)
        return b

    def trace(self, pose=None):
        """Matrix nodes only (no geometry) for a Pose: {mesh index: trace}."""
        b = self._patched_blob(pose)
        out = {}
        for mi, (name, s, e, sect, _) in enumerate(self.meshes):
            tr = {}
            W.run_display_list(b, s, e, sect, tr, geometry=False)
            out[mi] = tr
        return out

    def pose(self, frame=None, layout=None, pose=None, trace=None):
        """Meshes (wfc_formats.Mesh) for a rig frame (bytes + layout), a Pose,
        or the bind pose. `trace` (dict) collects matrix nodes per mesh."""
        if frame is not None:
            pose = frame_pose(frame, layout)
        b = self._patched_blob(pose)
        out = []
        for mi, (name, s, e, sect, _) in enumerate(self.meshes):
            tr = {} if trace is not None else None
            groups = W._merge_groups(W.run_display_list(b, s, e, sect, tr))
            if trace is not None:
                trace[mi] = tr
            if groups:
                m = W.Mesh(name, groups)
                m.index = mi
                out.append(m)
        return out


# --------------------------------------------------------------------------
# Clips: one interface for rig (.uanimation) and prop (.animation) animations
# --------------------------------------------------------------------------

class Clip:
    """name, label, frames, smooth (fractional frames allowed), pose(f) -> Pose."""
    smooth = False

    def load(self):
        pass


class RigClip(Clip):
    def __init__(self, anim, rig_name):
        self.anim = anim
        self.name = anim.name
        n = anim.name
        for pre in (rig_name + '_', rig_name.capitalize() + '_'):
            if n.startswith(pre):
                n = n[len(pre):]
        self.label = n[:-5] if n.endswith('_anim') else n
        self.frames = anim.frames
        self.file = anim.file
        self._frames = None
        self.static = False

    def load(self):
        if self._frames is None:
            self._frames = load_frames(self.anim)
            self.frames = len(self._frames)

    def pose(self, f):
        self.load()
        i = max(0, min(int(f), len(self._frames) - 1))
        return frame_pose(self._frames[i], self.anim.layout)


class PropClip(Clip):
    smooth = True

    def __init__(self, path):
        self.pa = PropAnimation(path)
        self.name = self.pa.name
        parts = os.path.basename(path).split('.')
        self.label = '.'.join(parts[1:-1]) if len(parts) > 2 else self.pa.name
        self.frames = self.pa.frames
        self.file = os.path.basename(path)
        self.static = not self.pa.tracks

    def pose(self, f):
        return self.pa.pose(self.pa.first + f)


def clips_for(model_path, rigs=None):
    """(clips, description) for a .model/.gcb, or ([], reason)."""
    low = model_path.lower()
    rig_path = rig_for_model(model_path) if low.endswith('.model') else None
    if rig_path:
        if rigs is not None and rig_path in rigs:
            rig = rigs[rig_path]
        else:
            rig = Rig(rig_path)
            if rigs is not None:
                rigs[rig_path] = rig
        clips = [RigClip(a, rig.name) for a in rig.anims if a.path]
        return clips, f'{len(clips)} animations in {os.path.basename(rig_path)}'
    paths = prop_animations(model_path)
    clips = []
    for p in paths:
        try:
            clips.append(PropClip(p))
        except Exception:
            pass
    if clips:
        prefix = os.path.basename(model_path).split('.', 1)[0]
        return clips, f'{len(clips)} animations ({prefix}.*.animation)'
    return [], 'No animations for this file.'
