"""
File formats for Transformers: War for Cybertron (Nintendo DS).

Everything here was worked out from the game's own files:

* Container (.model / .gcb / .gcb.index / ...):
    a table of 4-byte entries  'L' + u24 offset  (one per LZ10 chunk),
    terminated by              'E' + u24 file size.
  Each chunk is Nintendo LZ10 (0x10 + u24 size); the payload is the
  concatenation of the decompressed chunks.

* Payload: a serialized object graph. Objects begin with a 32-bit type hash,
  arrays are  0x80000000|count  followed by u32 offsets, and every pointer is
  an absolute offset into the decompressed payload. Strings live at the end.

* Mesh object (type 0xE5B66C3D)
    +0x04  -> name string
    +0x3C  -> { u32 size; packed NDS GX display list[size] }
    +0x40  -> texture-binding array
    +0x44  -> bone-channel array (animation patch sites; bind pose is baked in)

* Texture binding (0xB361CE36)
    +0x04  flags: bit 0 = palette colour 0 is transparent (bits 3/4 always set,
           probably repeat S/T)
    +0x08  -> { u32 n; u32 offsets[n] }  TEXIMAGE_PARAM params (relative to
              display-list start) that the engine patches with this texture
    +0x0C  -> texture info

* Texture info (0xC27B34DA)
    +0x04  format word: bits 0-2 NDS texture format,
                        bits 3-5 width  = 8 << n,
                        bits 6-8 height = 8 << n
    +0x08  -> name object (+0x08 -> ".\\foo.tga.texture")
    +0x0C  -> { u32 n; u16 bgr555[n] } palette

* .texture files: raw NDS texel data, no header.
"""
import struct
from array import array

import numpy as np

T_MESH = 0xE5B66C3D
T_BINDING = 0xB361CE36
T_TEXINFO = 0xC27B34DA

# --------------------------------------------------------------------------
# Container / compression
# --------------------------------------------------------------------------


def lz10(data, off=0):
    if data[off] != 0x10:
        raise ValueError(f"not LZ10 data at {off:#x}")
    size = data[off + 1] | data[off + 2] << 8 | data[off + 3] << 16
    out = bytearray()
    p = off + 4
    n_data = len(data)
    while len(out) < size and p < n_data:
        flags = data[p]
        p += 1
        for bit in range(8):
            if len(out) >= size:
                break
            if flags & (0x80 >> bit):
                b1 = data[p]
                b2 = data[p + 1]
                p += 2
                n = (b1 >> 4) + 3
                disp = ((b1 & 0xF) << 8 | b2) + 1
                start = len(out) - disp
                if disp >= n:
                    out += out[start:start + n]
                else:
                    for i in range(n):
                        out.append(out[start + i])
            else:
                out.append(data[p])
                p += 1
    return bytes(out)


def is_container(data):
    return len(data) >= 8 and data[0] in (0x4C, 0x45) and (data[0] == 0x4C)


def unpack(data):
    """Decompress a WFC container. Returns data unchanged if it isn't one.
    Chunk table entries: 'L' + u24 offset = LZ10 chunk, '0' + u24 offset =
    stored (uncompressed) chunk running to the next entry's offset,
    'E' + u24 = end of file."""
    chunks = []
    p = 0
    end = None
    while p + 4 <= len(data):
        tag = data[p]
        val = data[p + 1] | data[p + 2] << 8 | data[p + 3] << 16
        p += 4
        if tag == 0x45:  # 'E'
            end = val
            break
        if tag not in (0x4C, 0x30) or val >= len(data):  # 'L', '0'
            return data
        chunks.append((tag, val))
    if end is None or not chunks:
        return data
    out = bytearray()
    for i, (tag, o) in enumerate(chunks):
        if tag == 0x4C:
            out += lz10(data, o)
        else:
            stop = chunks[i + 1][1] if i + 1 < len(chunks) else min(end, len(data))
            out += data[o:stop]
    return bytes(out)


def load_file(path):
    with open(path, 'rb') as f:
        return unpack(f.read())


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


class Blob:
    def __init__(self, data):
        if len(data) % 4:
            data = data + b'\0' * (4 - len(data) % 4)
        self.data = data
        self.words = array('I', data)
        if self.words.itemsize != 4:  # pragma: no cover
            self.words = array('L', data)
        self.n = len(data)

    def u32(self, off):
        if off < 0 or off + 4 > self.n or off & 3:
            return None
        return self.words[off >> 2]

    def cstr(self, off):
        if off is None or off < 0 or off >= self.n:
            return None
        end = self.data.find(b'\0', off)
        if end < 0 or end - off > 256:
            return None
        try:
            return self.data[off:end].decode('latin1')
        except Exception:
            return None

    def find_type(self, h):
        w = self.words
        return [i * 4 for i in range(len(w)) if w[i] == h]


def tex_basename(name):
    """'.\\Core_floor01.tga.texture' -> 'core_floor01.tga.texture'"""
    return name.replace('\\', '/').split('/')[-1].lower()


# --------------------------------------------------------------------------
# Textures
# --------------------------------------------------------------------------

FMT_NAMES = {0: 'none', 1: 'A3I5', 2: '2bpp (4 colour)', 3: '4bpp (16 colour)',
             4: '8bpp (256 colour)', 5: '4x4 compressed', 6: 'A5I3', 7: 'direct colour'}
FMT_BPP = {1: 8, 2: 2, 3: 4, 4: 8, 5: 2, 6: 8, 7: 16}


class TexInfo:
    def __init__(self, name, fmtword, palette, color0_transparent=None):
        self.name = name                    # as stored, e.g. ".\\foo.tga.texture"
        self.key = tex_basename(name)
        self.fmtword = fmtword
        self.fmt = fmtword & 7
        self.width = 8 << ((fmtword >> 3) & 7)
        self.height = 8 << ((fmtword >> 6) & 7)
        self.palette = palette              # list of u16 BGR555
        if color0_transparent is None:
            # binding flags unknown: the game's key colour is magenta
            color0_transparent = bool(palette) and palette[0] == 0x7C1F
        self.color0_transparent = color0_transparent

    def to_json(self):
        return [self.name, self.fmtword, self.palette, self.color0_transparent]

    @classmethod
    def from_json(cls, j):
        return cls(j[0], j[1], j[2], j[3] if len(j) > 3 else None)

    @property
    def translucent(self):
        return self.fmt in (1, 6)


def parse_texinfo(b, off):
    if b.u32(off) != T_TEXINFO:
        return None
    fmtword = b.u32(off + 4)
    name_obj = b.u32(off + 8)
    pal_ptr = b.u32(off + 12)
    name = b.cstr(b.u32(name_obj + 8)) if name_obj is not None else None
    if not name or fmtword is None:
        return None
    pal = []
    n = b.u32(pal_ptr) if pal_ptr is not None else None
    if n is not None and 0 < n <= 256 and pal_ptr + 4 + 2 * n <= b.n:
        pal = list(struct.unpack_from(f'<{n}H', b.data, pal_ptr + 4))
    return TexInfo(name, fmtword, pal)


def guess_texinfo(name, size):
    """Fallback when no model references a texture: assume 4bpp, guess dims."""
    texels = size * 2
    w = 8
    while w * w < texels and w < 1024:
        w *= 2
    h = max(1, texels // w)
    sw = {8: 0, 16: 1, 32: 2, 64: 3, 128: 4, 256: 5, 512: 6, 1024: 7}.get(w, 4)
    sh = {8: 0, 16: 1, 32: 2, 64: 3, 128: 4, 256: 5, 512: 6, 1024: 7}.get(h, 4)
    gray = [(i * 2) | (i * 2) << 5 | (i * 2) << 10 for i in range(16)]
    return TexInfo(name, 3 | sw << 3 | sh << 6, gray)


def _bgr555(c):
    return ((c & 31) * 255 // 31, ((c >> 5) & 31) * 255 // 31, ((c >> 10) & 31) * 255 // 31)


def decode_texture(raw, info):
    """Return (rgba ndarray[h, w, 4] uint8, note). For the paletted formats
    (2/3/4), palette index 0 is transparent only when the material's
    'colour 0 transparent' flag is set (binding flags bit 0)."""
    w, h, fmt = info.width, info.height, info.fmt
    npx = w * h
    pal = np.array([_bgr555(c) for c in (info.palette or [0])], dtype=np.uint8)
    buf = np.frombuffer(raw, dtype=np.uint8)
    note = ''
    need = npx * FMT_BPP.get(fmt, 4) // 8
    if len(buf) < need:
        buf = np.concatenate([buf, np.zeros(need - len(buf), np.uint8)])
        note = 'file shorter than expected'
    if fmt in (2, 3, 4):
        if fmt == 2:
            idx = np.stack([buf & 3, (buf >> 2) & 3, (buf >> 4) & 3, buf >> 6], 1).reshape(-1)
        elif fmt == 3:
            idx = np.stack([buf & 15, buf >> 4], 1).reshape(-1)
        else:
            idx = buf.copy()
        idx = idx[:npx]
        idx_c = np.minimum(idx, len(pal) - 1)
        rgb = pal[idx_c]
        if info.color0_transparent:
            a = np.where(idx == 0, 0, 255).astype(np.uint8)
        else:
            a = np.full(npx, 255, np.uint8)
    elif fmt in (1, 6):
        b = buf[:npx]
        if fmt == 1:
            i = b & 31
            a = ((b >> 5) * 255 // 7).astype(np.uint8)
        else:
            i = b & 7
            a = ((b >> 3) * 255 // 31).astype(np.uint8)
        rgb = pal[np.minimum(i, len(pal) - 1)]
    elif fmt == 7:
        c = np.frombuffer(buf[:npx * 2].tobytes(), dtype='<u2')
        rgb = np.stack([(c & 31) * 255 // 31, ((c >> 5) & 31) * 255 // 31,
                        ((c >> 10) & 31) * 255 // 31], 1).astype(np.uint8)
        a = np.where(c & 0x8000, 255, 0).astype(np.uint8)
    else:
        rgb = np.full((npx, 3), 128, np.uint8)
        a = np.full(npx, 255, np.uint8)
        note = f'format {fmt} ({FMT_NAMES.get(fmt)}) not supported'
    rgba = np.concatenate([rgb.reshape(npx, 3), a.reshape(npx, 1)], 1)
    return np.ascontiguousarray(rgba.reshape(h, w, 4)), note


# --------------------------------------------------------------------------
# GX display list -> triangles
# --------------------------------------------------------------------------

NPARAM = {0x00: 0, 0x10: 1, 0x11: 0, 0x12: 1, 0x13: 1, 0x14: 1, 0x15: 0, 0x16: 16, 0x17: 12,
          0x18: 16, 0x19: 12, 0x1A: 9, 0x1B: 3, 0x1C: 3, 0x20: 1, 0x21: 1, 0x22: 1, 0x23: 2,
          0x24: 1, 0x25: 1, 0x26: 1, 0x27: 1, 0x28: 1, 0x29: 1, 0x2A: 1, 0x2B: 1, 0x30: 1,
          0x31: 1, 0x32: 1, 0x33: 1, 0x34: 32, 0x40: 1, 0x41: 0, 0x50: 1, 0x60: 1, 0x70: 3,
          0x71: 2, 0x72: 1}

IDENT = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)


def _mul(a, b):
    """4x4 row-major product a @ b."""
    return tuple(a[r * 4] * b[c] + a[r * 4 + 1] * b[4 + c] + a[r * 4 + 2] * b[8 + c] + a[r * 4 + 3] * b[12 + c]
                 for r in range(4) for c in range(4))


def _s(v, bits):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def _fx(v):
    return (v - 0x100000000 if v & 0x80000000 else v) / 4096.0


def _bgr(c):
    return ((c & 31) / 31.0, ((c >> 5) & 31) / 31.0, ((c >> 10) & 31) / 31.0)


LIGHT = (0.35, -0.6, 0.72)  # fixed key light (Z-up world)


class MeshData:
    """Triangle soup grouped by texture section."""

    def __init__(self, name):
        self.name = name
        self.groups = []      # list of dicts: tex (TexInfo|None), pos, uv, col (np arrays), alpha
        self.bounds = None
        self.tri_count = 0


def run_display_list(b, start, end, section_tex, trace=None, geometry=True):
    """Execute a packed GX display list. section_tex maps the byte offset of a
    TEXIMAGE_PARAM parameter (relative to `start`) to a TexInfo.
    Returns a list of groups (dicts of numpy arrays: pos, uv, col (lit preview
    colour), rawcol (vertex/material colour), nrm (world normal or 0), jnt).

    The texture matrix (MTX_MODE 3) is applied to texture coordinates the way
    the DS does in "TexCoord source" mode: (S T 1/16 1/16) x M.

    Every vertex is tagged with the matrix *node* it was transformed by. A node
    is created by each run of matrix operations (MULT/TRANS/SCALE/LOAD/IDENTITY)
    and is identified by the byte offset of its first command, so the ids are
    the same for every pose of a model. If `trace` is a dict it receives
    {'mtx': {node: 4x4 row-major tuple}, 'parent': {node: parent or None}}."""
    w = b.words
    groups = []

    def new_group(tex, alpha):
        g = {'tex': tex, 'alpha': alpha, 'pos': [], 'uv': [], 'col': [], 'rawcol': [], 'nrm': [], 'jnt': []}
        groups.append(g)
        return g

    mode = 2
    pos = IDENT
    texm = IDENT
    stack = []                 # (matrix, node)
    slots = {}                 # slot -> (matrix, node)
    node = 'root'
    dirty = False              # current node may still be extended by further ops
    node_mtx = {'root': IDENT}
    node_parent = {'root': None}
    vx = vy = vz = 0.0
    u = v = 0.0
    color = (1.0, 1.0, 1.0)
    shade = 1.0
    nrm = (0.0, 0.0, 0.0)
    use_normals = False
    alpha = 1.0
    tex = None
    prim = 0
    prim_verts = []
    tex_w, tex_h = 1.0, 1.0
    cur_group = new_group(None, 1.0)

    def emit():
        nonlocal prim_verts, dirty
        if not geometry:
            dirty = False
            return
        m = pos
        px = vx * m[0] + vy * m[4] + vz * m[8] + m[12]
        py = vx * m[1] + vy * m[5] + vz * m[9] + m[13]
        pz = vx * m[2] + vy * m[6] + vz * m[10] + m[14]
        s = shade if use_normals else 1.0
        dirty = False
        vert = ((px, py, pz), (u / tex_w, v / tex_h), (color[0] * s, color[1] * s, color[2] * s),
                color, nrm, node)
        prim_verts.append(vert)
        c = prim_verts
        out = None
        if prim == 0:
            if len(c) == 3:
                out = [c[0], c[1], c[2]]
                prim_verts = []
        elif prim == 1:
            if len(c) == 4:
                out = [c[0], c[1], c[2], c[0], c[2], c[3]]
                prim_verts = []
        elif prim == 2:
            n = len(c)
            if n >= 3:
                out = [c[-3], c[-2], c[-1]] if n % 2 else [c[-2], c[-3], c[-1]]
        else:
            n = len(c)
            if n >= 4 and n % 2 == 0:
                out = [c[-4], c[-3], c[-1], c[-4], c[-1], c[-2]]
        if out:
            g = cur_group
            for p_, t_, k_, rc_, n_, j_ in out:
                g['pos'].append(p_)
                g['uv'].append(t_)
                g['col'].append(k_)
                g['rawcol'].append(rc_)
                g['nrm'].append(n_)
                g['jnt'].append(j_)

    p = start
    while p + 4 <= end:
        word = w[p >> 2]
        cmds = (word & 0xFF, (word >> 8) & 0xFF, (word >> 16) & 0xFF, word >> 24)
        if any(c not in NPARAM for c in cmds):
            break
        q = p + 4
        for c in cmds:
            n = NPARAM[c]
            if q + 4 * n > end:
                p = end
                break
            i = q >> 2
            prm0 = w[i] if n else 0
            if c == 0x00:
                pass
            elif c == 0x23:
                vx = _s(prm0, 16) / 4096.0; vy = _s(prm0 >> 16, 16) / 4096.0; vz = _s(w[i + 1], 16) / 4096.0
                emit()
            elif c == 0x22:
                su = _s(prm0, 16)
                tv = _s(prm0 >> 16, 16)
                if texm is not IDENT:
                    m = texm
                    su, tv = (su * m[0] + tv * m[4] + (m[8] + m[12]) / 16.0,
                              su * m[1] + tv * m[5] + (m[9] + m[13]) / 16.0)
                u = su / 16.0; v = tv / 16.0
            elif c == 0x20:
                color = _bgr(prm0)
            elif c == 0x21:
                nx = _s(prm0, 10) / 512.0; ny = _s(prm0 >> 10, 10) / 512.0; nz = _s(prm0 >> 20, 10) / 512.0
                m = pos
                tx = nx * m[0] + ny * m[4] + nz * m[8]
                ty = nx * m[1] + ny * m[5] + nz * m[9]
                tz = nx * m[2] + ny * m[6] + nz * m[10]
                ln = (tx * tx + ty * ty + tz * tz) ** 0.5 or 1.0
                nrm = (tx / ln, ty / ln, tz / ln)
                d = (tx * LIGHT[0] + ty * LIGHT[1] + tz * LIGHT[2]) / ln
                shade = 0.45 + 0.55 * max(0.0, d) + 0.15 * max(0.0, -d)
                use_normals = True
            elif c == 0x24:
                vx = _s(prm0, 10) / 64.0; vy = _s(prm0 >> 10, 10) / 64.0; vz = _s(prm0 >> 20, 10) / 64.0
                emit()
            elif c == 0x25:
                vx = _s(prm0, 16) / 4096.0; vy = _s(prm0 >> 16, 16) / 4096.0; emit()
            elif c == 0x26:
                vx = _s(prm0, 16) / 4096.0; vz = _s(prm0 >> 16, 16) / 4096.0; emit()
            elif c == 0x27:
                vy = _s(prm0, 16) / 4096.0; vz = _s(prm0 >> 16, 16) / 4096.0; emit()
            elif c == 0x28:
                vx += _s(prm0, 10) / 4096.0; vy += _s(prm0 >> 10, 10) / 4096.0; vz += _s(prm0 >> 20, 10) / 4096.0
                emit()
            elif c == 0x40:
                prim = prm0 & 3
                prim_verts = []
            elif c == 0x41:
                prim_verts = []
            elif c == 0x10:
                mode = prm0 & 3
            elif c in (0x1A, 0x19, 0x18, 0x1B, 0x1C, 0x16, 0x17, 0x15):
                if c == 0x15:
                    m = IDENT
                elif c == 0x1C:
                    m = (1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, _fx(w[i]), _fx(w[i + 1]), _fx(w[i + 2]), 1)
                elif c == 0x1B:
                    m = (_fx(w[i]), 0, 0, 0, 0, _fx(w[i + 1]), 0, 0, 0, 0, _fx(w[i + 2]), 0, 0, 0, 0, 1)
                elif c == 0x1A:
                    a = [_fx(w[i + k]) for k in range(9)]
                    m = (a[0], a[1], a[2], 0, a[3], a[4], a[5], 0, a[6], a[7], a[8], 0, 0, 0, 0, 1)
                elif c in (0x19, 0x17):
                    a = [_fx(w[i + k]) for k in range(12)]
                    m = (a[0], a[1], a[2], 0, a[3], a[4], a[5], 0, a[6], a[7], a[8], 0, a[9], a[10], a[11], 1)
                else:
                    m = tuple(_fx(w[i + k]) for k in range(16))
                absolute = c in (0x15, 0x16, 0x17)
                if mode in (1, 2):
                    pos = m if absolute else _mul(m, pos)
                    if absolute:
                        node = q - start
                        node_parent[node] = None
                    elif not dirty:
                        parent = node
                        node = q - start
                        node_parent[node] = parent
                    dirty = True
                    node_mtx[node] = pos
                elif mode == 3:
                    texm = IDENT if c == 0x15 else (m if absolute else _mul(m, texm))
                # projection (0) is ignored
            elif c == 0x11:
                if mode in (1, 2):
                    stack.append((pos, node))
                    dirty = False
            elif c == 0x12:
                if mode in (1, 2):
                    k = _s(prm0, 6)
                    for _ in range(max(k, 1)):
                        if stack:
                            pos, node = stack.pop()
                    dirty = False
            elif c == 0x13:
                if mode in (1, 2):
                    slots[prm0 & 31] = (pos, node)
                    dirty = False
            elif c == 0x14:
                if mode in (1, 2):
                    pos, node = slots.get(prm0 & 31, (IDENT, 'root'))
                    dirty = False
            elif c == 0x2A:
                tex = section_tex.get(q - start)
                tex_w, tex_h = (float(tex.width), float(tex.height)) if tex else (1.0, 1.0)
                cur_group = new_group(tex, alpha)
            elif c == 0x29:
                a = ((prm0 >> 16) & 31)
                alpha = (a / 31.0) if a else 1.0  # 0 = wireframe on hw; draw opaque
                if abs(alpha - cur_group['alpha']) > 1e-6:
                    cur_group = new_group(tex, alpha)
            q += 4 * n
        else:
            p = q
            continue
        break

    if trace is not None:
        trace['mtx'] = node_mtx
        trace['parent'] = node_parent

    out = []
    for g in groups:
        if not g['pos']:
            continue
        out.append({'tex': g['tex'], 'alpha': g['alpha'],
                    'pos': np.array(g['pos'], np.float32),
                    'uv': np.array(g['uv'], np.float32),
                    'col': np.array(g['col'], np.float32),
                    'rawcol': np.array(g['rawcol'], np.float32),
                    'nrm': np.array(g['nrm'], np.float32),
                    'jnt': g['jnt']})
    return out


def _merge_groups(groups):
    """Merge groups that share texture+alpha to cut draw calls."""
    merged = {}
    order = []
    for g in groups:
        k = (g['tex'].key if g['tex'] else None, round(g['alpha'], 3))
        if k not in merged:
            merged[k] = {'tex': g['tex'], 'alpha': g['alpha'], 'pos': [], 'uv': [], 'col': [],
                         'rawcol': [], 'nrm': [], 'jnt': []}
            order.append(k)
        m = merged[k]
        for key in ('pos', 'uv', 'col', 'rawcol', 'nrm'):
            m[key].append(g[key])
        m['jnt'].extend(g.get('jnt', ()))
    res = []
    for k in order:
        m = merged[k]
        r = {'tex': m['tex'], 'alpha': m['alpha'], 'jnt': m['jnt']}
        for key in ('pos', 'uv', 'col', 'rawcol', 'nrm'):
            r[key] = np.ascontiguousarray(np.concatenate(m[key]))
        res.append(r)
    return res


# --------------------------------------------------------------------------
# Object-graph scanning
# --------------------------------------------------------------------------


def find_texinfos(b):
    """All texture infos in a payload, with the transparency flag taken from
    the binding that references them where possible."""
    res, seen = [], set()
    for bo in b.find_type(T_BINDING):
        flags = b.u32(bo + 4)
        tio = b.u32(bo + 12)
        ti = parse_texinfo(b, tio or 0)
        if ti and flags is not None:
            ti.color0_transparent = bool(flags & 1)
            res.append(ti)
            seen.add(tio)
    for off in b.find_type(T_TEXINFO):
        if off in seen:
            continue
        ti = parse_texinfo(b, off)
        if ti:
            res.append(ti)
    return res


def _parse_bindings(b, arr_ptr):
    """Return {param_offset_rel_to_DL: TexInfo}."""
    out = {}
    cnt = b.u32(arr_ptr) if arr_ptr is not None else None
    if cnt is None or not (cnt & 0x80000000):
        return out
    cnt &= 0x7FFFFFFF
    if cnt > 4096:
        return out
    for i in range(cnt):
        bo = b.u32(arr_ptr + 4 + 4 * i)
        if bo is None or b.u32(bo) != T_BINDING:
            continue
        flags = b.u32(bo + 4)
        pl = b.u32(bo + 8)
        ti = parse_texinfo(b, b.u32(bo + 12) or 0)
        n = b.u32(pl) if pl is not None else None
        if ti is None or n is None or n > 4096:
            continue
        ti.color0_transparent = bool(flags & 1)
        for k in range(n):
            rel = b.u32(pl + 4 + 4 * k)
            if rel is not None:
                out[rel] = ti
    return out


def find_meshes(b):
    """Return list of (offset, name, dl_start, dl_end, bindings_ptr)."""
    res = []
    for off in b.find_type(T_MESH):
        name = b.cstr(b.u32(off + 4)) or f'mesh_{off:x}'
        dl = b.u32(off + 0x3C)
        if dl is None:
            continue
        size = b.u32(dl)
        if size is None or size == 0 or size & 3 or dl + 4 + size > b.n:
            continue
        first = b.u32(dl + 4)
        if any(((first >> s) & 0xFF) not in NPARAM for s in (0, 8, 16, 24)):
            continue
        res.append((off, name, dl + 4, dl + 4 + size, b.u32(off + 0x40)))
    return res


class Mesh:
    def __init__(self, name, groups):
        self.name = name
        self.groups = groups
        self.tri_count = sum(len(g['pos']) for g in groups) // 3
        if groups:
            allp = np.concatenate([g['pos'] for g in groups])
            self.bounds = (allp.min(0), allp.max(0))
        else:
            self.bounds = None


def load_meshes(data):
    """data: decompressed payload. Returns list of Mesh."""
    b = Blob(data)
    meshes = []
    for off, name, s, e, bind_ptr in find_meshes(b):
        sect = _parse_bindings(b, bind_ptr)
        try:
            groups = run_display_list(b, s, e, sect)
        except Exception:
            continue
        groups = _merge_groups(groups)
        if groups:
            meshes.append(Mesh(name, groups))
    return meshes


def list_strings(data, minlen=4, limit=4000):
    import re
    out = []
    for m in re.finditer(rb'[\x20-\x7e]{%d,}\x00' % minlen, data):
        s = m.group()[:-1].decode('latin1')
        if sum(ch.isalpha() for ch in s) >= max(3, len(s) // 2):
            out.append(s)
            if len(out) >= limit:
                break
    return out


# --------------------------------------------------------------------------
# .SAC sprite containers (portraits, UI, HUD)
# --------------------------------------------------------------------------
#
# Same 'L'/'0'/'E' wrapper. Payload header:
#   +0x00 u32 base           every pointer in the file is  base + file offset
#   +0x04 -> frame table     +0x08 -> sprite table
#   +0x0C u32 sprite count   +0x10 u32 frame count    +0x14 u32 name count
#   +0x18 'SacH'             +0x1C -> name table: {u32 hash, u32 sprite index}
# Sprite record (24 bytes): ptr ?, ptr -> u16 frame indices, ptr palette
#                           (BGR555, 256-entry block, 16 used), s16 x, s16 y,
#                           u16 w, u16 h, u8 ?, u8 frame count,
#                           u8 flags (bit 1 set = 8bpp / 256 colours, else 4bpp)
# Frame record (44 bytes):  ptr -> pieces, ptr -> pixels, s16 x, s16 y,
#                           u16 w, u16 h (bounding box), u8 piece count, ...
# Piece (6 bytes):          s16 x, s16 y, u8 DS OBJ shape/size code
#                           (shape = code >> 2: square / wide / tall, size = code & 3)
# Pixels: the pieces' tiles back to back - 8x8 OBJ tiles (4bpp or 8bpp), row-major
# within each piece. Colour 0 is transparent. Unused bytes are 0xCD (export-tool fill).

SAC_MAGIC = b'HcaS'
_POW2 = (8, 16, 32, 64, 128, 256)
OBJ_SIZES = {0: ((8, 8), (16, 16), (32, 32), (64, 64)),
             1: ((16, 8), (32, 8), (32, 16), (64, 32)),
             2: ((8, 16), (8, 32), (16, 32), (32, 64))}


def is_sac(data):
    return len(data) >= 0x20 and data[0x18:0x1C] == SAC_MAGIC


def _tiles_to_image(buf, w, h, bpp=4):
    if bpp == 4:
        px = np.stack([buf & 15, buf >> 4], 1).reshape(-1)
    else:
        px = buf
    px = px[:w * h]
    if len(px) < w * h:
        px = np.concatenate([px, np.zeros(w * h - len(px), px.dtype)])
    return px.reshape(h // 8, w // 8, 8, 8).transpose(0, 2, 1, 3).reshape(h, w)


def parse_sac(data):
    """Return a list of frames: dict(w, h, x, y, bpp, palette, rgba, offset,
    sprite, sprite_frame, sprite_frames, name_hash)."""
    if not is_sac(data):
        raise ValueError('not a SAC sprite file')
    b = Blob(data)
    u = b.u32
    n = len(data)
    base = u(0)

    def off(v):
        return v - base if v is not None and base <= v < base + n else None

    ft, st = off(u(4)), off(u(8))
    n_spr, n_frm, n_names = u(0x0C) or 0, u(0x10) or 0, u(0x14) or 0
    if ft is None or not (0 < n_frm <= 8192) or n_spr > 8192:
        raise ValueError('unrecognised SAC layout')

    # sprites: palette + frame list
    owner = {}                      # frame index -> (sprite, position, count)
    sprite_pal = {}
    sprite_bpp = {}
    for si in range(n_spr if st is not None else 0):
        o = st + 24 * si
        if o + 24 > n:
            break
        lst, pal = off(u(o + 4)), off(u(o + 8))
        cnt = data[o + 21] or 1
        sprite_pal[si] = pal
        sprite_bpp[si] = 8 if data[o + 22] & 2 else 4
        if lst is not None:
            for k in range(cnt):
                if lst + 2 * k + 2 <= n:
                    fi = struct.unpack_from('<H', data, lst + 2 * k)[0]
                    owner.setdefault(fi, (si, k, cnt))
    names = {}
    no = off(u(0x1C))
    if no is not None and 0 < n_names < 8192 and no + 8 * n_names <= n:
        for k in range(n_names):
            h, idx = struct.unpack_from('<II', data, no + 8 * k)
            names.setdefault(idx, h)

    default_pal = next((p for p in sprite_pal.values() if p is not None), None)
    out = []
    for fi in range(n_frm):
        o = ft + 44 * fi
        if o + 20 > n:
            break
        pieces_p, pix = off(u(o)), off(u(o + 4))
        x, y, w, h = struct.unpack_from('<hhHH', data, o + 8)
        npieces = data[o + 16]
        si, pos, cnt = owner.get(fi, (None, 0, 1))
        pal_off = sprite_pal.get(si, default_pal) if si is not None else default_pal
        bpp = sprite_bpp.get(si, 4) if si is not None else 4
        ncol = 16 if bpp == 4 else 256
        if pal_off is not None and pal_off + 2 * ncol <= n:
            pal = list(struct.unpack_from(f'<{ncol}H', data, pal_off))
        else:
            pal = [(k * 2) | (k * 2) << 5 | (k * 2) << 10 for k in range(16)] + [0] * (ncol - 16)
        pieces = []
        if pieces_p is not None and pix is not None:
            for k in range(npieces):
                q = pieces_p + 6 * k
                if q + 5 > n:
                    break
                px_, py_ = struct.unpack_from('<hh', data, q)
                code = data[q + 4]
                shape, size = code >> 2, code & 3
                if shape not in OBJ_SIZES:
                    pieces = None
                    break
                pw, ph = OBJ_SIZES[shape][size]
                pieces.append((px_, py_, pw, ph))
        if not pieces or w == 0 or h == 0:
            continue
        # canvas = bounding box (x, y, w, h) in sprite space
        idx = np.zeros((h, w), np.uint8)
        p = pix
        for px_, py_, pw, ph in pieces:
            size_b = pw * ph * bpp // 8
            buf = np.frombuffer(data[p:p + size_b], np.uint8)
            p += size_b
            tile = _tiles_to_image(buf, pw, ph, bpp)
            dx, dy = px_ - x, py_ - y
            x0, y0 = max(0, dx), max(0, dy)
            x1, y1 = min(w, dx + pw), min(h, dy + ph)
            if x1 <= x0 or y1 <= y0:
                continue
            part = tile[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
            region = idx[y0:y1, x0:x1]
            np.copyto(region, part, where=part != 0)     # later pieces don't erase earlier ones
        P = np.array([_bgr555(c) for c in pal], np.uint8)
        rgba = np.empty((h, w, 4), np.uint8)
        rgba[..., :3] = P[np.minimum(idx, len(P) - 1)]
        rgba[..., 3] = np.where(idx == 0, 0, 255)
        out.append({'w': w, 'h': h, 'x': x, 'y': y, 'bpp': bpp, 'palette': pal,
                    'rgba': np.ascontiguousarray(rgba), 'offset': pix, 'index': fi,
                    'sprite': si, 'sprite_frame': pos, 'sprite_frames': cnt,
                    'name_hash': names.get(si) if si is not None else None})
    return out
