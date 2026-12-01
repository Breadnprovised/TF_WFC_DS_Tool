"""
glTF 2.0 (.glb) export: meshes, textures, skeleton and animations.

The DS models have no stored skeleton - bones only exist as the matrix
operations of the display list. The renderer tags every vertex with the matrix
"node" it was drawn with (see wfc_formats.run_display_list); those nodes and
their parent links become the glTF joints. Each animation frame is traced the
same way and every joint's local transform is written as translation /
rotation / scale keys, so the export plays back exactly like the viewer.

Rigid skinning: each vertex belongs to exactly one joint with weight 1.
The game is Z-up; the export adds a root node rotating it to glTF's Y-up.
"""
import json
import struct
import zlib

import numpy as np

import wfc_anim as WA


# ------------------------------------------------------------------ helpers --

def png_bytes(rgba):
    """Minimal PNG encoder (RGBA8)."""
    h, w = rgba.shape[:2]
    raw = b''.join(b'\x00' + rgba[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b''))


def _colmat(m):
    """Row-vector 4x4 tuple (DS convention) -> column-vector numpy matrix."""
    return np.array(m, dtype=np.float64).reshape(4, 4).T


def _decompose(M):
    """Column-vector 4x4 -> (t, q(x,y,z,w), s). Assumes no shear."""
    t = M[:3, 3].copy()
    A = M[:3, :3].copy()
    s = np.linalg.norm(A, axis=0)
    s[s < 1e-12] = 1e-12
    R = A / s
    if np.linalg.det(R) < 0:
        s[0] = -s[0]
        R[:, 0] = -R[:, 0]
    # rotation matrix -> quaternion
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        k = np.sqrt(tr + 1.0) * 2
        w = 0.25 * k
        x = (R[2, 1] - R[1, 2]) / k
        y = (R[0, 2] - R[2, 0]) / k
        z = (R[1, 0] - R[0, 1]) / k
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        k = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / k
        x = 0.25 * k
        y = (R[0, 1] + R[1, 0]) / k
        z = (R[0, 2] + R[2, 0]) / k
    elif R[1, 1] > R[2, 2]:
        k = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / k
        x = (R[0, 1] + R[1, 0]) / k
        y = 0.25 * k
        z = (R[1, 2] + R[2, 1]) / k
    else:
        k = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / k
        x = (R[0, 2] + R[2, 0]) / k
        y = (R[1, 2] + R[2, 1]) / k
        z = 0.25 * k
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q) or 1.0
    return t, q, s


class _Builder:
    def __init__(self):
        self.bin = bytearray()
        self.views = []
        self.accessors = []

    def add(self, arr, ctype, atype, target=None, minmax=False):
        arr = np.ascontiguousarray(arr)
        while len(self.bin) % 4:
            self.bin.append(0)
        off = len(self.bin)
        self.bin += arr.tobytes()
        view = {'buffer': 0, 'byteOffset': off, 'byteLength': arr.nbytes}
        if target:
            view['target'] = target
        self.views.append(view)
        acc = {'bufferView': len(self.views) - 1, 'componentType': ctype,
               'count': int(arr.shape[0]), 'type': atype}
        if minmax:
            a2 = arr.reshape(arr.shape[0], -1)
            acc['min'] = [float(x) for x in a2.min(0)]
            acc['max'] = [float(x) for x in a2.max(0)]
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def add_image(self, data):
        while len(self.bin) % 4:
            self.bin.append(0)
        off = len(self.bin)
        self.bin += data
        self.views.append({'buffer': 0, 'byteOffset': off, 'byteLength': len(data)})
        return len(self.views) - 1


FLOAT, USHORT, UINT = 5126, 5123, 5125


# ------------------------------------------------------------------- export --

def _node_names(am, bind_trace):
    """Name matrix nodes after the model's bone channels: a channel's patched
    parameter belongs to the node whose run of matrix commands contains it
    (the nearest node starting at or before it)."""
    import bisect
    names = {}
    for mi, (_, s, e, _, chans) in enumerate(am.meshes):
        ids = sorted(k for k in bind_trace.get(mi, {}).get('mtx', {}) if isinstance(k, int))
        for cname, h, typ, offs in chans:
            base = cname.rsplit('-', 1)[0] if '-' in cname else cname
            for o in offs:
                k = bisect.bisect_right(ids, o - s) - 1
                if k >= 0:
                    names.setdefault((mi, ids[k]), base)
    return names


def export_glb(path, am, clips=(), get_texture=None, fps=WA.DEFAULT_FPS, name='model', progress=None,
               cancelled=None):
    """
    am     : wfc_anim.AnimatedModel
    clips  : list of (clip name, frame count, callable(frame index) -> wfc_anim.Pose)
    get_texture(key, TexInfo) -> (rgba, ...) or None
    progress(done, total) is called while sampling animations.
    Returns a short summary string.
    """
    bind_trace = {}
    meshes = am.pose(trace=bind_trace)
    if not meshes:
        raise ValueError('nothing to export (no meshes)')

    # ---- joints: every node used by a vertex, plus its ancestors -----------
    used = set()
    for m in meshes:
        for g in m.groups:
            used.update((m.index, j) for j in set(g['jnt']))
    nodes = set()
    for mi, nid in used:
        par = bind_trace[mi]['parent']
        while nid is not None and (mi, nid) not in nodes:
            nodes.add((mi, nid))
            nid = par.get(nid)
    # order parents before children
    order = []
    seen = set()

    def visit(key):
        if key in seen:
            return
        mi, nid = key
        p = bind_trace[mi]['parent'].get(nid)
        if p is not None:
            visit((mi, p))
        seen.add(key)
        order.append(key)
    for k in sorted(nodes, key=lambda k: (k[0], str(k[1]))):
        visit(k)
    jindex = {k: i for i, k in enumerate(order)}
    skinned = bool(clips) and len(order) > 1

    def parent_of(key):
        p = bind_trace[key[0]]['parent'].get(key[1])
        return (key[0], p) if p is not None else None

    def local_mats(trace):
        out = []
        for key in order:
            Wc = _colmat(trace[key[0]]['mtx'].get(key[1], bind_trace[key[0]]['mtx'][key[1]]))
            p = parent_of(key)
            if p is None:
                L = Wc
            else:
                Pc = _colmat(trace[p[0]]['mtx'].get(p[1], bind_trace[p[0]]['mtx'][p[1]]))
                L = np.linalg.solve(Pc, Wc)
            out.append(L)
        return out

    b = _Builder()
    gltf = {'asset': {'version': '2.0', 'generator': 'WFC DS Tools'}, 'scenes': [{'nodes': [0]}], 'scene': 0,
            'nodes': [], 'meshes': [], 'materials': [], 'textures': [], 'images': [], 'samplers': [
                {'magFilter': 9728, 'minFilter': 9728, 'wrapS': 10497, 'wrapT': 10497}]}
    used_ext = set()

    # root: Z-up -> Y-up
    s2 = np.sqrt(0.5)
    gltf['nodes'].append({'name': name, 'rotation': [-s2, 0.0, 0.0, s2], 'children': []})
    root = gltf['nodes'][0]

    # ---- joint nodes --------------------------------------------------------
    names = _node_names(am, bind_trace)
    bind_local = local_mats(bind_trace)
    joint_node = {}
    if skinned:
        for i, key in enumerate(order):
            t, q, s = _decompose(bind_local[i])
            nd = {'name': names.get(key, f'node_{key[0]}_{key[1]}'),
                  'translation': [float(x) for x in t], 'rotation': [float(x) for x in q],
                  'scale': [float(x) for x in s]}
            gltf['nodes'].append(nd)
            joint_node[key] = len(gltf['nodes']) - 1
        for key in order:
            p = parent_of(key)
            if p is None or p not in joint_node:
                root['children'].append(joint_node[key])
            else:
                gltf['nodes'][joint_node[p]].setdefault('children', []).append(joint_node[key])
        # unique names (Blender wants them)
        cnt = {}
        for key in order:
            nd = gltf['nodes'][joint_node[key]]
            n = nd['name']
            cnt[n] = cnt.get(n, 0) + 1
            if cnt[n] > 1:
                nd['name'] = f'{n}.{cnt[n] - 1:03d}'

    # ---- materials ----------------------------------------------------------
    mat_index = {}
    tex_index = {}

    def material(g, has_normals):
        t = g['tex']
        key = (t.key if t else None, round(g['alpha'], 3), has_normals)
        if key in mat_index:
            return mat_index[key]
        mat = {'name': (t.key.split('.')[0] if t else 'untextured') + ('' if g['alpha'] >= 0.999 else f'_a{int(g["alpha"] * 100)}'),
               'doubleSided': True,
               'pbrMetallicRoughness': {'metallicFactor': 0.0, 'roughnessFactor': 1.0,
                                        'baseColorFactor': [1.0, 1.0, 1.0, float(g['alpha'])]}}
        if t is not None and get_texture is not None:
            if t.key not in tex_index:
                res = get_texture(t.key, t)
                if res is not None:
                    view = b.add_image(png_bytes(res[0]))
                    gltf['images'].append({'name': t.key.split('.')[0], 'mimeType': 'image/png', 'bufferView': view})
                    gltf['textures'].append({'sampler': 0, 'source': len(gltf['images']) - 1})
                    tex_index[t.key] = len(gltf['textures']) - 1
                else:
                    tex_index[t.key] = None
            ti = tex_index.get(t.key)
            if ti is not None:
                mat['pbrMetallicRoughness']['baseColorTexture'] = {'index': ti}
        translucent = g['alpha'] < 0.999 or (t is not None and t.translucent)
        if translucent:
            mat['alphaMode'] = 'BLEND'
        elif t is not None and t.color0_transparent and t.fmt in (2, 3, 4):
            mat['alphaMode'] = 'MASK'
            mat['alphaCutoff'] = 0.5
        if not has_normals:
            mat['extensions'] = {'KHR_materials_unlit': {}}
            used_ext.add('KHR_materials_unlit')
        gltf['materials'].append(mat)
        mat_index[key] = len(gltf['materials']) - 1
        return mat_index[key]

    # ---- geometry -------------------------------------------------------------
    prims = []
    nverts = ntris = 0
    for m in meshes:
        for g in m.groups:
            n = len(g['pos'])
            if n < 3:
                continue
            nrm = g['nrm'].astype(np.float32)
            has_n = bool(np.any(np.abs(nrm).sum(1) > 0.5))
            if has_n:
                bad = np.abs(nrm).sum(1) < 0.5
                nrm[bad] = (0, 0, 1)
            jn = np.array([jindex.get((m.index, j), 0) for j in g['jnt']], np.float32).reshape(-1, 1)
            cols = [g['pos'], g['uv'], g['rawcol'][:, :3]] + ([nrm] if has_n else []) + ([jn] if skinned else [])
            allv = np.ascontiguousarray(np.concatenate([c.astype(np.float32) for c in cols], 1))
            uniq, inv = np.unique(allv.view([('', allv.dtype)] * allv.shape[1]), return_inverse=True)
            uniq = uniq.view(np.float32).reshape(-1, allv.shape[1])
            inv = inv.reshape(-1)
            pos = uniq[:, 0:3]
            attrs = {'POSITION': b.add(pos, FLOAT, 'VEC3', 34962, minmax=True),
                     'TEXCOORD_0': b.add(uniq[:, 3:5], FLOAT, 'VEC2', 34962),
                     'COLOR_0': b.add(np.clip(uniq[:, 5:8], 0, 1), FLOAT, 'VEC3', 34962)}
            c = 8
            if has_n:
                nn = uniq[:, c:c + 3]
                nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
                attrs['NORMAL'] = b.add(nn.astype(np.float32), FLOAT, 'VEC3', 34962)
                c += 3
            if skinned:
                j = uniq[:, c].astype(np.uint16)
                joints = np.zeros((len(j), 4), np.uint16)
                joints[:, 0] = j
                weights = np.zeros((len(j), 4), np.float32)
                weights[:, 0] = 1.0
                attrs['JOINTS_0'] = b.add(joints, USHORT, 'VEC4', 34962)
                attrs['WEIGHTS_0'] = b.add(weights, FLOAT, 'VEC4', 34962)
            idx = b.add(inv.astype(np.uint32), UINT, 'SCALAR', 34963)
            prims.append({'attributes': attrs, 'indices': idx, 'material': material(g, has_n), 'mode': 4})
            nverts += len(uniq)
            ntris += n // 3
    gltf['meshes'].append({'name': name, 'primitives': prims})
    mesh_node = {'name': name + '_mesh', 'mesh': 0}
    gltf['nodes'].append(mesh_node)
    if skinned:
        # skinned meshes ignore their parent transform: keep the node at the scene root
        gltf['scenes'][0]['nodes'].append(len(gltf['nodes']) - 1)
    else:
        root['children'].append(len(gltf['nodes']) - 1)

    # ---- skin -----------------------------------------------------------------
    if skinned:
        ibm = []
        for key in order:
            Wc = _colmat(bind_trace[key[0]]['mtx'][key[1]])
            inv_m = np.linalg.inv(Wc)
            ibm.append(inv_m.T.reshape(-1))         # column-major
        acc = b.add(np.array(ibm, np.float32), FLOAT, 'MAT4')
        gltf['skins'] = [{'joints': [joint_node[k] for k in order], 'inverseBindMatrices': acc}]
        mesh_node['skin'] = 0

    # ---- animations ------------------------------------------------------------
    anims = []
    total = sum(max(1, c[1]) for c in clips) if skinned else 0
    done = 0
    worst_shear = 0.0
    if skinned:
        for cname, nframes, pose_fn in clips:
            if cancelled and cancelled():
                raise InterruptedError('export cancelled')
            nframes = max(1, nframes)
            T = np.zeros((len(order), nframes, 3), np.float32)
            Q = np.zeros((len(order), nframes, 4), np.float32)
            S = np.zeros((len(order), nframes, 3), np.float32)
            for f in range(nframes):
                tr = am.trace(pose_fn(f))
                for i, L in enumerate(local_mats(tr)):
                    t, q, s = _decompose(L)
                    if f and np.dot(q, Q[i, f - 1]) < 0:
                        q = -q
                    T[i, f], Q[i, f], S[i, f] = t, q, s
                done += 1
                if progress and done % 10 == 0:
                    progress(done, total)
            times = b.add((np.arange(nframes, dtype=np.float32) / fps).reshape(-1, 1), FLOAT, 'SCALAR', minmax=True)
            samplers, channels = [], []
            for i, key in enumerate(order):
                for path_, arr, typ in (('translation', T[i], 'VEC3'), ('rotation', Q[i], 'VEC4'),
                                        ('scale', S[i], 'VEC3')):
                    if np.ptp(arr, axis=0).max() < 1e-6 and path_ != 'rotation':
                        continue           # constant: the node's rest value already holds it
                    samplers.append({'input': times, 'output': b.add(arr, FLOAT, typ), 'interpolation': 'LINEAR'})
                    channels.append({'sampler': len(samplers) - 1,
                                     'target': {'node': joint_node[key], 'path': path_}})
            anims.append({'name': cname, 'samplers': samplers, 'channels': channels})
        if anims:
            gltf['animations'] = anims

    for k in ('materials', 'textures', 'images'):
        if not gltf[k]:
            del gltf[k]
    if 'textures' not in gltf:
        gltf.pop('samplers', None)
    if used_ext:
        gltf['extensionsUsed'] = sorted(used_ext)

    while len(b.bin) % 4:
        b.bin.append(0)
    gltf['buffers'] = [{'byteLength': len(b.bin)}]
    gltf['bufferViews'] = b.views
    gltf['accessors'] = b.accessors
    js = json.dumps(gltf, separators=(',', ':')).encode()
    while len(js) % 4:
        js += b' '
    with open(path, 'wb') as fh:
        fh.write(b'glTF' + struct.pack('<II', 2, 12 + 8 + len(js) + 8 + len(b.bin)))
        fh.write(struct.pack('<I', len(js)) + b'JSON' + js)
        fh.write(struct.pack('<I', len(b.bin)) + b'BIN\x00' + bytes(b.bin))
    return (f'{ntris:,} triangles, {nverts:,} vertices'
            + (f', {len(order)} joints, {len(anims)} animation{"s" if len(anims) != 1 else ""}' if skinned else ''))
