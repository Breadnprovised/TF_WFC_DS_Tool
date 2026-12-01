#!/usr/bin/env python3
"""
Transformers: War for Cybertron (DS) - audio formats, sound index and converter.

Formats (all in the game's `data` folder):
  .hwas  Vicarious Visions stream (StrmUS/StrmFR dialogue, Tracks music)
           0x00 'sawh'  0x04 block size (0x4000)  0x08 sample rate  0x0C channels
           0x14 data size  0x18 used data size  data from 0x200.
           Mono IMA-ADPCM, low nibble first; the decoder state is reset to
           (sample 0, step index 0) at the start of every block.
  .swav  Nintendo SWAV (sfx/*): PCM8 / PCM16 / IMA-ADPCM (+ 4-byte ADPCM header),
           optional loop.
  .ogg   standard Ogg Vorbis (VoUS/VoFR voice), decoded with the soundfile package.

Command line (converter):
    python wfc_audio.py "path\\to\\game folder" [-o converted_audio] [--lang US|FR|all]
"""
import os
import struct
import sys

import numpy as np


class AudioError(Exception):
    pass


# --------------------------------------------------------------------------
# IMA-ADPCM
# --------------------------------------------------------------------------

STEP = [7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
        73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408,
        449, 494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
        2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630,
        9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794,
        32767]
IDX_ADJ = [-1, -1, -1, -1, 2, 4, 6, 8]


def _build_tables():
    # signed delta for (step index, nibble)
    delta = np.zeros((89, 16), np.int32)
    nxt = np.zeros((89, 16), np.int32)
    for i, s in enumerate(STEP):
        for n in range(16):
            d = s >> 3
            if n & 4:
                d += s
            if n & 2:
                d += s >> 1
            if n & 1:
                d += s >> 2
            delta[i, n] = -d if n & 8 else d
            nxt[i, n] = min(88, max(0, i + IDX_ADJ[n & 7]))
    # per byte (low nibble first): index after the low nibble, and after both
    mid = [[int(nxt[i, b & 15]) for b in range(256)] for i in range(89)]
    after = [[int(nxt[nxt[i, b & 15], b >> 4]) for b in range(256)] for i in range(89)]
    return delta, nxt, mid, after


_DELTA, _NEXT, _MID, _AFTER = _build_tables()


def _ima_exact(data, hist, idx):
    out = np.empty(len(data) * 2, np.int16)
    k = 0
    for b in data:
        for n in (b & 15, b >> 4):
            hist += int(_DELTA[idx, n])
            if hist > 32767:
                hist = 32767
            elif hist < -32768:
                hist = -32768
            idx = int(_NEXT[idx, n])
            out[k] = hist
            k += 1
    return out, hist, idx


def decode_ima(data, hist=0, idx=0):
    """IMA-ADPCM, low nibble first. Returns (int16 samples, hist, idx).
    Step indices are tracked byte-wise in Python; the sample values are then
    a vectorised cumulative sum, falling back to the exact loop if the signal
    would clip."""
    data = bytes(data)
    if not data:
        return np.zeros(0, np.int16), hist, idx
    n = len(data)
    idx_lo = np.empty(n, np.int32)
    idx_hi = np.empty(n, np.int32)
    mid, after = _MID, _AFTER
    i = idx
    lo_list = [0] * n
    hi_list = [0] * n
    for k, b in enumerate(data):
        lo_list[k] = i
        m = mid[i][b]
        hi_list[k] = m
        i = after[i][b]
    idx_lo[:] = lo_list
    idx_hi[:] = hi_list
    buf = np.frombuffer(data, np.uint8)
    d = np.empty(2 * n, np.int64)
    d[0::2] = _DELTA[idx_lo, buf & 15]
    d[1::2] = _DELTA[idx_hi, buf >> 4]
    s = np.cumsum(d) + hist
    if s.max() > 32767 or s.min() < -32768:
        return _ima_exact(data, hist, idx)
    return s.astype(np.int16), int(s[-1]), i


# --------------------------------------------------------------------------
# Loaders: each returns (pcm int16 array (samples, channels), info dict)
# --------------------------------------------------------------------------

def hwas_header(b):
    if len(b) < 0x20 or b[:4] != b'sawh':
        raise AudioError('not a HWAS file')
    block, rate, ch, loop_start, size, used, loop = struct.unpack_from('<7I', b, 4)
    return dict(block=block or 0x4000, rate=rate, channels=ch or 1, size=size, used=used or size,
                loop_start=loop_start, loop=loop)


def load_hwas(path):
    with open(path, 'rb') as f:
        b = f.read()
    h = hwas_header(b)
    body = b[0x200:0x200 + h['used']]
    ch = h['channels']
    blk = h['block']
    if ch == 1:
        parts = [decode_ima(body[o:o + blk])[0] for o in range(0, len(body), blk)]
        pcm = np.concatenate(parts) if parts else np.zeros(0, np.int16)
        pcm = pcm.reshape(-1, 1)
    else:
        # untested: assume each block holds one channel's data, channels in turn
        chans = [[] for _ in range(ch)]
        for k, o in enumerate(range(0, len(body), blk)):
            chans[k % ch].append(decode_ima(body[o:o + blk])[0])
        arrs = [np.concatenate(c) if c else np.zeros(0, np.int16) for c in chans]
        m = min(len(a) for a in arrs)
        pcm = np.stack([a[:m] for a in arrs], 1)
    loops = []
    if h['loop']:
        loops = [(0, 0, h['loop_start'], len(pcm) - 1, 0, 0)]
    return pcm, dict(codec='IMA-ADPCM (HWAS)', channels=pcm.shape[1], rate=h['rate'],
                     samples=len(pcm), loops=loops)


SWAV_CODECS = {0: 'PCM8', 1: 'PCM16', 2: 'IMA-ADPCM'}


def swav_header(b):
    if len(b) < 0x24 or b[:4] != b'SWAV':
        raise AudioError('not a SWAV file')
    off = 0x18 if b[0x10:0x14] == b'DATA' else 0x0
    wtype, loop, rate, timer, loop_off = struct.unpack_from('<BBHHH', b, off)
    loop_len = struct.unpack_from('<I', b, off + 8)[0]
    data_off = off + 12
    return dict(type=wtype, loop=loop, rate=rate, loop_off=loop_off, loop_len=loop_len, data=data_off)


def load_swav(path):
    with open(path, 'rb') as f:
        b = f.read()
    h = swav_header(b)
    data = b[h['data']:]
    t = h['type']
    if t == 0:
        pcm = (np.frombuffer(data, np.int8).astype(np.int16) << 8)
        to_samples = 4                      # loop offsets are in 32-bit words
        skip = 0
    elif t == 1:
        pcm = np.frombuffer(data[:len(data) // 2 * 2], '<i2').astype(np.int16)
        to_samples = 2
        skip = 0
    elif t == 2:
        hist, idx = struct.unpack_from('<hB', data, 0)
        pcm, _, _ = decode_ima(data[4:], hist, min(idx, 88))
        to_samples = 8
        skip = 8                            # the 4-byte ADPCM header
    else:
        raise AudioError(f'unknown SWAV codec {t}')
    loops = []
    if h['loop']:
        start = max(0, h['loop_off'] * to_samples - skip)
        end = min(len(pcm), (h['loop_off'] + h['loop_len']) * to_samples - skip)
        if end > start:
            loops = [(0, 0, start, end - 1, 0, 0)]
            pcm = pcm[:end]
    return pcm.reshape(-1, 1), dict(codec=SWAV_CODECS.get(t, '?') + ' (SWAV)', channels=1,
                                    rate=h['rate'], samples=len(pcm), loops=loops)


def load_ogg(path):
    try:
        import soundfile as sf
    except ImportError:
        raise AudioError('Ogg Vorbis needs the soundfile package:  pip install soundfile')
    try:
        # Decode as float and clip ourselves: many of the game's voice files peak
        # above full scale (up to ~126%), and libsndfile's direct int16 conversion
        # wraps those samples around (+33000 -> -32000), which is heard as crackle.
        data, rate = sf.read(path, dtype='float32', always_2d=True)
    except Exception as ex:
        raise AudioError(f'Ogg Vorbis: {ex}')
    pcm = np.clip(np.rint(data * 32767.0), -32768, 32767).astype(np.int16)
    return pcm, dict(codec='Vorbis', channels=pcm.shape[1], rate=rate, samples=len(pcm), loops=[])


def load(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == '.hwas':
        return load_hwas(path)
    if ext == '.swav':
        return load_swav(path)
    if ext == '.ogg':
        return load_ogg(path)
    raise AudioError(f'unsupported file type {ext}')


def ogg_header(path):
    """(rate, channels, samples) from the Vorbis id header and the last page."""
    with open(path, 'rb') as f:
        head = f.read(64)
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 65536))
        tail = f.read()
    if head[:4] != b'OggS' or head[0x1D:0x23] != b'vorbis':
        raise AudioError('not Ogg Vorbis')
    ch = head[0x27]
    rate = struct.unpack_from('<I', head, 0x28)[0]
    k = tail.rfind(b'OggS')
    samples = struct.unpack_from('<q', tail, k + 6)[0] if k >= 0 else 0
    return rate, ch, max(0, samples)


def describe(path):
    """Fast header read -> (duration seconds or None, format text)."""
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == '.hwas':
            with open(path, 'rb') as f:
                h = hwas_header(f.read(0x20))
            rate, ch, n, codec = h['rate'], h['channels'], h['used'] * 2 // max(1, h['channels']), 'IMA'
        elif ext == '.swav':
            with open(path, 'rb') as f:
                b = f.read(0x24)
            h = swav_header(b)
            size = os.path.getsize(path) - h['data']
            n = {0: size, 1: size // 2, 2: (size - 4) * 2}.get(h['type'], 0)
            rate, ch, codec = h['rate'], 1, {0: 'PCM8', 1: 'PCM16', 2: 'IMA'}.get(h['type'], '?')
        elif ext == '.ogg':
            rate, ch, n = ogg_header(path)
            codec = 'Vorbis'
        else:
            return None, ''
    except (OSError, AudioError, struct.error):
        return None, 'unreadable'
    chs = 'mono' if ch == 1 else ('stereo' if ch == 2 else f'{ch} ch')
    return (n / rate if rate else None), f'{rate / 1000:.3g} kHz {chs} {codec}'


def write_wav(path, pcm, rate, loops=()):
    """Standard little-endian 16-bit PCM WAV; loop points go in a smpl chunk."""
    if pcm.ndim == 1:
        pcm = pcm.reshape(-1, 1)
    nch = pcm.shape[1]
    body = pcm.astype('<i2').tobytes()
    chunks = b'fmt ' + struct.pack('<IHHIIHH', 16, 1, nch, rate, rate * nch * 2, nch * 2, 16)
    chunks += b'data' + struct.pack('<I', len(body)) + body
    if loops:
        smpl = struct.pack('<9I', 0, 0, int(1e9 / rate), 60, 0, 0, 0, len(loops), 0)
        for lp in loops:
            smpl += struct.pack('<6I', *lp)
        chunks += b'smpl' + struct.pack('<I', len(smpl)) + smpl
    with open(path, 'wb') as f:
        f.write(b'RIFF' + struct.pack('<I', 4 + len(chunks)) + b'WAVE' + chunks)


# --------------------------------------------------------------------------
# Sound index
# --------------------------------------------------------------------------

SPEAKERS = {
    'MGATRN': 'Megatron', 'STRSCM': 'Starscream', 'SNDWAV': 'Soundwave', 'SHKWAV': 'Shockwave',
    'BRCADE': 'Barricade', 'SKYWRP': 'Skywarp', 'OMEGAS': 'Omega Supreme', 'TRPTCN': 'Trypticon',
    'OPRIME': 'Optimus Prime', 'ZPRIME': 'Zeta Prime', 'IRNHDE': 'Ironhide', 'JTFIRE': 'Jetfire',
    'RTCHET': 'Ratchet', 'BBLBEE': 'Bumblebee', 'GRMLCK': 'Grimlock', 'PROTO': 'Protoform',
    'IRNHIDE': 'Ironhide',          # alternate spelling used by one Autobot line
}
# short speaker codes in chapter-style names such as ab_ch1_wm_op_01
SHORT_SPEAKERS = {'OP': 'Optimus Prime', 'MT': 'Megatron', 'SS': 'Starscream', 'BB': 'Bumblebee',
                  'IH': 'Ironhide', 'ZP': 'Zeta Prime', 'SW': 'Soundwave'}
CAMPAIGN = {'DC': 'Decepticon campaign', 'SDC': 'Decepticon campaign (S)', 'SAB': 'Autobot campaign (S)',
            'AB': 'Autobot campaign', 'DX': 'Boss encounters'}
SFX_FOLDERS = {'boss': 'Bosses', 'character': 'Characters', 'damage': 'Damage', 'entity': 'Props & entities',
               'stingers': 'Stingers', 'ui': 'Interface', 'vehicles': 'Vehicles', 'weapons': 'Weapons'}
LANGS = {'US': 'English (US)', 'FR': 'French'}


def _split_camel(s):
    out = ''
    for i, c in enumerate(s):
        if i and c.isupper() and (not s[i - 1].isupper() or (i + 1 < len(s) and s[i + 1].islower())):
            out += ' '
        out += c
    return out


def _unit(name):
    """'BerserkerAB' -> 'Berserker (Autobot)'"""
    side = ''
    if name.endswith('AB'):
        name, side = name[:-2], ' (Autobot)'
    elif name.endswith('DC'):
        name, side = name[:-2], ' (Decepticon)'
    return _split_camel(name) + side


def categorize(name, folder):
    """-> category path tuple."""
    stem = os.path.splitext(name)[0]
    parts = stem.split('_')
    top = folder.split('/')[0].lower()
    if top == 'tracks':
        return ('Music',)
    if top == 'sfx':
        sub = folder.split('/')[1] if '/' in folder else ''
        return ('Sound effects', SFX_FOLDERS.get(sub.lower(), sub or 'Other'))
    p0 = parts[0]
    if p0 in ('PCQuip', 'PCOmni') and len(parts) > 1:
        return ('Characters', _split_camel(parts[1]))
    if p0 in ('AIOmni', 'AIQuip') and len(parts) > 1:
        return ('Enemies', _unit(parts[1]))
    p0u = p0.upper()
    if p0u in CAMPAIGN and len(parts) > 3 and parts[1].lower().startswith('ch') and parts[1][2:].isdigit():
        code = parts[3].upper()                     # e.g. ab_ch1_wm_op_01
        return ('Dialogue', SHORT_SPEAKERS.get(code, SPEAKERS.get(code, code.title())))
    if p0u in CAMPAIGN and len(parts) > 1:
        return ('Dialogue', SPEAKERS.get(parts[1].upper(), parts[1].title()))
    return ('Other',)


class Sound:
    __slots__ = ('name', 'path', 'folder', 'lang', 'category', 'standin', 'duration', 'fmt', 'size')

    def __init__(self, name, path, folder, lang, standin=False):
        self.name = name
        self.path = path
        self.folder = folder
        self.lang = lang               # 'SFX' (not localized), 'US' or 'FR'
        self.standin = standin         # FR list entry that only exists in English
        self.category = categorize(name, folder)
        self.duration = None
        self.fmt = ''
        self.size = os.path.getsize(path) if path else 0

    def load(self):
        return load(self.path)

    @property
    def campaign(self):
        return CAMPAIGN.get(os.path.splitext(self.name)[0].split('_')[0].upper())


AUDIO_EXT = ('.hwas', '.swav', '.ogg')


def find_audio_root(folder):
    """The `data` folder (or the folder itself) that holds Tracks / sfx / Strm* / Vo*."""
    for cand in (os.path.join(folder, 'data'), os.path.join(folder, 'Data'), folder,
                 os.path.dirname(folder)):
        if cand and os.path.isdir(cand):
            try:
                names = {n.lower() for n in os.listdir(cand)}
            except OSError:
                continue
            if names & {'tracks', 'sfx', 'strmus', 'vous', 'strmfr', 'vofr'}:
                return cand
    return None


class AudioIndex:
    def __init__(self, folder, describe_all=True, progress=None):
        root = find_audio_root(folder)
        if not root:
            raise AudioError(f'No audio folders (Tracks, sfx, StrmUS, VoUS...) found in\n{folder}')
        self.dir = root
        self.by_lang = {}                    # 'SFX'/'US'/'FR' -> {name_lower: Sound}
        files = []
        for top in sorted(os.listdir(root)):
            p = os.path.join(root, top)
            if not os.path.isdir(p):
                continue
            tl = top.lower()
            if tl.startswith(('strm', 'vo')) and len(tl) > 2:
                lang = top[4:] if tl.startswith('strm') else top[2:]
                lang = lang.upper() or 'US'
            elif tl in ('tracks', 'sfx'):
                lang = 'SFX'
            else:
                continue
            for dirpath, dirs, fnames in os.walk(p):
                rel = os.path.relpath(dirpath, root).replace(os.sep, '/')
                for fn in fnames:
                    if fn.lower().endswith(AUDIO_EXT):
                        files.append((fn, os.path.join(dirpath, fn), rel, lang))
        for i, (fn, path, rel, lang) in enumerate(files):
            s = Sound(fn, path, rel, lang)
            if describe_all:
                s.duration, s.fmt = describe(path)
            self.by_lang.setdefault(lang, {})[f'{rel.split("/")[0][:4].lower()}:{fn.lower()}'] = s
            if progress and i % 50 == 0:
                progress(i, len(files))
        self.languages = [l for l in ('US', 'FR') if l in self.by_lang] + \
                         sorted(l for l in self.by_lang if l not in ('US', 'FR', 'SFX'))

    def all_sounds(self):
        for d in self.by_lang.values():
            yield from d.values()

    def for_language(self, lang):
        """Sounds for one language plus the non-localized ones. Lines missing in
        that language fall back to the English recording (marked standin)."""
        out = list(self.by_lang.get('SFX', {}).values())
        own = self.by_lang.get(lang, {})
        out += own.values()
        if lang != 'US':
            def key_kind(k):          # 'strm:x' / 'vous:x' -> folder kind + name
                return k.split(':', 1)[0][:2] + ':' + k.split(':', 1)[1]
            have = {key_kind(k) for k in own}
            for k, s in self.by_lang.get('US', {}).items():
                if key_kind(k) not in have:
                    st = Sound(s.name, s.path, s.folder, lang, standin=True)
                    st.duration, st.fmt = s.duration, s.fmt
                    out.append(st)
        return out


# --------------------------------------------------------------------------
# Command-line converter
# --------------------------------------------------------------------------

def _safe(name):
    bad = '<>:"/\\|?*'
    return ''.join('_' if c in bad or ord(c) < 32 else c for c in name).strip(' .') or '_'


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description='Convert Transformers WFC (DS) audio to WAV.')
    ap.add_argument('folder', help='game folder (or its data folder)')
    ap.add_argument('-o', '--out', default='converted_audio')
    ap.add_argument('--lang', default='all', help='US, FR or all (default)')
    a = ap.parse_args(argv)
    ix = AudioIndex(a.folder, describe_all=False)
    langs = ix.languages if a.lang.lower() == 'all' else [a.lang.upper()]
    todo = list(ix.by_lang.get('SFX', {}).values())
    for l in langs:
        todo += list(ix.by_lang.get(l, {}).values())
    ok = 0
    for i, s in enumerate(todo):
        parts = ([LANGS.get(s.lang, s.lang)] if s.lang != 'SFX' else []) + list(s.category)
        dst = os.path.join(a.out, *[_safe(p) for p in parts], _safe(os.path.splitext(s.name)[0]) + '.wav')
        try:
            pcm, info = s.load()
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            write_wav(dst, pcm, info['rate'], info.get('loops') or ())
            ok += 1
        except Exception as ex:
            print(f'{s.path}: {ex}', file=sys.stderr)
        if i % 50 == 0:
            print(f'{i + 1}/{len(todo)}', end='\r', flush=True, file=sys.stderr)
    print(f'Converted {ok} of {len(todo)} sounds to {os.path.abspath(a.out)}')


if __name__ == '__main__':
    main()
