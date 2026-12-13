"""Unified 3-pillar static portal generator: AnyTO engine, AnyFlip acrobatics, and AnyTask 3D tasks."""
from __future__ import annotations
import argparse, gzip, hashlib, io, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

ROOT, HERE = Path(__file__).resolve().parents[1], Path(__file__).resolve().parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
SRC, VENDOR = HERE / 'src', HERE / 'vendor'
PAGE = ('index.html', 'site.css', 'liquid-glass.js', 'shared/stage.js', 'tn.js', 'viewer.js', 'live.js', 'site.js', 'anymotion.svg', 'robots.txt')

from web.builders import (  # noqa: E402
    EXT_SPECS, FPS, UNITS, _quantize_ext, anyflip_inputs, anytask_inputs, anyto_inputs, b64, collect_anyflip, collect_anyflip_bench,
    collect_anytask, collect_anytask_meta, collect_anyto, decimate_mesh, heading, js, parse_id, quat_mat,
)

DECIMATE_FACES, ONNX_MODE = 0, 'int8'
HERO_SRC = ROOT / 'docs/anymotion_hero.png'
GH = 'https://github.com/fan-ziqi/anymotion'

def hero_image(src: Path = HERO_SRC):
    """White-studio hero banner -> web-sized WebP (served unframed; white blends into the page)."""
    if not src.is_file(): return None, None
    from PIL import Image
    im = Image.open(src).convert('RGB'); w, h = im.size
    if w > 2000: im = im.resize((2000, round(h * 2000 / w)), Image.Resampling.LANCZOS)
    buf = io.BytesIO(); im.save(buf, format='WEBP', quality=90, method=6)
    return buf.getvalue(), list(im.size)

def repo_links():
    blob = lambda rel: f'{GH}/blob/main/{rel}' if (ROOT / rel).is_file() else None
    return dict(github=GH, site='https://fan-ziqi.github.io/anymotion/', anyto=f'{GH}/tree/main/anyto', anyflip=f'{GH}/tree/main/anyflip', anytask=f'{GH}/tree/main/anytask',
                anytoBench=blob('anyto/BENCHMARK.md'), anyflipBench=blob('anyflip/BENCHMARK.md'), anytaskBench=blob('anytask/BENCHMARK.md'),
                anytoReadme=blob('anyto/README.md'), anyflipReadme=blob('anyflip/README.md'), anytaskReadme=blob('anytask/README.md'))

def write_file(path: Path, content: bytes):
    if path.is_file() and path.read_bytes() == content: return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f: f.write(content)
    os.chmod(f.name, 0o644); os.replace(f.name, path)

def _cutout_webp(raw_bytes: bytes, mode='thumb', fit_size=None, pad_frac=0.09) -> bytes:
    from PIL import Image
    from scipy import ndimage
    rgb = np.array(Image.open(io.BytesIO(raw_bytes)).convert('RGBA'), np.float32)[..., :3]; out_rgb = rgb.copy()
    cmin, chroma = rgb.min(-1), rgb.max(-1) - rgb.min(-1); lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    if mode == 'filmstrip':
        bg = (cmin >= 250.0) & (chroma <= 5.0); alpha = np.where(bg, 0.0, 1.0).astype(np.float32)
        gf = (np.abs(rgb[..., 0] - 241) <= 5) & (np.abs(rgb[..., 1] - 243) <= 5) & (np.abs(rgb[..., 2] - 246) <= 5)
        alpha[gf] = 0.55; out_rgb[gf] = [218, 222, 228]; sf = ndimage.binary_dilation(bg, iterations=1) & (~bg) & (~gf) & (cmin >= 205.0); lo_f, dv = 0.08, 55.0
    else:
        cand = ((cmin >= 232) & (chroma <= 9)) | ((cmin >= 246) & (chroma <= 14)); lbl, _ = ndimage.label(cand)
        bids = set(np.unique(np.concatenate([lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]]))) - {0}
        ext = (np.isin(lbl, list(bids)) if bids else np.zeros_like(cand)) | ((cmin >= 253) & (chroma <= 3)); alpha = np.ones(rgb.shape[:2], np.float32)
        sh_a = ndimage.gaussian_filter(np.where(ext, np.clip((252.0 - lum) / 36.0, 0.0, 0.32), 0.0), sigma=1.2)
        alpha[ext] = np.where(lum[ext] >= 252.5, 0.0, sh_a[ext]); out_rgb[ext] = [72, 80, 95]
        sf = ndimage.binary_dilation(ext, iterations=1) & (~ext) & (cmin >= 205) & (chroma <= 24); lo_f, dv = 0.12, 50.0
    if np.any(sf): fa = np.clip((255.0 - cmin[sf]) / dv, lo_f, 1.0); alpha[sf] = fa; out_rgb[sf] = np.clip((rgb[sf] - (1.0 - fa[:, None]) * 255.0) / fa[:, None], 0, 255)
    out = Image.fromarray(np.dstack([np.clip(np.round(out_rgb), 0, 255), np.clip(np.round(alpha * 255), 0, 255)]).astype(np.uint8), 'RGBA')
    if fit_size is not None and len((ys_xs := np.where(alpha >= 0.45))[1]):
        ys, xs = ys_xs; x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        px, pt, pb = max(4, int(round((x1 - x0) * 0.06))), max(4, int(round((y1 - y0) * 0.06))), max(6, int(round((y1 - y0) * 0.12)))
        crop = out.crop((max(0, x0 - px), max(0, y0 - pt), min(out.width, x1 + px), min(out.height, y1 + pb)))
        W, H = fit_size; sc = min(W * (1 - 2 * pad_frac) / crop.width, H * (1 - 2 * pad_frac) / crop.height)
        nw, nh = max(1, int(round(crop.width * sc))), max(1, int(round(crop.height * sc)))
        cv = Image.new('RGBA', (W, H), (0, 0, 0, 0)); cv.paste(crop.resize((nw, nh), Image.Resampling.LANCZOS), ((W - nw) // 2, int(round((H - nh) * 0.54)))); out = cv
    buf = io.BytesIO(); out.save(buf, format='WEBP', quality=92, method=6); return buf.getvalue()

def page_files(promo: Path | None, active_robots=None):
    files = {name: (SRC / name).read_bytes() for name in PAGE}; files['vendor/three/three.min.js'] = (VENDOR / 'three/three.min.js').read_bytes()
    for pkg in ('three', 'mujoco', 'ort'): files[f'vendor/{pkg}/LICENSE'] = (VENDOR / pkg / 'LICENSE').read_bytes()
    mj_js = (VENDOR / 'mujoco/mujoco.js').read_text().rstrip(); assert mj_js.endswith('export default loadMujoco;')
    mj_c = mj_js[:-len('export default loadMujoco;')].replace('import.meta.url', '"https://local.invalid/mujoco.js"') + '\nglobalThis.__loadMujoco=loadMujoco;\n'
    mj_w, ort_w = (VENDOR / 'mujoco/mujoco.wasm').read_bytes(), (VENDOR / 'ort/ort-wasm-simd-threaded.wasm').read_bytes()
    ort_mjs = (VENDOR / 'ort/ort-wasm-simd-threaded.mjs').read_text().replace('import.meta.url', '"https://local.invalid/ort-wasm-simd-threaded.mjs"')
    ort_l = (VENDOR / 'ort/ort.wasm.min.js').read_text() + '\nglobalThis.__ORT_MJS=' + js(ort_mjs) + ';\n'
    files.update({'vendor/mujoco.loader.js': mj_c.encode(), 'vendor/mujoco.wasm.gz': gzip.compress(mj_w, 9, mtime=0), 'vendor/ort.loader.js': ort_l.encode(),
                  'vendor/ort.wasm.gz': gzip.compress(ort_w, 9, mtime=0)})
    media = dict(video=False, poster=False, hero=False, heroPoster=False, heroImage=False, heroSize=None, chapters=[], thumbs={})
    hb, hs = hero_image()
    if hb: files['media/anymotion_hero.webp'] = hb; media['heroImage'], media['heroSize'] = 'media/anymotion_hero.webp', hs
    if promo and promo.is_dir():
        # Prefer the new 4-chapter AnyMotion trilogy film; gracefully fall back to legacy anyflip_promo.mp4 until re-rendered.
        for cands, key in (
            ((('anymotion_promo.mp4', 'media/anymotion_promo.mp4'), ('anyflip_promo.mp4', 'media/anyflip_promo.mp4')), 'video'),
            ((('anymotion_poster.jpg', 'media/anymotion_poster.jpg'), ('promo_poster.jpg', 'media/promo_poster.jpg')), 'poster'),
            ((('hero_montage.mp4', 'media/hero_montage.mp4'),), 'hero'),
            ((('hero_poster.jpg', 'media/hero_poster.jpg'),), 'heroPoster'),
        ):
            for src, dst in cands:
                if (promo / src).is_file():
                    files[dst] = (promo / src).read_bytes(); media[key] = dst; break
        if (promo / 'chapters.json').is_file(): media['chapters'] = json.loads((promo / 'chapters.json').read_text())
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        for p in sorted((promo / 'clips').glob('*__thumb.jpg')) if (promo / 'clips').is_dir() else ():
            rb = p.name.removesuffix('__thumb.jpg')
            if (active_robots and rb not in active_robots) or rb in media['thumbs']: continue
            files[f'media/thumbs/{rb}.webp'] = _cutout_webp(p.read_bytes(), 'thumb', (360, 270)); media['thumbs'][rb] = f'media/thumbs/{rb}.webp'
        if (promo / 'clips/manifest.json').is_file():
            for it in json.loads((promo / 'clips/manifest.json').read_text()):
                rb = it['robot']
                if (active_robots and rb not in active_robots) or rb in media['thumbs']: continue
                fr = subprocess.run([ff, '-loglevel', 'error', '-i', str(promo / 'clips' / it['video'].rsplit('/', 1)[-1]), '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', '-'], capture_output=True, check=True).stdout
                files[f'media/thumbs/{rb}.webp'] = _cutout_webp(fr, 'thumb', (360, 270)); media['thumbs'][rb] = f'media/thumbs/{rb}.webp'
    return files, media

def _build_fingerprint(robots, trackers, target_paths, promo, receipts, flagged, extensions, anyto_bench, bench_dir=None):
    h = hashlib.sha256(js([ONNX_MODE, DECIMATE_FACES, sorted(robots), sorted(trackers or {}), flagged]).encode())
    add_p = lambda p: (st := p.stat(), h.update(f'{p}:{st.st_mtime_ns}:{st.st_size}\n'.encode())) if p and p.is_file() else None
    for p in (Path(__file__), *(HERE / 'builders').glob('*.py'), *(SRC / nm for nm in PAGE), anyto_bench, HERO_SRC, *anyto_inputs(anyto_bench, bench_dir),
              *anyflip_inputs(bench_dir), *anytask_inputs(extensions), ROOT / 'outputs/baselines/tracking_summary.json',
              ROOT / 'paper/figures/library_stats.json', ROOT / 'paper/figures/ablation_stats.json',
              *(ROOT / f'{p_}/BENCHMARK.md' for p_ in ('anyto', 'anyflip', 'anytask'))): add_p(p)
    for nm, d in sorted(robots.items()):
        add_p(ROOT / f'assets/{nm}/robot.json'); add_p(ROOT / f'anyflip/configs/{nm}.json'); add_p(target_paths.get(nm))
        [add_p(p) for p in sorted(d.glob('*/receipt.json'))]
        if nm in (receipts or {}): [add_p(p) for p in sorted(receipts[nm].glob('*/receipt.json'))]
        if nm in (trackers or {}): [add_p(trackers[nm].joinpath(*sub)) for sub in (('rollouts', 'index.json'), ('web', 'policy_spec.json'), ('web', 'policy.onnx'), ('web', 'cpu_eval.json'), ('min_strict.json',), ('time.txt',), ('train_log.csv',))]
    if extensions and extensions.is_dir(): [add_p(extensions / cd / fn) for sp in EXT_SPECS for cd in sp['dirs'] for fn in ('receipt.json', sp['xml'], sp['npz'])]
    if promo and promo.is_dir(): [add_p(promo / fn) for fn in ('chapters.json', 'clips/manifest.json', 'filmstrips/manifest.json', 'anymotion_promo.mp4', 'anymotion_poster.jpg', 'anyflip_promo.mp4', 'promo_poster.jpg', 'chorus_66.mp4', 'hero_montage.mp4')]
    return h.hexdigest()

def _apply_build_hash(files: dict[str, bytes]) -> str:
    """Compute a deterministic content hash over built assets and stamp ?v=<hash> into page entry files."""
    h = hashlib.sha256()
    for nm in sorted(files):
        h.update(nm.encode('utf-8'))
        h.update(b'\0')
        h.update(files[nm])
    build_hash = h.hexdigest()[:10]
    token = build_hash.encode('ascii')
    for nm in ('index.html', 'site.js', 'live.js'):
        if nm in files:
            files[nm] = files[nm].replace(b'__BUILD_HASH__', token)
    return build_hash


def build(robots, trackers, target_paths, out: Path, promo=None, receipts=None, flagged=None, extensions=None, anyto_bench=None, use_cache=True, bench_dir=None):
    fp, cache_p = _build_fingerprint(robots, trackers, target_paths, promo, receipts, flagged, extensions, anyto_bench, bench_dir), out / '.build_cache.json'
    if use_cache and cache_p.is_file() and (c := json.loads(cache_p.read_text()))['fingerprint'] == fp and all((out / f).is_file() for f in c['files']): return c['summary_site']
    site, per_robot, clips, live, meshes = collect_anyflip(robots, trackers, target_paths, receipts, flagged, ONNX_MODE, DECIMATE_FACES)
    files, media = page_files(promo, active_robots=set(robots))
    ext_files, ext_items = collect_anytask(extensions); files.update(ext_files); files.update(live)
    bench = collect_anyflip_bench(bench_dir, site, trackers or {})
    tr_base_p = ROOT / 'outputs/baselines/tracking_summary.json'
    tr_base = json.loads(tr_base_p.read_text()) if tr_base_p.is_file() else None
    site.update(media=media, anyto=collect_anyto(anyto_bench, bench_dir), extensions=ext_items, extData={}, anyflipBench=bench,
                baselines=tr_base, anytask=collect_anytask_meta(extensions, ext_items), links=repo_links())
    for nm, blob in meshes.items(): files[f'data/{nm}.mesh'] = blob
    files['data/site.js'] = ('window.SiteData=' + js(site) + ';\n').encode()
    for nm, val in per_robot.items(): files[f'data/{nm}.js'] = ('SiteData.robots[' + js(nm) + ']=' + js(val) + ';\n').encode()
    for key, packed in clips.items(): files[f'clips/{key}.js'] = ('SiteData.clips[' + js(key) + ']=' + js(b64(packed)) + ';\n').encode()
    _apply_build_hash(files)
    for sub in ('data', 'clips', 'live', 'vendor', 'media', 'extensions', 'shared'):
        [old.unlink() for old in (list((out / sub).rglob('*')) if (out / sub).is_dir() else ()) if old.is_file() and old.relative_to(out).as_posix() not in files]
        for old_d in (sorted((out / sub).rglob('*'), key=lambda p: len(p.parts), reverse=True) if (out / sub).is_dir() else ()):
            if old_d.is_dir() and not any(old_d.iterdir()): old_d.rmdir()
    [old.unlink() for old in (out.glob('*') if out.is_dir() else ()) if old.is_file() and old.name not in files and old.name != '.build_cache.json']
    for nm, content in files.items(): write_file(out / nm, content)
    write_file(cache_p, json.dumps(dict(fingerprint=fp, files=sorted(files), summary_site=dict(summary=site['summary']))).encode())
    return site

def pairs(values, flag):
    out = {}
    for v in values:
        if '=' not in v: raise SystemExit(f'{flag} expects NAME=DIR, got {v!r}')
        k, p = v.split('=', 1); out[k] = (ROOT / p).resolve() if not os.path.isabs(p) else Path(p)
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for flag, kw in (('--robot', dict(action='append', required=True)), ('--tracker', dict(action='append', default=[])), ('--targets', dict(action='append', default=[])),
                     ('--receipts', dict(action='append', default=[])), ('--flagged', dict(type=Path)), ('--promo', dict(type=Path, default=ROOT / 'outputs/web/promo')),
                     ('--extensions', dict(type=Path, default=ROOT / 'outputs/anytask/tasks')), ('--benchmarks', dict(type=Path, default=ROOT / 'outputs/anyflip/benchmarks')), ('--anyto-bench', dict(type=Path, default=ROOT / 'outputs/anyto/bench/anyto_bench.json')),
                     ('--mesh-faces', dict(type=int, default=0)), ('--onnx', dict(choices=('fp16', 'int8'), default='int8')),
                     ('--out', dict(type=Path, default=ROOT / 'outputs/web/site')), ('--no-cache', dict(action='store_true'))):
        ap.add_argument(flag, **kw)
    args = ap.parse_args(); ONNX_MODE, DECIMATE_FACES = args.onnx, args.mesh_faces
    robots, trackers, target_paths = pairs(args.robot, '--robot'), pairs(args.tracker, '--tracker'), pairs(args.targets, '--targets')
    if u := set(trackers) - set(robots): raise SystemExit(f'--tracker without --robot: {sorted(u)}')
    if u := set(target_paths) - set(robots): raise SystemExit(f'--targets without --robot: {sorted(u)}')
    flagged = json.loads(args.flagged.read_text()) if args.flagged and args.flagged.is_file() else {}
    site = build(robots, trackers, target_paths, args.out.absolute(), args.promo, pairs(args.receipts, '--receipts'), flagged, args.extensions, args.anyto_bench, use_cache=not args.no_cache, bench_dir=args.benchmarks)
    for nm, s in site['summary'].items():
        t, st = s['tracker'], s['study'] or {}
        print(f"{s['name']}: TO kept {st.get('kept')}/{st.get('tasks')} (converged {st.get('converged')}, flagged {st.get('flagged')})" + (f", tracker {t['run']} {t['success']}/{t['clips']} strict, live {(s.get('live') or {}).get('clips', 0)} clips" if t else ', no tracker'))
    print(f'site -> {args.out}')
