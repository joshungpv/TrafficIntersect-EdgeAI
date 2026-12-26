"""``tie`` command line.

Local commands (no server needed):
    tie serve                 start the API + Web UI
    tie run VIDEO             run the pipeline on a file / RTSP / USB, write alerts and an annotated video
    tie infer IMAGE...        detect objects in images
    tie bench                 measure detector / ConflictNet latency
    tie models list|check|dummy
    tie config show|validate
    tie calibrate             compute the homography from point pairs
    tie gen-video OUT         write the synthetic intersection video

Remote commands (talk to a running server, --server or $TIE_SERVER):
    tie status | alerts | source | reload | set | watch
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import __version__

# ---------------------------------------------------------------- output helpers
_TTY = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if _TTY else s


def green(s):
    return _c("32", s)


def red(s):
    return _c("31", s)


def yellow(s):
    return _c("33", s)


def bold(s):
    return _c("1", s)


def dim(s):
    return _c("2", s)


def out_json(data) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2, default=str))


def table(rows: list[list], headers: list[str]) -> str:
    rows = [[str(c) for c in r] for r in rows]
    widths = [max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(headers)]
    line = "  ".join(bold(h.ljust(w)) for h, w in zip(headers, widths))
    body = ["  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows]
    return "\n".join([line, *body])


def fmt_alert(a: dict) -> str:
    lvl = red("CRITICAL") if a["level"] == "critical" else yellow("WARNING ")
    objs = "/".join(o["cls"] for o in a.get("objects", []))
    return (f"{a['ts'][11:23]}  {lvl}  #{a['track_ids'][0]} <-> #{a['track_ids'][1]}  {objs:<14} "
            f"score {a['score']:.2f}  TTC {a['ttc_s']:.2f}s  dmin {a['min_distance_m']:.2f}m  frame {a['frame_id']}")


def die(msg: str, code: int = 1):
    print(red("error: ") + msg, file=sys.stderr)
    sys.exit(code)


# ---------------------------------------------------------------- config helpers
def _load_cfg(args) -> dict:
    from .config import load_config

    cfg = load_config(args.config)
    for item in getattr(args, "set", None) or []:
        if "=" not in item:
            die(f"--set expects section.key=value, got {item!r}")
        key, raw = item.split("=", 1)
        import yaml

        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def _source_from_arg(src: str, kind: str | None) -> dict:
    if kind:
        return {"type": kind, "uri": src}
    if src.startswith(("rtsp://", "rtsps://")):
        return {"type": "rtsp", "uri": src}
    if src.isdigit() or src.startswith("/dev/video"):
        return {"type": "usb", "uri": src}
    return {"type": "file", "uri": src}


# ---------------------------------------------------------------- local commands
def cmd_serve(args):
    import uvicorn

    if args.config:
        os.environ["TIE_CONFIG"] = args.config
    uvicorn.run("tie.main:app_factory", factory=True, host=args.host, port=args.port, log_level=args.log_level)


def cmd_run(args):
    import cv2

    from .alerts import AlertManager
    from .pipeline import ModelBundle, PipelineCore
    from .render import draw_result
    from .sources import open_capture

    cfg = _load_cfg(args)
    src = _source_from_arg(args.source, args.type)
    if src["type"] == "file" and not Path(src["uri"]).exists():
        die(f"video not found: {src['uri']}")
    if args.alerts_dir:
        cfg["alerts"]["jsonl_dir"] = args.alerts_dir
    models = ModelBundle(cfg)
    alerts = AlertManager(cfg["alerts"], cfg["conflict"])
    core = PipelineCore(cfg, models, alerts)
    cap = open_capture(src["type"], src["uri"], cfg["source"])
    if not cap.isOpened():
        die(f"cannot open {src['type']} source {src['uri']}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fps = fps if 1 <= fps <= 240 else 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if src["type"] == "file" else 0
    stride = max(1, round(fps / args.fps)) if args.fps else 1
    writer = None
    info = models.info()
    if not args.json:
        print(bold("TrafficIntersect-EdgeAI run"), dim(f"v{__version__}"))
        print(f"  source    {src['type']}  {src['uri']}  ({fps:.1f} fps{', ' + str(total) + ' frames' if total else ''})")
        print(f"  detector  {info['detector'].get('backend')}  {info['detector'].get('model_path') or ''}")
        print(f"  conflict  {info['conflict'].get('backend')}  {info['conflict'].get('model_path') or ''}")
        print(f"  alerts    {alerts.dir}")
        print()
    n = processed = 0
    lat_sum = 0.0
    all_alerts = []
    t_start = time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            if (n - 1) % stride:
                continue
            media_ts = (n - 1) / fps if src["type"] == "file" else time.time()
            wall = t_start + media_ts if src["type"] == "file" else time.time()
            res = core.process(frame, media_ts, wall, source=src["uri"])
            processed += 1
            lat_sum += res["latency_ms"]["total"]
            for a in res["alerts"]:
                all_alerts.append(a)
                if args.json:
                    print(json.dumps(a, ensure_ascii=False))
                else:
                    print(fmt_alert(a))
            if args.out:
                if writer is None:
                    h, w = frame.shape[:2]
                    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (w, h))
                writer.write(draw_result(frame, res))
            if not args.json and _TTY and processed % 10 == 0:
                pct = f"{100 * n / total:5.1f}%" if total else ""
                sys.stdout.write(dim(f"\r  frame {n}{'/' + str(total) if total else ''} {pct}  "
                                     f"{lat_sum / processed:.1f} ms/frame  {len(all_alerts)} alerts") + "\r")
                sys.stdout.flush()
            if args.max_frames and processed >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if writer:
            writer.release()
    elapsed = time.time() - t_start
    summary = {
        "frames_read": n, "frames_processed": processed, "alerts": len(all_alerts),
        "critical": sum(a["level"] == "critical" for a in all_alerts),
        "avg_latency_ms": round(lat_sum / processed, 2) if processed else None,
        "throughput_fps": round(processed / elapsed, 1) if elapsed > 0 else None,
        "alerts_file": str(alerts.path_for(t_start)) if all_alerts else None,
        "annotated_video": args.out,
    }
    if args.json:
        print(json.dumps({"summary": summary}, ensure_ascii=False))
    else:
        print(" " * 80 + "\r", end="")
        print()
        print(bold("Summary"))
        for k, v in summary.items():
            print(f"  {k:<18} {v}")


def cmd_infer(args):
    import cv2

    from .detector import build_detector
    from .render import draw_detections

    cfg = _load_cfg(args)
    det = build_detector(cfg["detector"], cfg.get("qnn"))
    if det.name == "motion":
        print(yellow("warning: no detector model found, the motion detector needs a video, not single images"), file=sys.stderr)
    results = []
    for path in args.images:
        img = cv2.imread(path)
        if img is None:
            die(f"cannot read image {path}")
        t0 = time.perf_counter()
        dets = det.detect(img)
        ms = (time.perf_counter() - t0) * 1000
        results.append({"image": path, "latency_ms": round(ms, 1), "detections": [
            {"cls": d.cls_name, "score": round(d.score, 3), "bbox": [round(v, 1) for v in d.bbox]} for d in dets]})
        if args.out:
            Path(args.out).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(Path(args.out) / Path(path).name), draw_detections(img, dets))
    if args.json:
        out_json(results)
        return
    for r in results:
        print(bold(r["image"]), dim(f"{r['latency_ms']} ms, {len(r['detections'])} objects"))
        if r["detections"]:
            print(table([[d["cls"], f"{d['score']:.2f}", d["bbox"]] for d in r["detections"]], ["class", "score", "bbox x1,y1,x2,y2"]))
        print()


def cmd_bench(args):
    import numpy as np

    from .conflict import NUM_FEATURES, build_scorer
    from .detector import build_detector

    cfg = _load_cfg(args)
    det = build_detector(cfg["detector"], cfg.get("qnn"))
    scorer = build_scorer(cfg["conflict"], cfg.get("qnn"))
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (args.height, args.width, 3), dtype=np.uint8)
    feats = rng.normal(size=(args.pairs, NUM_FEATURES)).astype(np.float32)

    def timeit(fn, runs, warmup):
        for _ in range(warmup):
            fn()
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000)
        ts.sort()
        return {"mean_ms": round(sum(ts) / len(ts), 2), "p50_ms": round(ts[len(ts) // 2], 2),
                "p90_ms": round(ts[int(len(ts) * 0.9) - 1], 2), "min_ms": round(ts[0], 2)}

    res = {
        "detector": {"backend": det.name, **timeit(lambda: det.detect(frame), args.runs, args.warmup)},
        "conflict": {"backend": scorer.name, "pairs": args.pairs, **timeit(lambda: scorer.score(feats), args.runs, args.warmup)},
    }
    if args.json:
        out_json(res)
        return
    print(bold("Benchmark"), dim(f"frame {args.width}x{args.height}, {args.runs} runs, {args.warmup} warmup"))
    print(table([[k, v["backend"], v["mean_ms"], v["p50_ms"], v["p90_ms"], v["min_ms"]] for k, v in res.items()],
                ["stage", "backend", "mean ms", "p50", "p90", "min"]))
    print(dim(f"\n  ~{1000 / max(res['detector']['mean_ms'], 1e-3):.0f} fps for the detector alone"))


def cmd_models(args):
    cfg = _load_cfg(args)
    mdir = Path(cfg["models"]["dir"])
    if args.models_cmd == "list":
        files = sorted(p for p in mdir.glob("*") if p.is_file()) if mdir.is_dir() else []
        rows = [[p.name, f"{p.stat().st_size / 1e6:.2f} MB", time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))] for p in files]
        if args.json:
            out_json([{"name": r[0], "size": r[1], "modified": r[2]} for r in rows])
        else:
            print(bold(f"{mdir}"))
            print(table(rows, ["file", "size", "modified"]) if rows else dim("  (empty)"))
            print(dim(f"\n  detector model: {cfg['detector']['model_path']}\n  conflict model: {cfg['conflict']['model_path']}"))
        return
    if args.models_cmd == "check":
        from .backends import ort_available_providers
        from .pipeline import ModelBundle

        if args.detector:
            cfg["detector"]["model_path"] = args.detector
            cfg["detector"]["backend"] = args.backend or "auto"
        if args.conflict:
            cfg["conflict"]["model_path"] = args.conflict
            cfg["conflict"]["backend"] = args.backend or "auto"
        try:
            bundle = ModelBundle(cfg)
        except Exception as exc:
            die(f"model check failed: {exc}")
        import numpy as np

        from .conflict import NUM_FEATURES

        bundle.detector.detect(np.zeros((720, 1280, 3), np.uint8))
        bundle.scorer.score(np.zeros((2, NUM_FEATURES), np.float32))
        info = bundle.info()
        info["onnxruntime_providers"] = ort_available_providers()
        if args.json:
            out_json(info)
            return
        print(green("OK") + "  both models load and run")
        for k in ("detector", "conflict"):
            i = info[k]
            print(f"  {k:<9} {i.get('backend')}  {i.get('model_path') or ''}")
            if "input" in i:
                print(dim(f"            input {i['input']['shape']} {i['input']['type']}  outputs {[o['shape'] for o in i['outputs']]}"))
            if i.get("providers"):
                print(dim(f"            providers {i['providers']}"))
        print(dim(f"  available onnxruntime providers: {info['onnxruntime_providers']}"))
        return
    if args.models_cmd == "dummy":
        from .dummy_models import make_conflictnet_onnx, make_yolo_e2e_onnx

        out = args.output or str(mdir / ("conflictnet.onnx" if args.kind == "conflictnet" else "yolo_dummy.onnx"))
        p = make_conflictnet_onnx(out, args.fixed_batch) if args.kind == "conflictnet" else make_yolo_e2e_onnx(out)
        print(green("wrote ") + str(p))


def cmd_config(args):
    cfg = _load_cfg(args)
    if args.config_cmd == "show":
        data = cfg.get(args.section, {}) if args.section else cfg
        if args.json:
            out_json(data)
        else:
            import yaml

            print(yaml.safe_dump(data, sort_keys=False, allow_unicode=True).rstrip())
        return
    # validate
    from .backends import resolve_backend
    from .homography import Homography

    checks = []

    def check(name, fn):
        try:
            detail = fn()
            checks.append((name, True, detail or ""))
        except Exception as exc:
            checks.append((name, False, str(exc)))

    def source():
        s = cfg["source"]
        if s["type"] not in ("file", "rtsp", "usb"):
            raise ValueError(f"type must be file, rtsp or usb, got {s['type']!r}")
        if s["type"] == "file" and not Path(s["uri"]).exists():
            if not s.get("generate_if_missing"):
                raise FileNotFoundError(f"video not found: {s['uri']}")
            return f"file {s['uri']}  (missing, a synthetic video will be generated)"
        return f"{s['type']} {s['uri']}"

    check("source", source)
    check("detector", lambda: f"{resolve_backend(cfg['detector']['backend'], cfg['detector']['model_path'], 'motion')}  {cfg['detector']['model_path']}"
          + ("" if Path(cfg["detector"]["model_path"]).exists() else "  (not found, motion fallback)"))
    check("conflict", lambda: f"{resolve_backend(cfg['conflict']['backend'], cfg['conflict']['model_path'], 'heuristic')}  {cfg['conflict']['model_path']}"
          + ("" if Path(cfg["conflict"]["model_path"]).exists() else "  (not found, heuristic fallback)"))
    check("homography", lambda: "calibrated" if Homography(cfg["homography"]).calibrated else f"flat scale {cfg['homography']['meters_per_pixel']} m/px")

    def alerts_dir():
        d = Path(cfg["alerts"]["jsonl_dir"])
        d.mkdir(parents=True, exist_ok=True)
        if not os.access(d, os.W_OK):
            raise PermissionError(f"{d} not writable")
        return str(d)

    check("alerts", alerts_dir)
    ok = all(c[1] for c in checks)
    if args.json:
        out_json({"ok": ok, "checks": [{"name": n, "ok": o, "detail": d} for n, o, d in checks]})
    else:
        for n, o, d in checks:
            print(f"  {green('✓') if o else red('✗')} {n:<11} {d}")
    sys.exit(0 if ok else 1)


def cmd_calibrate(args):
    import numpy as np
    import yaml

    from .homography import Homography

    def parse(s):
        return [[float(v) for v in p.split(",")] for p in s.replace(" ", "").split(";") if p]

    img, world = parse(args.image_points), parse(args.world_points)
    if len(img) < 4 or len(img) != len(world):
        die("need at least 4 image points and the same number of world points")
    h = Homography({"image_points": img, "world_points": world})
    proj = h.project(img)
    err = np.linalg.norm(proj - np.asarray(world), axis=1)
    if args.json:
        out_json({"H": h.info()["H"], "reprojection_error_m": err.round(4).tolist()})
        return
    print(bold("Homography"), dim("(pixel -> meters)"))
    print(table([[f"{u:.0f},{v:.0f}", f"{x:.2f},{y:.2f}", f"{p[0]:.2f},{p[1]:.2f}", f"{e:.3f}"]
                 for (u, v), (x, y), p, e in zip(img, world, proj, err)], ["image px", "world m", "projected", "err m"]))
    print(f"\n  mean error {err.mean():.3f} m, max {err.max():.3f} m")
    for t in args.test or []:
        u, v = (float(x) for x in t.split(","))
        print(f"  test {u:.0f},{v:.0f} -> {h.project_one(u, v)}")
    print(bold("\nPaste into config/config.yaml:"))
    print(yaml.safe_dump({"homography": {"image_points": img, "world_points": world}}, default_flow_style=None).rstrip())


def cmd_gen_video(args):
    from .synth import generate

    p = generate(args.output, args.seconds, args.fps)
    print(green("wrote ") + str(p))


# ---------------------------------------------------------------- remote commands
def _server(args) -> str:
    return (args.server or os.environ.get("TIE_SERVER") or "http://localhost:8000").rstrip("/")


def api(args, method: str, path: str, body: dict | None = None):
    url = _server(args) + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as r:
            return json.loads(r.read().decode() or "null")
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read().decode()).get("detail")
        except Exception:
            detail = e.reason
        die(f"{method} {path} -> HTTP {e.code}: {detail}")
    except urllib.error.URLError as e:
        die(f"cannot reach {url}: {e.reason} (is the server running? set --server or TIE_SERVER)")


def cmd_status(args):
    h = api(args, "GET", "/api/health")
    if args.json:
        out_json(h)
        return
    st = h["status"]
    print(bold("TrafficIntersect-EdgeAI"), dim(f"v{h['version']} at {_server(args)}"), " ", green(st.upper()) if st == "ok" else yellow(st.upper()))
    s = h.get("source") or {}
    print(f"  source     {s.get('type')}  {s.get('uri')}  [{s.get('status')}]  {s.get('size')}  {s.get('fps')} fps")
    if s.get("error"):
        print(red(f"             {s['error']}"))
    print(f"  models     detector={h['models']['detector']}  conflict={h['models']['conflict']}")
    st = h["stats"]
    print(f"  pipeline   {st['fps']} fps  {st['frames_processed']} frames  uptime {st['uptime_s']}s")
    if st.get("last_latency_ms"):
        lat = st["last_latency_ms"]
        print(f"  latency    total {lat['total']} ms  (detector {lat['detector']}, tracker {lat['tracker']}, conflict {lat['conflict']})")
    print(f"  alerts     {st['alerts_total']} total")
    print(dim(f"  onnxruntime providers: {', '.join(h['onnxruntime_providers'])}"))
    if st.get("last_error"):
        print(red(f"  last error: {st['last_error']}"))


def cmd_alerts(args):
    q = {"limit": args.limit}
    if args.level:
        q["level"] = args.level
    res = api(args, "GET", "/api/alerts?" + urllib.parse.urlencode(q))
    items = list(reversed(res["alerts"]))
    for a in items:
        print(json.dumps(a, ensure_ascii=False) if args.json else fmt_alert(a))
    if not items and not args.json and not args.follow:
        print(dim("no alerts yet"))
    if not args.follow:
        return
    since = items[-1]["epoch"] if items else time.time()
    try:
        while True:
            time.sleep(args.interval)
            q = {"limit": 1000, "since": since}
            if args.level:
                q["level"] = args.level
            new = list(reversed(api(args, "GET", "/api/alerts?" + urllib.parse.urlencode(q))["alerts"]))
            for a in new:
                print(json.dumps(a, ensure_ascii=False) if args.json else fmt_alert(a), flush=True)
                since = max(since, a["epoch"])
    except KeyboardInterrupt:
        pass


def cmd_source(args):
    if args.source_cmd == "set":
        body = _source_from_arg(args.uri, args.type)
        if args.no_loop:
            body["loop"] = False
        res = api(args, "POST", "/api/source", body)
    else:
        res = api(args, "GET", "/api/source")
    if args.json:
        out_json(res)
    else:
        print(f"{res.get('type')}  {res.get('uri')}  [{res.get('status')}]" + (red(f"  {res['error']}") if res.get("error") else ""))


def cmd_reload(args):
    res = api(args, "POST", "/api/models/reload")
    if args.json:
        out_json(res)
    else:
        print(green("reloaded") + f"  detector={res['detector'].get('backend')} {res['detector'].get('model_path') or ''}"
              f"  conflict={res['conflict'].get('backend')} {res['conflict'].get('model_path') or ''}")


def cmd_set(args):
    import yaml

    values = {}
    for kv in args.values:
        if "=" not in kv:
            die(f"expected key=value, got {kv!r}")
        k, v = kv.split("=", 1)
        values[k] = yaml.safe_load(v)
    res = api(args, "PATCH", "/api/config", {"section": args.section, "values": values})
    out_json(res) if args.json else print(green("updated ") + args.section + " " + json.dumps(res))


def cmd_watch(args):
    import asyncio

    try:
        import websockets
    except ImportError:
        die("the 'websockets' package is required for watch")
    url = _server(args).replace("http://", "ws://").replace("https://", "wss://") + "/ws/infer"

    async def run():
        try:  # websockets >= 15 reads proxy settings from the environment; a local server needs none
            conn = websockets.connect(url, max_size=None, proxy=None)
        except TypeError:
            conn = websockets.connect(url, max_size=None)
        async with conn as ws:
            last_print = 0.0
            async for raw in ws:
                m = json.loads(raw)
                if m.get("type") != "result":
                    continue
                for a in m["alerts"]:
                    print(json.dumps(a, ensure_ascii=False) if args.json else fmt_alert(a), flush=True)
                if not args.json and time.time() - last_print >= args.interval:
                    last_print = time.time()
                    print(dim(f"frame {m['frame_id']}  {m['fps']} fps  {m['latency_ms']['total']} ms  "
                              f"{len(m['tracks'])} tracks  {len(m['conflicts'])} conflicts"), flush=True)

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass
    except OSError as e:
        die(f"cannot connect to {url}: {e}")


# ---------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tie", description="TrafficIntersect-EdgeAI: early collision warning on edge devices.",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("--version", action="version", version=f"tie {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="machine-readable output")
    local = argparse.ArgumentParser(add_help=False, parents=[common])
    local.add_argument("-c", "--config", default=os.environ.get("TIE_CONFIG", "/config/config.yaml"), help="config file (default: $TIE_CONFIG or /config/config.yaml)")
    local.add_argument("--set", action="append", metavar="SECTION.KEY=VALUE", help="override a config value, repeatable")
    remote = argparse.ArgumentParser(add_help=False, parents=[common])
    remote.add_argument("-s", "--server", help="server URL (default: $TIE_SERVER or http://localhost:8000)")
    remote.add_argument("--timeout", type=float, default=30)
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    s = sub.add_parser("serve", parents=[local], help="start the API server and Web UI")
    s.add_argument("--host", default=os.environ.get("TIE_HOST", "0.0.0.0"))
    s.add_argument("--port", type=int, default=int(os.environ.get("TIE_PORT", "8000")))
    s.add_argument("--log-level", default="info")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("run", parents=[local], help="process a video, RTSP stream or camera without the server")
    s.add_argument("source", help="video file, rtsp://... URL, or camera index / /dev/videoN")
    s.add_argument("--type", choices=["file", "rtsp", "usb"], help="force the source type")
    s.add_argument("-o", "--out", help="write an annotated MP4 here")
    s.add_argument("--alerts-dir", help="write alerts-YYYYMMDD.jsonl here (default from config)")
    s.add_argument("--fps", type=float, help="process at most this many frames per second of video")
    s.add_argument("--max-frames", type=int, help="stop after this many processed frames")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("infer", parents=[local], help="detect objects in one or more images")
    s.add_argument("images", nargs="+")
    s.add_argument("-o", "--out", help="folder for annotated images")
    s.set_defaults(fn=cmd_infer)

    s = sub.add_parser("bench", parents=[local], help="measure model latency on this machine")
    s.add_argument("--runs", type=int, default=50)
    s.add_argument("--warmup", type=int, default=5)
    s.add_argument("--width", type=int, default=1920)
    s.add_argument("--height", type=int, default=1080)
    s.add_argument("--pairs", type=int, default=16, help="track pairs per ConflictNet call")
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("models", parents=[local], help="list, check or create models")
    msub = s.add_subparsers(dest="models_cmd", required=True, metavar="ACTION")
    msub.add_parser("list", parents=[local], help="files in the models folder")
    m = msub.add_parser("check", parents=[local], help="load and run the configured (or given) models")
    m.add_argument("--detector", help="detector .onnx to check instead of the configured one")
    m.add_argument("--conflict", help="ConflictNet .onnx to check instead of the configured one")
    m.add_argument("--backend", choices=["onnx", "qnn"], help="backend for --detector/--conflict")
    m = msub.add_parser("dummy", parents=[local], help="write a small test ONNX model")
    m.add_argument("kind", choices=["conflictnet", "yolo_e2e"])
    m.add_argument("-o", "--output")
    m.add_argument("--fixed-batch", type=int)
    s.set_defaults(fn=cmd_models)

    s = sub.add_parser("config", parents=[local], help="show or validate the configuration")
    csub = s.add_subparsers(dest="config_cmd", required=True, metavar="ACTION")
    c = csub.add_parser("show", parents=[local], help="print the effective config (file + env overrides)")
    c.add_argument("section", nargs="?")
    csub.add_parser("validate", parents=[local], help="check source, models, homography and alerts folder")
    s.set_defaults(fn=cmd_config)

    s = sub.add_parser("calibrate", parents=[common], help="compute the homography from >= 4 point pairs")
    s.add_argument("--image-points", required=True, help='pixel points "u,v;u,v;..."')
    s.add_argument("--world-points", required=True, help='ground points in meters "x,y;x,y;..."')
    s.add_argument("--test", action="append", help='project a pixel "u,v", repeatable')
    s.set_defaults(fn=cmd_calibrate)

    s = sub.add_parser("gen-video", help="write the synthetic intersection test video")
    s.add_argument("output")
    s.add_argument("--seconds", type=float, default=20)
    s.add_argument("--fps", type=int, default=25)
    s.set_defaults(fn=cmd_gen_video)

    s = sub.add_parser("status", parents=[remote], help="server health, source, models and stats")
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("alerts", parents=[remote], help="recent alerts; -f to follow")
    s.add_argument("-n", "--limit", type=int, default=20)
    s.add_argument("--level", choices=["warning", "critical"])
    s.add_argument("-f", "--follow", action="store_true")
    s.add_argument("--interval", type=float, default=1.0)
    s.set_defaults(fn=cmd_alerts)

    s = sub.add_parser("source", parents=[remote], help="show or switch the server's video source")
    ssub = s.add_subparsers(dest="source_cmd", metavar="ACTION")
    ssub.add_parser("get", parents=[remote])
    st = ssub.add_parser("set", parents=[remote])
    st.add_argument("uri", help="file path in the container, rtsp://..., or camera index")
    st.add_argument("--type", choices=["file", "rtsp", "usb"])
    st.add_argument("--no-loop", action="store_true")
    s.set_defaults(fn=cmd_source, source_cmd="get")

    s = sub.add_parser("reload", parents=[remote], help="reload models on the server")
    s.set_defaults(fn=cmd_reload)

    s = sub.add_parser("set", parents=[remote], help="change thresholds at runtime, e.g. tie set conflict threshold=0.5")
    s.add_argument("section", choices=["detector", "conflict", "pipeline"])
    s.add_argument("values", nargs="+", metavar="KEY=VALUE")
    s.set_defaults(fn=cmd_set)

    s = sub.add_parser("watch", parents=[remote], help="follow the live stream: alerts and per-second stats")
    s.add_argument("--interval", type=float, default=1.0)
    s.set_defaults(fn=cmd_watch)
    return p


def main(argv: list[str] | None = None):
    args = build_parser().parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
