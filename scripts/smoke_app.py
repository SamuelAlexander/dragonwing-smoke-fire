#!/usr/bin/env python3
"""Smoke and fire watch on the IQ-9075 with the QIM SDK (IMSDK) Python API.

Runs inside the QIM SDK 2.1 container. Every heavy stage is a native IMSDK element:

    file -> qtdemux -> h264parse -> v4l2h264dec -> tee -+-> queue ------------> qtivcomposer -> encode
                                                        |                       ^ (GPU blend)
                                                        +-> qtimlvconverter     |
                                                            -> qtimltflite (NPU, our D-Fire YOLOX)
                                                            -> qtimlpostprocess module=yolov8
                                                            -> appsink ==> Python ==> appsrc (overlay)

Python reads the boxes (a few hundred bytes per frame), runs the zone and
persistence rule (fire_rules.py) and draws a transparent overlay layer (hud.py);
qtivcomposer blends it onto the video on the GPU. `--overlay native` lets IMSDK's
qtivoverlay draw its standard boxes instead (qtimetamux + qtivoverlay).

There is no tracker: smoke is diffuse and often scores 0.3-0.5, and ByteTrack only
starts tracks from confident boxes, so it would drop much of it. The rule works on
per-zone presence over time, which needs no identities.

Outputs: the annotated MP4; in --events: events.jsonl (suspect, alert, clear,
dismissed), one JSON plus one JPEG snapshot per alert, and frames.jsonl with every
frame's boxes and zone state (the timeline and replay input). --mqtt publishes each
event and a once-a-second status message through IMSDK's qtimsgpub.

    python3 scripts/smoke_app.py --input clip.mp4 --output out.mp4 --events results/run1 \
        --model models/dfire_s640/dfire_s640_w8a8.tflite --zone "Bench" 0.1,0.3,0.9,0.3,0.9,1,0.1,1 --mqtt 127.0.0.1
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
import time
import traceback

import gi
gi.require_version("Gst", "1.0")
gi.require_version("GstVideo", "1.0")
from gi.repository import Gst, GstVideo  # noqa: E402

from qimsdk import (AppSink, AppSrc, Buffer, ImsdkGstLogMode, ImsdkLogLevel, Pipeline,  # noqa: E402
                    SetImsdkGstLogMode, SetImsdkLogLevel, TextFilter, VideoFilter)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hud as hudmod  # noqa: E402
import imsdk_meta as meta  # noqa: E402
from fire_rules import Config, Det, FireMonitor, zone_view  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QNN_DELEGATE = "QNNExternalDelegate,backend_type=htp;"


def write_jpeg(buf: Gst.Buffer, caps: Gst.Caps, path: str) -> bool:
    """Write an overlaid NV12 frame (hardware buffers may be padded) as a JPEG."""
    import cv2
    import numpy as np
    info = GstVideo.VideoInfo.new_from_caps(caps)
    w, h = info.width, info.height
    strides, offsets = list(info.stride[:2]), list(info.offset[:2])
    vm = GstVideo.buffer_get_video_meta(buf)
    if vm is not None:
        strides, offsets = list(vm.stride[:2]), list(vm.offset[:2])
    ok, mi = buf.map(Gst.MapFlags.READ)
    if not ok:
        return False
    try:
        d = np.frombuffer(mi.data, np.uint8)
        y = d[offsets[0]:offsets[0] + strides[0] * h].reshape(h, strides[0])[:, :w]
        uv = d[offsets[1]:offsets[1] + strides[1] * (h // 2)].reshape(h // 2, strides[1])[:, :w]
        bgr = cv2.cvtColor(np.vstack([y, uv]), cv2.COLOR_YUV2BGR_NV12)
    finally:
        buf.unmap(mi)
    return bool(cv2.imwrite(path, bgr, [cv2.IMWRITE_JPEG_QUALITY, 90]))


class Snapper:
    """Pad probe after the overlay: idle until asked, then saves one frame. (A tee
    there would change buffer allocation and break the overlay; see the luggage guide.)"""

    DELAY_NS = 300_000_000

    def __init__(self, pad: Gst.Pad):
        self.pad = pad
        self.pending: list[tuple[int, str]] = []
        pad.add_probe(Gst.PadProbeType.BUFFER, self._probe)

    def request(self, pts_ns: int, path: str) -> None:
        self.pending.append((pts_ns + self.DELAY_NS, path))

    def _probe(self, pad, info):
        if self.pending:
            buf = info.get_buffer()
            for item in [p for p in self.pending if buf.pts >= p[0]]:
                self.pending.remove(item)
                try:
                    write_jpeg(buf, pad.get_current_caps(), item[1])
                except Exception:
                    traceback.print_exc()
        return Gst.PadProbeReturn.OK


class EventWriter:
    def __init__(self, outdir: str | None, source: str, camera: str):
        self.outdir, self.source, self.camera = outdir, source, camera
        self.snapper: Snapper | None = None
        self.mqtt = None              # (qtimsgpub element, topic prefix)
        self.last_status = None
        self.count = 0
        self.f = self.frames = None
        if outdir:
            os.makedirs(outdir, exist_ok=True)
            self.f = open(os.path.join(outdir, "events.jsonl"), "w")
            self.frames = open(os.path.join(outdir, "frames.jsonl"), "w")

    def handle(self, events: list[dict], frame_idx: int, pts_ns: int) -> None:
        for e in events:
            e.update(source=self.source, camera=self.camera, frame=frame_idx)
            msg = json.dumps(e)
            print("EVENT", msg, flush=True)
            if self.mqtt:
                element, prefix = self.mqtt
                element.emit("add-publish", f"{prefix}/events", msg)
            if not self.f:
                continue
            self.f.write(msg + "\n")
            self.f.flush()
            if e["event"] == "alert":
                self.count += 1
                stem = f"alert_{self.count:02d}_{e['cause']}_{re.sub(r'[^a-z0-9]+', '-', e['zone'].lower())}"
                e["snapshot"] = stem + ".jpg"
                with open(os.path.join(self.outdir, stem + ".json"), "w") as jf:
                    json.dump(e, jf, indent=2)
                if self.snapper:
                    self.snapper.request(pts_ns, os.path.join(self.outdir, stem + ".jpg"))

    def frame(self, record: dict) -> None:
        if self.frames:
            self.frames.write(json.dumps(record) + "\n")

    def status(self, t: float, zones: list[dict]) -> None:
        if not self.mqtt or (self.last_status is not None and t - self.last_status < 1.0):
            return
        self.last_status = t
        element, prefix = self.mqtt
        element.emit("add-publish", f"{prefix}/status", json.dumps(
            {"camera": self.camera, "t": round(t, 2),
             "zones": [{k: z[k] for k in ("name", "state", "cause", "secs")} for z in zones]}))

    def close(self) -> None:
        for f in (self.f, self.frames):
            if f:
                f.close()


class MetadataBridge:
    """appsink callback: parse -> rule -> overlay layer (or metadata) -> appsrc, one per frame."""

    def __init__(self, appsrc, monitor: FireMonitor, writer: EventWriter, hud=None):
        self.appsrc, self.monitor, self.writer, self.hud = appsrc, monitor, writer, hud
        self.frames = 0
        self.render_ms = 0.0

    def __call__(self, buf: Buffer) -> None:
        try:
            self._handle(buf)
        except Exception:
            traceback.print_exc()
            raw = buf.get_raw_buffer()
            data = bytes(self.hud.w * self.hud.h * 4) if self.hud else raw.extract_dup(0, raw.get_size())
            self._push(data, raw)

    def _push(self, data: bytes, raw) -> None:
        gb = Gst.Buffer.new_wrapped(data)
        gb.pts, gb.duration = raw.pts, raw.duration
        self.appsrc.push_buffer(Buffer(gst_buffer=gb))

    def scene(self, t, dets):
        cfg = self.monitor.cfg
        zones = []
        for z in self.monitor.zones:
            zones.append(dict(zone_view(z, t), poly=z.poly,
                              full_frame=z.poly == [(0, 0), (1, 0), (1, 1), (0, 1)]))
        from fire_rules import overlap
        out = []
        for d in dets:
            level = cfg.fire_conf if d.label == "fire" else cfg.smoke_conf
            inside = [zz for zz, z in zip(zones, self.monitor.zones)
                      if overlap(d.box, z.poly) >= cfg.min_overlap]
            counted = d.score >= level and bool(inside)
            zstate = max((zz["state"] for zz in inside), key=["clear", "counting", "alert"].index,
                         default="clear")
            out.append({"label": d.label, "score": d.score, "box": d.box, "counted": counted,
                        "zone_state": "counting" if counted and zstate == "clear" else zstate})
        return {"t": t, "dets": out, "zones": zones}

    def _handle(self, buf: Buffer) -> None:
        raw = buf.get_raw_buffer()
        frame = meta.parse(raw.extract_dup(0, raw.get_size()))
        self.frames += 1
        t = (raw.pts if raw.pts != Gst.CLOCK_TIME_NONE else frame.timestamp_ns) / 1e9
        dets = [Det(b.label, b.confidence / 100.0, (b.x, b.y, b.w, b.h)) for b in frame.boxes]
        events = self.monitor.update(t, dets)
        self.writer.handle(events, self.frames, raw.pts)
        scene = self.scene(t, dets)
        # full precision: scripts/replay.py must reproduce the board's events exactly
        self.writer.frame({"frame": self.frames, "t": round(t, 9),
                           "dets": [{"label": d.label, "score": round(d.score, 6),
                                     "box": [round(v, 6) for v in d.box]} for d in dets],
                           "zones": [{k: z[k] for k in ("name", "state", "cause", "progress", "secs")}
                                     for z in scene["zones"]],
                           "events": [e["event"] for e in events]})
        self.writer.status(t, scene["zones"])
        if self.hud is None:
            self._push(meta.serialize(frame), raw)
            return
        t0 = time.perf_counter()
        layer = self.hud.render(scene, clock=hudmod.clock_text(t))
        self._push(layer.tobytes(), raw)
        self.render_ms += (time.perf_counter() - t0) * 1000


def video_size(path):
    import cv2
    cap = cv2.VideoCapture(path)
    w, h, fps = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), \
        cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if not (w and h):
        raise SystemExit(f"cannot read the frame size of {path}")
    return w, h, f"{int(round(fps * 1000))}/1000" if fps else "30/1"


def build_pipeline(args, bridge_factory):
    p = Pipeline("smokefire")
    hud_mode = args.overlay == "hud"
    (p.add("filesrc", "src", "location", args.input)
      .add("qtdemux", "demux")
      .add("h264parse", "parse")
      .add("v4l2h264dec", "dec", "capture-io-mode", 4, "output-io-mode", 4))
    p.add_stream_filter("nv12", VideoFilter().format("NV12"))
    p.add("tee", "split")
    trunk = ["src", "demux", "parse", "dec", "nv12", "split"]

    (p.add("queue", "qml")
      .add("qtimlvconverter", "pre")
      .add("queue", "qinf")
      .add("qtimltflite", "infer", "model", args.model, "delegate", "external",
           "external-delegate-path", "libQnnTFLiteDelegate.so",
           "external-delegate-options", QNN_DELEGATE)
      .add("queue", "qpost")
      .add("qtimlpostprocess", "post", "module", "yolov8", "labels", args.labels,
           "settings", json.dumps({"confidence": args.confidence}), "results", 50)
      .add_stream_filter("mltext", TextFilter()))

    appsrc = (AppSrc("meta_out").set("is-live", False, "block", True, "stream-type", 0)
              .set("format", AppSrc.Format.TIME))
    bridge = None
    appsink = (AppSink("meta_in").set("emit-signals", True, "sync", False, "max-buffers", 0,
                                      "drop", False, "async", False)
               .set_buffer_consumer(lambda b: bridge(b)))
    p.add(appsink).add(appsrc)
    bridge = bridge_factory(appsrc)

    if hud_mode:
        (p.add("queue", "qvid")
          .add("capsfilter", "lcaps", "caps", Gst.Caps.from_string("video/x-raw,format=RGBA"))
          .add("videoconvert", "lconv", "n-threads", 4)
          .add("queue", "qlayer")
          .add("qtivcomposer", "mix")
          .add("capsfilter", "mixcaps", "caps", Gst.Caps.from_string("video/x-raw,format=NV12")))
        head = ["mix", "mixcaps"]
    else:
        p.add("queue", "qvid").add("qtimetamux", "mux").add("qtivoverlay", "overlay")
        head = ["mux", "overlay"]
    (p.add("queue", "qenc")
      .add("v4l2h264enc", "enc", "capture-io-mode", 4, "output-io-mode", 5)
      .add("h264parse", "encparse")
      .add("mp4mux", "mp4")
      .add("filesink", "sink", "location", args.output, "async", False))
    tail = ["qenc", "enc", "encparse", "mp4", "sink"]

    # Every Pipeline.add() clears its 'linked' flag, and an unflagged pipeline is
    # auto-linked in add order at start. So all elements are added before any link.
    if args.mqtt:
        # Events go out through IMSDK's own MQTT client: a qtimsgpub fed by a tiny
        # idle appsrc, with each message added through its add-publish signal.
        host, _, port = args.mqtt.partition(":")
        conf = "/tmp/smokefire_mqtt.conf"
        with open(conf, "w") as f:
            f.write(f"mqtt_version = MQTTV311\nid = smokefire-{args.topic_id}\nqos = 1\n")
        ev = AppSrc("mqtt_src").set("is-live", True, "format", AppSrc.Format.TIME)
        p.add(ev).add("qtimsgpub", "msgpub", "protocol", "mqtt", "host", host,
                      "port", int(port or 1883), "topic", f"{args.mqtt_topic}/events",
                      "config", conf, "async", False, "sync", False)
        ev_el = p.get("mqtt_src").get_raw()
        ev_el.set_property("caps", Gst.Caps.from_string("text/x-raw,format=utf8"))
        if not ev_el.link(p.get("msgpub").get_raw()):
            raise RuntimeError("could not link the MQTT source")
        bridge.writer.mqtt = (p.get("msgpub").get_raw(), args.mqtt_topic)

    p.link(*trunk)
    src_el = p.get("meta_out").get_raw()
    if hud_mode:
        w, h, fps = args.size
        src_el.set_property("caps", Gst.Caps.from_string(
            f"video/x-raw,format=BGRA,width={w},height={h},framerate={fps}"))
        p.link("split", "qvid", "mix")
        p.link("meta_out", "lconv", "lcaps", "qlayer", "mix")
    else:
        p.link("split", "qvid", "mux")
        src_el.set_property("caps", Gst.Caps.from_string("text/x-raw,format=utf8"))
        if not src_el.link_pads("src", p.get("mux").get_raw(), "data_%u"):
            raise RuntimeError("could not link appsrc to qtimetamux data pad")
    p.link(*head, *tail)
    p.link("split", "qml", "pre", "qinf", "infer", "qpost", "post", "mltext", "meta_in")
    def on_eos(*_):
        appsrc.end_of_stream()
        if args.mqtt:
            p.get("mqtt_src").get_raw().emit("end-of-stream")
    appsink.set_eos_handler(on_eos)
    if args.snapshots:
        bridge.writer.snapper = Snapper(p.get(head[-1]).get_raw().get_static_pad("src"))
    return p, bridge


def parse_zones(items):
    """--zone NAME x,y,x,y,... (repeatable); none = the whole frame."""
    if not items:
        return {"Whole view": [(0, 0), (1, 0), (1, 1), (0, 1)]}
    zones = {}
    for name, coords in items:
        v = [float(x) for x in coords.split(",")]
        if len(v) < 6 or len(v) % 2:
            raise SystemExit(f"--zone {name}: needs at least 3 x,y points")
        zones[name] = list(zip(v[0::2], v[1::2]))
    return zones


def main() -> None:
    d = Config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="H.264 MP4/MOV file")
    ap.add_argument("--output", default="smokefire_out.mp4")
    ap.add_argument("--events", default="results/events", help="folder for events and snapshots ('' = none)")
    ap.add_argument("--overlay", choices=["hud", "native"], default="hud")
    ap.add_argument("--camera-name", default="CAM 01")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "dfire_s640", "dfire_s640_w8a8.tflite"))
    ap.add_argument("--labels", default=os.path.join(ROOT, "models", "labels.json"))
    ap.add_argument("--confidence", type=float, default=20.0,
                    help="post-processor floor (percent); the rule applies its own per-class levels")
    ap.add_argument("--zone", nargs=2, action="append", metavar=("NAME", "X,Y,..."),
                    help="watched zone polygon in frame fractions (repeatable); default whole frame")
    ap.add_argument("--fire-conf", type=float, default=d.fire_conf)
    ap.add_argument("--smoke-conf", type=float, default=d.smoke_conf)
    ap.add_argument("--fire-s", type=float, default=d.fire_s)
    ap.add_argument("--smoke-s", type=float, default=d.smoke_s)
    ap.add_argument("--min-fraction", type=float, default=d.min_fraction)
    ap.add_argument("--clear-s", type=float, default=d.clear_s)
    ap.add_argument("--fire-alone-s", type=float, default=d.fire_alone_s,
                    help="persistence for fire with no smoke beside it (0 = off)")
    ap.add_argument("--smoke-alone-s", type=float, default=d.smoke_alone_s,
                    help="persistence for smoke with no fire beside it (0 = off)")
    ap.add_argument("--corroborate", type=float, default=d.corroborate)
    ap.add_argument("--mqtt", metavar="HOST[:PORT]")
    ap.add_argument("--mqtt-topic", default=None, help="default smokefire/<camera name>")
    ap.add_argument("--no-snapshots", dest="snapshots", action="store_false")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    args.topic_id = re.sub(r"[^a-z0-9]+", "-", args.camera_name.lower()).strip("-")
    args.mqtt_topic = args.mqtt_topic or f"smokefire/{args.topic_id}"
    if not args.verbose:
        SetImsdkGstLogMode(ImsdkGstLogMode.GstLog)
    SetImsdkLogLevel(ImsdkLogLevel.Debug if args.verbose else ImsdkLogLevel.Warning)

    cfg = Config(fire_conf=args.fire_conf, smoke_conf=args.smoke_conf, fire_s=args.fire_s,
                 smoke_s=args.smoke_s, min_fraction=args.min_fraction, clear_s=args.clear_s,
                 fire_alone_s=args.fire_alone_s, smoke_alone_s=args.smoke_alone_s,
                 corroborate=args.corroborate, zones=parse_zones(args.zone))
    writer = EventWriter(args.events or None, os.path.basename(args.input), args.camera_name)
    args.size = video_size(args.input)
    hud = hudmod.Hud(args.size[0], args.size[1], camera=args.camera_name) if args.overlay == "hud" else None
    pipeline, bridge = build_pipeline(args, lambda appsrc: MetadataBridge(appsrc, FireMonitor(cfg), writer, hud))
    pipeline.eos(True)
    t0 = time.monotonic()
    try:
        pipeline.execute()
    finally:
        writer.close()
        wall = time.monotonic() - t0
        summary = {"input": os.path.basename(args.input), "frames": bridge.frames,
                   "wall_s": round(wall, 2), "fps_end_to_end": round(bridge.frames / wall, 1) if wall else 0,
                   "overlay_ms_per_frame": round(bridge.render_ms / max(1, bridge.frames), 2) if hud else None,
                   "alerts": writer.count, "cmd": " ".join(sys.argv),
                   "model": os.path.basename(args.model), "rule": dataclasses.asdict(cfg)}
        print("SUMMARY", json.dumps(summary), flush=True)
        if args.events:
            with open(os.path.join(args.events, "run.json"), "w") as f:
                json.dump(summary, f, indent=1)


if __name__ == "__main__":
    main()
