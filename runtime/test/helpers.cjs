// Test helpers: a mocked AudioContext, a seeded random, a fixture manifest and a
// small JSON Schema validator (the subset manifest.schema.json uses). No packages.
"use strict";

// An AudioParam with the Web Audio timeline rules the runtime relies on: set / linear ramp / value curve
// events, cancelScheduledValues (which drops the events at or after the cancel time, and in Chromium also a
// curve still running then; `keepActiveCurves` is Firefox, which keeps it), the NotSupportedError for an
// event inside a curve, and valueAt(t) to read the automated value. `value` is the intrinsic value (what
// the setter or the last event wrote), like a browser between renders.
class Param {
  constructor(v, keepActiveCurves = false) { this.value = v; this.default = v; this.events = []; this.tl = []; this.keepActiveCurves = keepActiveCurves; }
  _overlap(t0, t1) {
    for (const e of this.tl) {
      if (e.type === "curve" && t0 < e.t + e.d && t1 > e.t) throw new Error("NotSupportedError: overlaps a value curve");
    }
  }
  _add(e) { if (this._base === undefined) this._base = this.value; this.tl.push(e); this.tl.sort((a, b) => a.t - b.t); }
  setValueAtTime(v, t) { this._overlap(t, t + 1e-12); this.events.push(["set", v, t]); this._add({ type: "set", v, t }); this.value = v; }
  linearRampToValueAtTime(v, t) { this._overlap(t, t + 1e-12); this.events.push(["ramp", v, t]); this._add({ type: "ramp", v, t }); this.value = v; }
  setValueCurveAtTime(curve, t, d) {
    const c = Array.from(curve);
    for (const e of this.tl) if (e.t >= t && e.t < t + d) throw new Error("NotSupportedError: an event inside the curve");
    this._overlap(t, t + d);
    this.events.push(["curve", c, t, d]);
    this._add({ type: "curve", curve: c, t, d, v: c[c.length - 1] });
    this.value = c[c.length - 1];
  }
  cancelScheduledValues(t) {
    this.events.push(["cancel", t]);
    this.tl = this.tl.filter((e) => e.t < t && (this.keepActiveCurves || !(e.type === "curve" && e.t + e.d > t)));
  }
  /** The automated value at time t. */
  valueAt(t) {
    let v = this._base === undefined ? this.value : this._base, tPrev = 0;
    for (const e of this.tl) {
      if (e.type === "curve") {
        if (t < e.t) return v;
        if (t >= e.t + e.d) { v = e.v; tPrev = e.t + e.d; continue; }
        const n = e.curve.length, p = ((t - e.t) / e.d) * (n - 1), i = Math.floor(p);
        return e.curve[i] + (e.curve[Math.min(i + 1, n - 1)] - e.curve[i]) * (p - i);
      }
      if (e.type === "set") { if (t < e.t) return v; v = e.v; tPrev = e.t; continue; }
      // linear ramp from (tPrev, v) to (e.t, e.v)
      if (t < e.t) return v + (e.v - v) * ((t - tPrev) / (e.t - tPrev || 1));
      v = e.v; tPrev = e.t;
    }
    return v;
  }
}

class Node {
  constructor(ctx, kind) { this.ctx = ctx; this.kind = kind; this.outputs = []; }
  connect(n) { this.outputs.push(n); return n; }
  disconnect() { this.outputs = []; }
}

class MockAudioContext {
  constructor() {
    this.currentTime = 0;
    this.sampleRate = 48000;
    this.destination = new Node(this, "destination");
    this.started = [];
    this.stopped = [];
    this.decoded = 0;
  }
  createGain() { const n = new Node(this, "gain"); n.gain = new Param(1, !!this.keepActiveCurves); return n; }
  createStereoPanner() { const n = new Node(this, "panner"); n.pan = new Param(0); return n; }
  createBufferSource() {
    const ctx = this;
    const n = new Node(this, "source");
    n.buffer = null; n.loop = false; n.loopStart = 0; n.loopEnd = 0;
    n.playbackRate = new Param(1);
    n.start = (when = 0, offset = 0) => { if (n._started) throw new Error("start twice"); n._started = true; ctx.started.push({ node: n, when, offset }); };
    n.stop = (when = 0) => {
      // Firefox refuses a stop time past its range (9e6 s throws, 5e6 s is accepted)
      if (ctx.maxStopTime !== undefined && when > ctx.maxStopTime) throw new RangeError("stop time outside the valid range");
      ctx.stopped.push({ node: n, when });
    };
    return n;
  }
  decodeAudioData(data) {
    // the "file" is a JSON string {frames, sr, codec}: enough to build a buffer
    const info = JSON.parse(Buffer.from(data).toString());
    if (info.codec === "ogg" && this.noOgg) return Promise.reject(new Error("EncodingError"));
    this.decoded++;
    return Promise.resolve({ length: info.frames, sampleRate: info.sr, duration: info.frames / info.sr, numberOfChannels: 2, src: info.name });
  }
  resume() { return Promise.resolve(); }
}

// mulberry32
function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function file(name, frames, loop) {
  const f = { wav: name + ".wav", ogg: name + ".ogg", frames, duration_s: frames / 48000, lufs: -18.0,
    momentary_max_lufs: -16.0, true_peak_dbtp: -3.1, loudness_mode: loop ? "integrated" : "momentary",
    gain_reduction_db: 0, source: { spec: { duration: frames / 48000, texture: "none", mood: "neutral", events: [] }, render_seed: 0 } };
  if (loop) { f.loop_start = 0; f.loop_end = frames; f.source.loop_offset_samples = 1234; } else f.source.step = 0;
  return f;
}

function fixtureManifest() {
  const takes = (id, n, frames) => Array.from({ length: n }, (_, i) => file(`${id}_${String(i).padStart(2, "0")}`, frames, false));
  const one = (id, n, extra = {}) => ({ kind: "oneshot", bus: "sfx", files: takes(id, n, 24000), pitch_jitter: 0.03, gain_jitter_db: 1.5, ...extra });
  return {
    format: "orb-pack", version: 1, name: "fixture", generator: { name: "orb", version: "test", pack_sha256: "0" },
    sample_rate: 48000, channels: 2, bits: 16, codecs: ["wav", "ogg"],
    loudness: { preset: "game", target_lufs: -18, ceiling_dbtp: -3, anchor: "median" },
    buses: ["sfx", "ui", "ambience", "music"],
    surface_groups: { footsteps: { default: "wood", surfaces: { wood: "step_wood", gravel: "step_gravel", metal: "step_metal", snow: "step_snow" } } },
    sounds: {
      step_wood: one("step_wood", 6, { surface_group: "footsteps", surface: "wood" }),
      step_gravel: one("step_gravel", 6, { surface_group: "footsteps", surface: "gravel" }),
      step_metal: one("step_metal", 6, { surface_group: "footsteps", surface: "metal" }),
      step_snow: one("step_snow", 6, { surface_group: "footsteps", surface: "snow" }),
      door_open: one("door_open", 3),
      coin_pickup: one("coin_pickup", 5),
      bump: one("bump", 4),
      ui_select: one("ui_select", 4, { bus: "ui" }),
      ui_click: { ...one("ui_click", 2, { bus: "ui" }), weights: [3, 1] },
      amb_brook: { kind: "loop", bus: "ambience", files: [file("amb_brook", 768000, true)], layers: [] },
      amb_hearth: { kind: "loop", bus: "ambience", files: [file("amb_hearth", 768000, true)], layers: [] },
    },
  };
}

// fetch over a manifest: every audio file "decodes" to its frames from the manifest
function mockFetch(manifest, base = "pack/") {
  const byName = {};
  for (const s of Object.values(manifest.sounds)) for (const f of s.files) {
    byName[f.wav] = { frames: f.frames, sr: manifest.sample_rate, codec: "wav", name: f.wav };
    if (f.ogg) byName[f.ogg] = { frames: f.frames, sr: manifest.sample_rate, codec: "ogg", name: f.ogg };
  }
  const calls = [];
  const fetch = async (url) => {
    calls.push(url);
    if (url === base + "manifest.json") return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(manifest)) };
    const name = url.slice(base.length);
    if (!byName[name]) return { ok: false, status: 404 };
    const buf = Buffer.from(JSON.stringify(byName[name]));
    return { ok: true, status: 200, arrayBuffer: async () => buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length) };
  };
  fetch.calls = calls;
  return fetch;
}

// -- JSON Schema subset ------------------------------------------------------

function typeOf(v) {
  if (v === null) return "null";
  if (Array.isArray(v)) return "array";
  if (typeof v === "number") return Number.isInteger(v) ? "integer" : "number";
  return typeof v;
}

function validateSchema(schema, value, root = schema, path = "$") {
  const errs = [];
  if (schema.$ref) {
    const name = schema.$ref.replace(/^#\/\$defs\//, "");
    return validateSchema(root.$defs[name], value, root, path);
  }
  if (schema.const !== undefined && value !== schema.const) errs.push(`${path}: must be ${JSON.stringify(schema.const)}`);
  if (schema.enum && !schema.enum.includes(value)) errs.push(`${path}: not one of ${JSON.stringify(schema.enum)}`);
  if (schema.type) {
    const types = [].concat(schema.type), t = typeOf(value);
    if (!types.includes(t) && !(t === "integer" && types.includes("number"))) { errs.push(`${path}: type ${t}, want ${types}`); return errs; }
  }
  if (typeof value === "number") {
    if (schema.minimum !== undefined && value < schema.minimum) errs.push(`${path}: < ${schema.minimum}`);
    if (schema.maximum !== undefined && value > schema.maximum) errs.push(`${path}: > ${schema.maximum}`);
  }
  if (Array.isArray(value)) {
    if (schema.minItems !== undefined && value.length < schema.minItems) errs.push(`${path}: fewer than ${schema.minItems} items`);
    if (schema.items) value.forEach((v, i) => errs.push(...validateSchema(schema.items, v, root, `${path}[${i}]`)));
  } else if (value && typeof value === "object") {
    for (const k of schema.required || []) if (!(k in value)) errs.push(`${path}: missing ${k}`);
    if (schema.minProperties !== undefined && Object.keys(value).length < schema.minProperties) errs.push(`${path}: too few properties`);
    const props = schema.properties || {};
    for (const [k, v] of Object.entries(value)) {
      if (props[k]) errs.push(...validateSchema(props[k], v, root, `${path}.${k}`));
      else if (schema.additionalProperties === false) errs.push(`${path}: unexpected ${k}`);
      else if (schema.additionalProperties && typeof schema.additionalProperties === "object") errs.push(...validateSchema(schema.additionalProperties, v, root, `${path}.${k}`));
    }
  }
  return errs;
}

module.exports = { MockAudioContext, seeded, fixtureManifest, mockFetch, validateSchema };
