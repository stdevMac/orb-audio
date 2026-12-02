/* Page-side harness for scripts/check_game_browser.py (a Playwright init script).
 *
 * It runs before any page script and changes nothing the page sees, except that
 * the AudioContext it creates also feeds recorders:
 *
 * - "master": every node that connects to the destination is recorded by an
 *   AudioWorklet (sample-exact, on the audio thread), from its first connection.
 * - "v<i>": every one-shot OrbAudio.play() starts is recorded after its own gain
 *   node (take, jitter and opts.gain applied; before pan and bus), until it ends.
 *
 * It also logs every play / ambience / bus-volume call with the context time,
 * keeps a handle on the game (BrookCabin.createGame) for the driver, and offers
 * offline renders (OrbAudio on an OfflineAudioContext) of loops, crossfades,
 * bus volumes and every take. Recordings are POSTed to /__tap on the test server.
 */
(() => {
  "use strict";
  const W = window;
  const T = (W.__orbTap = {
    streams: {}, voices: [], calls: [], errors: [], game: null, audio: null,
    firstSound: null, ctxCreated: null, loadStart: null, loadEnd: null, ctxRate: null,
  });

  const PROC = `
class OrbTap extends AudioWorkletProcessor {
  constructor(o) {
    super();
    const p = o.processorOptions || {};
    this.voice = !!p.voice; this.max = p.maxFrames || 0;
    this.L = []; this.R = []; this.start = -1; this.n = 0; this.seen = false; this.idle = 0; this.done = false;
    this.port.onmessage = (e) => { if (e.data === "flush") this.flush(false); };
  }
  flush(final) {
    if (this.L.length) {
      const n = this.L.length * 128, L = new Float32Array(n), R = new Float32Array(n);
      for (let i = 0; i < this.L.length; i++) { L.set(this.L[i], i * 128); R.set(this.R[i], i * 128); }
      this.port.postMessage({ frame: this.start, L, R }, [L.buffer, R.buffer]);
      this.start += n; this.L = []; this.R = [];
    }
    if (final) this.port.postMessage({ end: true });
  }
  process(inputs) {
    if (this.done) return false;
    const inp = inputs[0], has = inp && inp.length > 0;
    if (this.start < 0) { if (!has && this.voice) return true; this.start = currentFrame; }
    const l = has ? inp[0] : new Float32Array(128), r = has ? (inp[1] || inp[0]) : l;
    this.L.push(new Float32Array(l)); this.R.push(new Float32Array(r)); this.n += 128;
    if (this.voice) {
      let pk = 0;
      for (let i = 0; i < 128; i++) { const a = Math.abs(l[i]), b = Math.abs(r[i]); if (a > pk) pk = a; if (b > pk) pk = b; }
      if (pk > 0) this.seen = true;
      this.idle = !has && this.seen ? 1e9 : pk === 0 && this.seen ? this.idle + 128 : 0;
    }
    if (this.L.length >= 256) this.flush(false);
    if ((this.max && this.n >= this.max) || (this.voice && this.idle >= 12000)) { this.flush(true); this.done = true; return false; }
    return true;
  }
}
registerProcessor("orb-tap", OrbTap);`;
  const moduleUrl = URL.createObjectURL(new Blob([PROC], { type: "application/javascript" }));

  const Native = W.AudioContext || W.webkitAudioContext;
  if (!Native || typeof AudioNode === "undefined") return;
  const origConnect = AudioNode.prototype.connect;
  const ready = new WeakMap(); // context -> true once the worklet module is loaded

  function sinkOf(ctx) {
    if (!ctx.__tapSink) {
      const g = ctx.createGain();
      g.gain.value = 0;
      origConnect.call(g, ctx.destination);
      ctx.__tapSink = g;
    }
    return ctx.__tapSink;
  }

  function tap(ctx, node, id, opts = {}, meta = {}) {
    if (!ready.get(ctx)) { T.errors.push(`tap ${id}: worklet not ready`); return null; }
    const t = new AudioWorkletNode(ctx, "orb-tap", {
      numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
      channelCount: 2, channelCountMode: "explicit", channelInterpretation: "speakers", processorOptions: opts,
    });
    const s = (T.streams[id] = { id, chunks: [], ended: false, port: t.port, ...meta });
    t.port.onmessage = (e) => {
      const d = e.data;
      if (d.end) { s.ended = true; return; }
      s.chunks.push(d);
      if (id === "master" && T.firstSound === null) {
        for (let i = 0; i < d.L.length; i++) {
          if (Math.abs(d.L[i]) > 1e-4 || Math.abs(d.R[i]) > 1e-4) {
            T.firstSound = { frame: d.frame + i, time: (d.frame + i) / ctx.sampleRate, perfAtMessage: performance.now() };
            break;
          }
        }
      }
    };
    origConnect.call(node, t);
    origConnect.call(t, sinkOf(ctx));
    return t;
  }

  class TapContext extends Native {
    constructor(...a) {
      super(...a);
      T.ctxCreated = performance.now();
      T.ctxRate = this.sampleRate;
      T.ctx = this;
      ready.set(this, false);
      this.__tapPending = [];
      const p = this.audioWorklet ? this.audioWorklet.addModule(moduleUrl) : Promise.reject(new Error("no audioWorklet"));
      p.then(() => {
        ready.set(this, true);
        for (const [node, id, o, m] of this.__tapPending) tap(this, node, id, o, m);
        this.__tapPending = [];
      }, (e) => T.errors.push("worklet: " + e));
    }
  }
  W.AudioContext = TapContext;
  if (W.webkitAudioContext) W.webkitAudioContext = TapContext;

  let nDest = 0;
  AudioNode.prototype.connect = function (dest, ...rest) {
    const r = origConnect.call(this, dest, ...rest);
    const ctx = this.context;
    if (ctx instanceof TapContext && dest === ctx.destination && !this.__tapped) {
      this.__tapped = true;
      const id = nDest++ === 0 ? "master" : "dest" + nDest;
      if (ready.get(ctx)) tap(ctx, this, id); else ctx.__tapPending.push([this, id, {}, {}]);
    }
    if (typeof AudioBufferSourceNode !== "undefined" && this instanceof AudioBufferSourceNode && !this.__out) this.__out = dest;
    return r;
  };

  // -- hooks on the runtime and the game, installed when the page's scripts define them
  function hookOrbAudio(C) {
    if (!C || C.__hooked) return C;
    C.__hooked = true;
    const P = C.prototype;
    const load = P.load, play = P.play, amb = P.ambience, setBus = P.setBusVolume;
    P.load = async function (...a) {
      T.audio = this;
      T.loadStart = performance.now();
      const r = await load.apply(this, a);
      T.loadEnd = performance.now();
      const ctx = this.context;
      if (ctx instanceof TapContext) {
        // each bus after its gain: the ambience bus carries the loops alone
        for (const [b, g] of Object.entries(this.buses)) {
          if (ready.get(ctx)) tap(ctx, g, "bus_" + b); else ctx.__tapPending.push([g, "bus_" + b, {}, {}]);
        }
      }
      return r;
    };
    P.play = function (id, opts = {}) {
      const v = play.call(this, id, opts);
      const ctx = this.context;
      const s = v && this.manifest.sounds[v.sound];
      if (s && s.kind === "oneshot" && ctx instanceof TapContext) {
        const f = s.files[v.take];
        const ev = {
          i: T.voices.length, id, sound: v.sound, take: v.take, file: f.wav, rate: v.rate, gainDb: v.gainDb,
          gain: opts.gain === undefined ? 1 : opts.gain, pan: opts.pan || 0, bus: s.bus, t: ctx.currentTime,
          perf: performance.now(), busVol: this.getBusVolume(s.bus), masterVol: this.getBusVolume("master"),
        };
        T.voices.push(ev);
        const out = v.source.__out;
        const maxFrames = Math.ceil((f.frames / 48000 / v.rate + 0.6) * ctx.sampleRate);
        if (out) {
          if (ready.get(ctx)) tap(ctx, out, "v" + ev.i, { voice: true, maxFrames }, { voice: ev.i });
          else T.errors.push("voice before the worklet was ready: " + ev.i);
        }
      }
      return v;
    };
    P.ambience = function (id, opts = {}) {
      const before = this.currentAmbience ? this.currentAmbience(this.manifest.sounds[this.resolve(id)].bus) : null;
      const v = amb.call(this, id, opts);
      T.calls.push({ call: "ambience", id, from: before, fade: opts.fade, t: this.context.currentTime, perf: performance.now() });
      return v;
    };
    P.setBusVolume = function (bus, v, ramp) {
      T.calls.push({ call: "bus", bus, v, t: this.context.currentTime, perf: performance.now() });
      return setBus.call(this, bus, v, ramp);
    };
    return C;
  }
  function hookGame(G) {
    if (!G || G.__hooked) return G;
    G.__hooked = true;
    const create = G.createGame;
    G.createGame = function (o) { const g = create.call(this, o); T.game = g; return g; };
    return G;
  }
  for (const [name, hook] of [["OrbAudio", hookOrbAudio], ["BrookCabin", hookGame]]) {
    let val;
    Object.defineProperty(W, name, { configurable: true, enumerable: true, get: () => val, set: (v) => { val = hook(v); } });
  }

  // -- getting recordings out
  T.flushAll = () => { for (const s of Object.values(T.streams)) s.port.postMessage("flush"); };
  T.summary = () => Object.fromEntries(Object.values(T.streams).map((s) => [s.id, {
    chunks: s.chunks.length, frames: s.chunks.reduce((a, c) => a + c.L.length, 0), ended: s.ended,
  }]));
  async function upload(run, id, frame, sr, L, R, meta) {
    const body = new Float32Array(L.length * 2);
    body.set(L, 0); body.set(R, L.length);
    const q = new URLSearchParams({ run, id, frame: String(frame), sr: String(sr), n: String(L.length), meta: JSON.stringify(meta || {}) });
    const r = await fetch("/__tap?" + q, { method: "POST", body });
    if (!r.ok) throw new Error("upload " + id + ": " + r.status);
  }
  T.uploadAll = async (run) => {
    const sr = T.ctx ? T.ctx.sampleRate : 0;
    for (const s of Object.values(T.streams)) {
      if (!s.chunks.length) continue;
      const n = s.chunks.reduce((a, c) => a + c.L.length, 0);
      const L = new Float32Array(n), R = new Float32Array(n);
      let k = 0, gaps = 0, expect = s.chunks[0].frame;
      for (const c of s.chunks) { if (c.frame !== expect) gaps++; L.set(c.L, k); R.set(c.R, k); k += c.L.length; expect = c.frame + c.L.length; }
      await upload(run, s.id, s.chunks[0].frame, sr, L, R, { gaps, voice: s.voice });
    }
    return Object.keys(T.streams).length;
  };

  // -- offline renders: OrbAudio on an OfflineAudioContext, with a clock we set
  function offlineClock(off) {
    const c = {
      now: 0,
      get currentTime() { return c.now; },
      get sampleRate() { return off.sampleRate; },
      get destination() { return off.destination; },
      createGain: () => off.createGain(),
      createBufferSource: () => off.createBufferSource(),
      createStereoPanner: () => off.createStereoPanner(),
      decodeAudioData: (d, ok, fail) => off.decodeAudioData(d, ok, fail),
      resume: () => Promise.resolve(),
    };
    return c;
  }
  const decodeCache = {};
  async function offlineAudio(packUrl, sr, seconds, codec, extra = {}) {
    const off = new OfflineAudioContext(2, Math.ceil(seconds * sr), sr);
    const clock = offlineClock(off);
    const OA = W.OrbAudio;
    const a = new OA({ context: clock, codec, random: mulberry(extra.seed || 1), fetch: extra.fetch });
    const t0 = performance.now();
    await a.load(packUrl);
    return { off, clock, a, loadMs: performance.now() - t0 };
  }
  function mulberry(seed) {
    let s = seed >>> 0;
    return () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  }
  async function renderOut(run, id, off, meta) {
    const buf = await off.startRendering();
    await upload(run, id, 0, buf.sampleRate, buf.getChannelData(0), buf.getChannelData(1), meta);
    return buf.length;
  }

  /** Loops and the zone crossfade: brook alone for `loops` loops, then a crossfade to the hearth, then
   * the hearth alone for `loops` loops, then back to the brook (a full fade), then a quick there-and-back (hearth, and the brook again 0.7 s later). */
  T.offlineAmbience = async (run, packUrl, sr, codec, loops = 5, fade = 2.0) => {
    const probe = await (await fetch(packUrl)).json();
    const L = probe.sounds.amb_brook.files[0].frames / probe.sample_rate;
    const tX = loops * L + 1.0, tY = tX + fade + loops * L + 1.0, tZ = tY + fade + 2.0, tQ = tZ + 0.7;
    const { off, clock, a, loadMs } = await offlineAudio(packUrl, sr, tQ + 6, codec);
    clock.now = 0; a.ambience("amb_brook", { fade: 0 });
    clock.now = tX; a.ambience("amb_hearth", { fade });
    clock.now = tY; a.ambience("amb_brook", { fade });
    clock.now = tZ; a.ambience("amb_hearth", { fade });
    clock.now = tQ; a.ambience("amb_brook", { fade });
    const n = await renderOut(run, "ambience", off, { L, tX, tY, tZ, tQ, fade, loops, codec, loadMs });
    return { n, L, tX, tY, tZ, tQ, loadMs };
  };

  /** Every take of every one-shot, alone, with the runtime's jitter: one render per sound. */
  T.offlineTakes = async (run, packUrl, sr, codec, seed = 3) => {
    const probe = await (await fetch(packUrl)).json();
    const out = [];
    for (const [sid, s] of Object.entries(probe.sounds)) {
      if (s.kind !== "oneshot") continue;
      const slot = Math.max(...s.files.map((f) => f.frames)) / probe.sample_rate * 1.1 + 0.3;
      const { off, clock, a } = await offlineAudio(packUrl, sr, slot * s.files.length + 0.5, codec, { seed });
      const plays = [];
      for (let k = 0; k < s.files.length; k++) {
        clock.now = 0.2 + k * slot;
        // `when` is the scheduled start; play() starts at opts.when
        const v = a.play(sid, { when: clock.now });
        plays.push({ t: clock.now, take: v.take, rate: v.rate, gainDb: v.gainDb, file: s.files[v.take].wav });
      }
      await renderOut(run, "takes_" + sid, off, { sid, plays, slot, codec });
      out.push({ sid, plays });
    }
    return out;
  };

  /** Bus volumes: one take of `sid` at a fixed pitch and gain, played with the bus (and master) at each level. */
  T.offlineBus = async (run, packUrl, sr, codec, sid = "bump", levels = [1, 0.5, 0.25, 0]) => {
    const probe = await (await fetch(packUrl)).json();
    const s = probe.sounds[sid];
    const slot = s.files[0].frames / probe.sample_rate + 0.4;
    const cases = [];
    for (const v of levels) cases.push({ bus: s.bus, v }, { bus: "master", v });
    const { off, clock, a } = await offlineAudio(packUrl, sr, slot * cases.length + 0.5, codec);
    cases.forEach((c, k) => {
      clock.now = 0.1 + k * slot;
      a.setBusVolume(s.bus, c.bus === s.bus ? c.v : 1, 0.01);
      a.setBusVolume("master", c.bus === "master" ? c.v : 1, 0.01);
      clock.now += 0.05;
      a.manifest.sounds[sid].files.length > 1 && (a._pickers[sid].last = 1); // always take 0
      a._pickers[sid].bag = [0];
      c.t = clock.now;
      a.play(sid, { when: clock.now, pitch: 1, gainDb: 0 });
    });
    await renderOut(run, "bus_" + sid, off, { sid, cases, slot, codec });
    return cases;
  };
})();
