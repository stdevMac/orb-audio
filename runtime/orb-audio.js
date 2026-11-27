/* orb-audio.js: a small WebAudio player for ORB game packs (python -m orb.export).
 *
 *   const audio = new OrbAudio();                    // or new OrbAudio({ context })
 *   await audio.load("pack/manifest.json");
 *   audio.play("footsteps", { surface: "gravel" });  // a surface group, resolved per surface
 *   audio.play("door_open");                         // a sound id
 *   audio.ambience("amb_brook", { fade: 2 });        // gapless loop, crossfaded in
 *   audio.setBusVolume("sfx", 0.8);
 *
 * One-shots: each play picks a take with no immediate repeat (a shuffle bag, or
 * the manifest's weights), and applies a small random pitch (playback rate within
 * +-pitch_jitter) and gain (0 to -gain_jitter_db dB: only ever down, so the pack's
 * true-peak ceiling holds). Loops use AudioBufferSourceNode.loop with the
 * manifest's loop points, which is sample-exact.
 *
 * No dependencies. Works in a browser (window.OrbAudio) and under node
 * (module.exports) with any object that implements the few AudioContext calls
 * used here.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.OrbAudio = api.OrbAudio, root.OrbAudioValidate = api.validateManifest;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const FORMAT = "orb-pack";
  const VERSION = 1;

  /** Semantic checks a JSON Schema cannot express (plus the basic shape). Returns a list of errors. */
  function validateManifest(m) {
    const err = [];
    if (!m || typeof m !== "object") return ["manifest is not an object"];
    if (m.format !== FORMAT) err.push(`format must be "${FORMAT}"`);
    if (m.version !== VERSION) err.push(`version ${m.version} is not supported (this runtime reads ${VERSION})`);
    if (!Number.isInteger(m.sample_rate) || m.sample_rate < 8000) err.push("sample_rate must be an integer >= 8000");
    if (!Array.isArray(m.buses) || !m.buses.length) err.push("buses must be a non-empty array");
    if (!m.sounds || typeof m.sounds !== "object" || !Object.keys(m.sounds).length) {
      err.push("sounds must be a non-empty object");
      return err;
    }
    for (const [id, s] of Object.entries(m.sounds)) {
      const at = `sounds.${id}`;
      if (s.kind !== "oneshot" && s.kind !== "loop") err.push(`${at}.kind must be oneshot or loop`);
      if (Array.isArray(m.buses) && !m.buses.includes(s.bus)) err.push(`${at}.bus "${s.bus}" is not in buses`);
      if (!Array.isArray(s.files) || !s.files.length) { err.push(`${at}.files must be a non-empty array`); continue; }
      if (s.kind === "loop" && s.files.length !== 1) err.push(`${at}: a loop has exactly one file`);
      s.files.forEach((f, i) => {
        if (typeof f.wav !== "string" || !f.wav) err.push(`${at}.files[${i}].wav missing`);
        if (!Number.isInteger(f.frames) || f.frames < 1) err.push(`${at}.files[${i}].frames must be a positive integer`);
        if (s.kind === "loop") {
          if (!Number.isInteger(f.loop_start) || !Number.isInteger(f.loop_end)) err.push(`${at}.files[${i}] needs loop_start and loop_end`);
          else if (!(f.loop_start >= 0 && f.loop_start < f.loop_end && f.loop_end <= f.frames)) err.push(`${at}.files[${i}] loop points out of range`);
        }
      });
      if (s.weights !== undefined) {
        if (!Array.isArray(s.weights) || s.weights.length !== s.files.length) err.push(`${at}.weights: one per file`);
        else if (s.weights.some((w) => !(w >= 0)) || !s.weights.some((w) => w > 0)) err.push(`${at}.weights must be >= 0, one > 0`);
      }
      for (const l of s.layers || []) if (!m.sounds[l.sound]) err.push(`${at}.layers: unknown sound "${l.sound}"`);
    }
    for (const [g, d] of Object.entries(m.surface_groups || {})) {
      if (m.sounds[g]) err.push(`surface group "${g}" has the same name as a sound`);
      const surf = d.surfaces || {};
      if (!surf[d.default]) err.push(`surface_groups.${g}.default "${d.default}" is not one of its surfaces`);
      for (const [name, sid] of Object.entries(surf)) {
        const s = m.sounds[sid];
        if (!s) err.push(`surface_groups.${g}.${name}: unknown sound "${sid}"`);
        else if (s.surface_group !== g || s.surface !== name) err.push(`surface_groups.${g}.${name}: sound "${sid}" says ${s.surface_group}/${s.surface}`);
      }
    }
    return err;
  }

  /** Picks takes with no immediate repeat: a shuffle bag, or weighted draws excluding the last take. */
  class Picker {
    constructor(n, weights, random) {
      this.n = n; this.w = weights || null; this.random = random; this.bag = []; this.last = -1;
    }
    next() {
      const n = this.n, r = this.random;
      if (n === 1) return (this.last = 0);
      let i;
      if (this.w) {
        let total = 0;
        for (let k = 0; k < n; k++) if (k !== this.last) total += this.w[k];
        if (total <= 0) { i = (this.last + 1) % n; }
        else {
          let u = r() * total;
          i = -1;
          for (let k = 0; k < n; k++) {
            if (k === this.last || this.w[k] <= 0) continue;
            i = k;
            if ((u -= this.w[k]) < 0) break;
          }
        }
      } else {
        if (!this.bag.length) {
          const b = Array.from({ length: n }, (_, k) => k);
          for (let k = n - 1; k > 0; k--) { const j = Math.floor(r() * (k + 1)); [b[k], b[j]] = [b[j], b[k]]; }
          // the first of the new bag must not be the last one played
          if (b[b.length - 1] === this.last) { const j = Math.floor(r() * (n - 1)); [b[b.length - 1], b[j]] = [b[j], b[b.length - 1]]; }
          this.bag = b;
        }
        i = this.bag.pop();
      }
      return (this.last = i);
    }
  }

  const dbToGain = (db) => Math.pow(10, db / 20);

  class OrbAudio {
    /**
     * opts.context  an AudioContext (default: a new one, created on first use)
     * opts.fetch    fetch implementation (default: globalThis.fetch)
     * opts.random   () => [0, 1) (default Math.random); seed it for reproducible tests
     * opts.codec    "auto" (ogg, falling back to wav if it cannot be decoded), "ogg" or "wav"
     */
    constructor(opts = {}) {
      this._ctx = opts.context || null;
      this._fetch = opts.fetch || (typeof fetch === "function" ? fetch.bind(globalThis) : null);
      this.random = opts.random || Math.random;
      this.codec = opts.codec || "auto";
      this.manifest = null;
      this.buffers = {};     // sound id -> [AudioBuffer]
      this.buses = {};       // bus -> GainNode
      this._pickers = {};
      this._ambience = {};   // bus -> { id, src, gain }
      this.master = null;
    }

    get context() {
      if (!this._ctx) {
        const AC = typeof AudioContext !== "undefined" ? AudioContext : (typeof webkitAudioContext !== "undefined" ? webkitAudioContext : null);
        if (!AC) throw new Error("orb-audio: no AudioContext available");
        this._ctx = new AC();
      }
      return this._ctx;
    }

    /** Load a manifest (URL, or an already-parsed object with opts.baseUrl) and decode every file. */
    async load(manifest, opts = {}) {
      let base = opts.baseUrl || "";
      if (typeof manifest === "string") {
        base = opts.baseUrl || manifest.replace(/[^/]*$/, "");
        manifest = await (await this._get(manifest)).json();
      }
      const errors = validateManifest(manifest);
      if (errors.length) throw new Error("orb-audio: invalid manifest:\n  " + errors.join("\n  "));
      this.manifest = manifest;
      const ctx = this.context;
      this.master = ctx.createGain();
      this.master.connect(ctx.destination);
      for (const b of manifest.buses) {
        const g = ctx.createGain();
        g.connect(this.master);
        this.buses[b] = g;
      }
      const jobs = [];
      for (const [id, s] of Object.entries(manifest.sounds)) {
        this.buffers[id] = new Array(s.files.length);
        this._pickers[id] = new Picker(s.files.length, s.weights, this.random);
        s.files.forEach((f, i) => jobs.push(() => this._decode(base, f).then((buf) => { this.buffers[id][i] = buf; })));
      }
      await runLimited(jobs, opts.concurrency || 6);
      return this;
    }

    async _get(url) {
      if (!this._fetch) throw new Error("orb-audio: no fetch available");
      const r = await this._fetch(url);
      if (!r.ok) throw new Error(`orb-audio: ${url}: HTTP ${r.status}`);
      return r;
    }

    async _decode(base, f) {
      const order = this.codec === "wav" || !f.ogg ? ["wav"] : this.codec === "ogg" ? ["ogg"] : ["ogg", "wav"];
      let last;
      for (const c of order) {
        try {
          const data = await (await this._get(base + f[c])).arrayBuffer();
          return await decode(this.context, data);
        } catch (e) { last = e; }
      }
      throw last;
    }

    /** A sound id for `id`: a sound, or a surface group resolved by `surface` (unknown surface: the group's default). */
    resolve(id, surface) {
      const m = this.manifest;
      if (!m) throw new Error("orb-audio: load() first");
      const g = m.surface_groups && m.surface_groups[id];
      if (g) return g.surfaces[surface] || g.surfaces[g.default];
      if (m.sounds[id]) return id;
      throw new Error(`orb-audio: unknown sound "${id}"`);
    }

    /** Which take the next play of sound `sid` uses (advances the shuffle). */
    pick(sid) { return this._pickers[sid].next(); }

    /**
     * Play a one-shot. opts: surface, gain (linear, default 1), pan (-1..1), when (context time),
     * pitch / gainDb (override the random jitter). Returns { source, take, sound, stop() }.
     */
    play(id, opts = {}) {
      const sid = this.resolve(id, opts.surface);
      const s = this.manifest.sounds[sid];
      if (s.kind === "loop") return this.ambience(sid, opts);
      const ctx = this.context;
      const take = this.pick(sid);
      const src = ctx.createBufferSource();
      src.buffer = this.buffers[sid][take];
      const pj = s.pitch_jitter || 0, gj = s.gain_jitter_db || 0;
      const rate = opts.pitch !== undefined ? opts.pitch : Math.exp((this.random() * 2 - 1) * Math.log(1 + pj));
      const gdb = opts.gainDb !== undefined ? opts.gainDb : -this.random() * gj;
      src.playbackRate.value = rate;
      const g = ctx.createGain();
      g.gain.value = (opts.gain === undefined ? 1 : opts.gain) * dbToGain(gdb);
      let node = src.connect(g) || g;
      if (opts.pan && ctx.createStereoPanner) {
        const p = ctx.createStereoPanner();
        p.pan.value = Math.max(-1, Math.min(1, opts.pan));
        g.connect(p);
        node = p;
      }
      node.connect(this.buses[s.bus]);
      src.start(opts.when || 0);
      return { source: src, take, sound: sid, rate, gainDb: gdb, stop: () => { try { src.stop(); } catch (e) { /* already ended */ } } };
    }

    /**
     * Start a loop on its bus, crossfading out whatever loop that bus was playing.
     * opts: fade (s, default 1.5), gain (linear, default 1). The same id again keeps it playing.
     */
    ambience(id, opts = {}) {
      const sid = this.resolve(id, opts.surface);
      const s = this.manifest.sounds[sid];
      if (s.kind !== "loop") throw new Error(`orb-audio: "${sid}" is not a loop`);
      const cur = this._ambience[s.bus];
      if (cur && cur.id === sid) return cur;
      const ctx = this.context, t = ctx.currentTime, fade = opts.fade === undefined ? 1.5 : opts.fade;
      if (cur) fadeOut(cur, t, fade);
      const f = s.files[0], buf = this.buffers[sid][0];
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.loop = true;
      src.loopStart = f.loop_start / this.manifest.sample_rate;
      src.loopEnd = f.loop_end / this.manifest.sample_rate;
      const g = ctx.createGain();
      const level = opts.gain === undefined ? 1 : opts.gain;
      g.gain.setValueAtTime(fade > 0 ? 0 : level, t);
      if (fade > 0) g.gain.linearRampToValueAtTime(level, t + fade);
      src.connect(g);
      g.connect(this.buses[s.bus]);
      src.start(t, src.loopStart);
      const voice = { id: sid, source: src, gain: g, stop: (fd = fade) => { fadeOut(voice, ctx.currentTime, fd); if (this._ambience[s.bus] === voice) delete this._ambience[s.bus]; } };
      this._ambience[s.bus] = voice;
      return voice;
    }

    /** Stop the loop on `bus` (default "ambience"). */
    stopAmbience(bus = "ambience", fade = 1.5) { const v = this._ambience[bus]; if (v) v.stop(fade); }

    /** The loop playing on `bus`, or null. */
    currentAmbience(bus = "ambience") { const v = this._ambience[bus]; return v ? v.id : null; }

    setBusVolume(bus, v, ramp = 0.05) {
      const g = bus === "master" ? this.master : this.buses[bus];
      if (!g) throw new Error(`orb-audio: unknown bus "${bus}"`);
      const t = this.context.currentTime;
      g.gain.setValueAtTime(g.gain.value, t);
      g.gain.linearRampToValueAtTime(Math.max(0, v), t + ramp);
      g._target = Math.max(0, v);
    }

    getBusVolume(bus) {
      const g = bus === "master" ? this.master : this.buses[bus];
      if (!g) throw new Error(`orb-audio: unknown bus "${bus}"`);
      return g._target !== undefined ? g._target : g.gain.value;
    }

    /** Browsers start an AudioContext suspended until a user gesture: call this from one. */
    resume() { return this.context.resume ? this.context.resume() : Promise.resolve(); }
  }

  function fadeOut(voice, t, fade) {
    const g = voice.gain.gain;
    g.cancelScheduledValues && g.cancelScheduledValues(t);
    g.setValueAtTime(g.value, t);
    g.linearRampToValueAtTime(0, t + Math.max(0.005, fade));
    try { voice.source.stop(t + Math.max(0.005, fade) + 0.05); } catch (e) { /* already stopped */ }
  }

  function decode(ctx, data) {
    // Old Safari only has the callback form.
    return new Promise((ok, fail) => {
      const p = ctx.decodeAudioData(data, ok, fail);
      if (p && typeof p.then === "function") p.then(ok, fail);
    });
  }

  async function runLimited(jobs, k) {
    let next = 0;
    const worker = async () => { while (next < jobs.length) await jobs[next++](); };
    await Promise.all(Array.from({ length: Math.min(k, jobs.length) }, worker));
  }

  return { OrbAudio, Picker, validateManifest, FORMAT, VERSION };
});
