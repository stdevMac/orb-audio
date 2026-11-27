// node --test runtime/test/   (no packages)
// ORB_PACK_DIR=/path/to/exported/pack also validates a real manifest.
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { OrbAudio, Picker, validateManifest } = require("../orb-audio.js");
const { MockAudioContext, seeded, fixtureManifest, mockFetch, validateSchema } = require("./helpers.cjs");

const schema = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "manifest.schema.json"), "utf8"));

async function loaded(opts = {}) {
  const m = fixtureManifest();
  const ctx = new MockAudioContext();
  if (opts.noOgg) ctx.noOgg = true;
  const fetch = mockFetch(m);
  const audio = new OrbAudio({ context: ctx, fetch, random: seeded(opts.seed || 1), codec: opts.codec });
  await audio.load("pack/manifest.json");
  return { audio, ctx, fetch, m };
}

test("fixture manifest validates against the schema and the runtime checks", () => {
  const m = fixtureManifest();
  assert.deepEqual(validateSchema(schema, m), []);
  assert.deepEqual(validateManifest(m), []);
});

test("an exported manifest validates (ORB_PACK_DIR)", { skip: !process.env.ORB_PACK_DIR }, () => {
  const m = JSON.parse(fs.readFileSync(path.join(process.env.ORB_PACK_DIR, "manifest.json"), "utf8"));
  assert.deepEqual(validateSchema(schema, m), []);
  assert.deepEqual(validateManifest(m), []);
  for (const s of Object.values(m.sounds)) for (const f of s.files) {
    assert.ok(fs.existsSync(path.join(process.env.ORB_PACK_DIR, f.wav)), f.wav);
    if (f.ogg) assert.ok(fs.existsSync(path.join(process.env.ORB_PACK_DIR, f.ogg)), f.ogg);
    assert.ok(f.true_peak_dbtp <= m.loudness.ceiling_dbtp + 0.1, `${f.wav} true peak ${f.true_peak_dbtp}`);
  }
});

test("schema and runtime reject broken manifests", () => {
  const bad = [
    [(m) => { m.version = 2; }, /version/],
    [(m) => { m.format = "x"; }, /format/],
    [(m) => { m.sounds.bump.files = []; }, /files/],
    [(m) => { m.sounds.bump.bus = "nope"; }, /bus/],
    [(m) => { delete m.sounds.amb_brook.files[0].loop_end; }, /loop/],
    [(m) => { m.sounds.amb_brook.files[0].loop_end = 10 ** 9; }, /loop points/],
    [(m) => { m.surface_groups.footsteps.surfaces.ice = "step_ice"; }, /unknown sound/],
    [(m) => { m.surface_groups.footsteps.default = "lava"; }, /default/],
    [(m) => { m.sounds.ui_click.weights = [1]; }, /weights/],
  ];
  for (const [mutate, re] of bad) {
    const m = fixtureManifest();
    mutate(m);
    const errs = validateManifest(m);
    assert.ok(errs.some((e) => re.test(e)), `${re}: ${errs}`);
  }
  const m = fixtureManifest();
  m.version = "1";
  assert.ok(validateSchema(schema, m).length > 0);
  const m2 = fixtureManifest();
  delete m2.sounds.bump.files[0].true_peak_dbtp;
  assert.ok(validateSchema(schema, m2).some((e) => /true_peak_dbtp/.test(e)));
});

test("load decodes every file, prefers ogg, falls back to wav", async () => {
  const { audio, ctx, fetch, m } = await loaded();
  const n = Object.values(m.sounds).reduce((a, s) => a + s.files.length, 0);
  assert.equal(ctx.decoded, n);
  assert.ok(fetch.calls.every((u) => !u.endsWith(".wav")));
  const b = await loaded({ noOgg: true });
  assert.equal(b.ctx.decoded, n);
  assert.ok(b.fetch.calls.some((u) => u.endsWith(".wav")));
  assert.equal(audio.buffers.bump.length, 4);
  const w = await loaded({ codec: "wav" });
  assert.ok(w.fetch.calls.filter((u) => u !== "pack/manifest.json").every((u) => u.endsWith(".wav")));
});

test("load refuses an invalid manifest", async () => {
  const m = fixtureManifest();
  m.version = 9;
  const audio = new OrbAudio({ context: new MockAudioContext(), fetch: mockFetch(m) });
  await assert.rejects(audio.load("pack/manifest.json"), /version/);
});

test("no immediate repeat over 10,000 plays, every take used", async () => {
  const { audio, m } = await loaded({ seed: 7 });
  for (const id of Object.keys(m.sounds)) {
    if (m.sounds[id].kind !== "oneshot") continue;
    let last = -1, repeats = 0;
    const count = new Array(m.sounds[id].files.length).fill(0);
    for (let i = 0; i < 10000; i++) {
      const v = audio.play(id);
      if (v.take === last) repeats++;
      last = v.take;
      count[v.take]++;
    }
    assert.equal(repeats, 0, id);
    assert.ok(count.every((c) => c > 0), `${id}: ${count}`);
    if (!m.sounds[id].weights) {
      // a shuffle bag: every take within one bag's worth of the mean
      const mean = 10000 / count.length;
      assert.ok(count.every((c) => Math.abs(c - mean) <= count.length), `${id}: ${count}`);
    }
  }
});

test("weighted picks follow the weights and never repeat", () => {
  const p = new Picker(3, [6, 3, 1], seeded(3));
  let last = -1;
  const c = [0, 0, 0];
  for (let i = 0; i < 10000; i++) { const k = p.next(); assert.notEqual(k, last); last = k; c[k]++; }
  assert.ok(c[0] > c[1] && c[1] > c[2] && c[2] > 0, String(c));
  const one = new Picker(1, null, seeded(1));
  assert.equal(one.next(), 0);
  assert.equal(one.next(), 0);
});

test("every surface resolves; an unknown surface gets the default; unknown ids throw", async () => {
  const { audio, m } = await loaded();
  for (const [g, d] of Object.entries(m.surface_groups)) {
    for (const [surf, sid] of Object.entries(d.surfaces)) {
      assert.equal(audio.resolve(g, surf), sid);
      const v = audio.play(g, { surface: surf });
      assert.equal(v.sound, sid);
      assert.ok(m.sounds[sid].files[v.take]);
      assert.equal(v.source.buffer.src, m.sounds[sid].files[v.take].ogg);
    }
    assert.equal(audio.resolve(g, "lava"), d.surfaces[d.default]);
    assert.equal(audio.resolve(g), d.surfaces[d.default]);
  }
  assert.throws(() => audio.play("nope"), /unknown sound/);
});

test("pitch and gain jitter stay in range; overrides are honoured", async () => {
  const { audio, m } = await loaded({ seed: 11 });
  const s = m.sounds.bump;
  let lo = Infinity, hi = -Infinity, glo = Infinity, ghi = -Infinity;
  for (let i = 0; i < 2000; i++) {
    const v = audio.play("bump");
    lo = Math.min(lo, v.rate); hi = Math.max(hi, v.rate);
    glo = Math.min(glo, v.gainDb); ghi = Math.max(ghi, v.gainDb);
    assert.equal(v.source.playbackRate.value, v.rate);
  }
  assert.ok(lo >= 1 / (1 + s.pitch_jitter) - 1e-12 && hi <= 1 + s.pitch_jitter + 1e-12, `${lo} ${hi}`);
  assert.ok(hi - lo > s.pitch_jitter, "jitter actually spreads");
  assert.ok(glo >= -s.gain_jitter_db && ghi <= 0, `${glo} ${ghi}`);
  const v = audio.play("bump", { pitch: 1, gainDb: 0, gain: 0.5, pan: -0.3 });
  assert.equal(v.rate, 1);
  assert.equal(v.source.outputs[0].gain.value, 0.5);
  assert.equal(v.source.outputs[0].outputs[0].pan.value, -0.3);
});

test("routing: one-shots reach their bus, buses reach the master", async () => {
  const { audio, ctx } = await loaded();
  const v = audio.play("ui_select");
  assert.equal(v.source.outputs[0].outputs[0], audio.buses.ui);
  assert.equal(audio.buses.ui.outputs[0], audio.master);
  assert.equal(audio.master.outputs[0], ctx.destination);
});

test("loops are gapless (native loop, manifest loop points) and crossfade between zones", async () => {
  const { audio, ctx, m } = await loaded();
  const a = audio.ambience("amb_brook", { fade: 2 });
  assert.equal(a.source.loop, true);
  const f = m.sounds.amb_brook.files[0];
  assert.equal(a.source.loopStart, f.loop_start / m.sample_rate);
  assert.equal(a.source.loopEnd, f.loop_end / m.sample_rate);
  assert.equal(audio.currentAmbience(), "amb_brook");
  assert.equal(audio.ambience("amb_brook"), a, "same zone again keeps the voice");
  ctx.currentTime = 10;
  const b = audio.play("amb_hearth", { fade: 3 });
  assert.equal(audio.currentAmbience(), "amb_hearth");
  assert.deepEqual(a.gain.gain.events.at(-1), ["ramp", 0, 13]);
  assert.deepEqual(b.gain.gain.events.at(-1), ["ramp", 1, 13]);
  assert.ok(ctx.stopped.some((s) => s.node === a.source && s.when > 13));
  audio.stopAmbience("ambience", 1);
  assert.equal(audio.currentAmbience(), null);
  assert.throws(() => audio.ambience("bump"), /not a loop/);
});

test("per-bus volume", async () => {
  const { audio } = await loaded();
  audio.setBusVolume("sfx", 0.25);
  audio.setBusVolume("master", 0.5);
  assert.equal(audio.getBusVolume("sfx"), 0.25);
  assert.equal(audio.getBusVolume("master"), 0.5);
  assert.equal(audio.getBusVolume("ui"), 1);
  audio.setBusVolume("ambience", -1);
  assert.equal(audio.getBusVolume("ambience"), 0);
  assert.throws(() => audio.setBusVolume("nope", 1), /unknown bus/);
});
