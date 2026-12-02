// node --test examples/game-demo/test/   (no packages)
// Plays the level end to end with a mocked AudioContext, then runs index.html's
// own inline script in a vm with a fake DOM and clicks Start.
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { OrbAudio } = require("../../../runtime/orb-audio.js");
const { MockAudioContext, seeded, fixtureManifest, mockFetch } = require("../../../runtime/test/helpers.cjs");
const { createGame } = require("../game.js");

const DEMO = path.join(__dirname, "..");
const manifestFor = () => {
  const p = process.env.ORB_PACK_DIR && path.join(process.env.ORB_PACK_DIR, "manifest.json");
  return p && fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, "utf8")) : fixtureManifest();
};

// a canvas 2D context that records calls and checks the arguments are finite numbers
function mockCanvas() {
  const calls = {};
  return new Proxy({ calls }, {
    get(t, k) {
      if (k in t) return t[k];
      return (...a) => {
        calls[k] = (calls[k] || 0) + 1;
        for (const v of a) if (typeof v === "number" && !Number.isFinite(v)) throw new Error(`${String(k)}: ${a}`);
      };
    },
    set(t, k, v) { t[k] = v; return true; },
  });
}

// walk to each waypoint at 60 fps; a waypoint with `push` keeps pushing into a wall for that many seconds
const ROUTE = [
  [12.5, 2.5], [13.5, 2.5],                 // gravel, coin
  [12.5, 7.5], [9.5, 7.5],                  // footbridge coin (metal)
  [7.5, 7.5], [5.5, 9.5],                   // gravel coin
  [3.5, 6.5], [3.5, 2.5],                   // snow coin
  [3.5, 7.5], [12.5, 7.5],                  // back over the bridge
  [17.5, 7.5],                              // into the door (it opens), cabin floor
  [18.5, 5.5], [20.5, 8.5],                 // wood coins
  [21.5, 7.5], [23, 7.5, { push: 1.5 }],    // into the hearth: a bump
  [14.5, 7.5], [12.5, 9.5],                 // out again: back to the brook
];

function walk(game, route) {
  const dt = 1 / 60;
  for (const [x, y, o] of route) {
    let t = 0;
    const limit = (o && o.push) || 20;
    while (t < limit) {
      const dx = x - game.state.x, dy = y - game.state.y;
      if (!o && Math.abs(dx) < 0.08 && Math.abs(dy) < 0.08) break;
      game.update(dt, { right: dx > 0.04, left: dx < -0.04, down: dy > 0.04, up: dy < -0.04 });
      t += dt;
    }
    assert.ok(o || t < limit, `stuck on the way to ${x},${y} at ${game.state.x.toFixed(2)},${game.state.y.toFixed(2)}`);
  }
}

test("the level plays end to end: surfaces, door, coins, zones", async () => {
  const m = manifestFor();
  const ctx = new MockAudioContext();
  const audio = new OrbAudio({ context: ctx, fetch: mockFetch(m), random: seeded(5) });
  await audio.load("pack/manifest.json");
  const events = [];
  const game = createGame({ audio, onEvent: (e) => events.push(e) });
  const canvas = mockCanvas();
  const origUpdate = game.update;
  let frames = 0;
  // the audio clock follows game time (a zone left and re-entered within a fade revives the fading loop)
  game.update = (d, i) => { ctx.currentTime += d; origUpdate(d, i); if (++frames % 7 === 0) game.render(canvas, 1280, 720); };
  walk(game, ROUTE);

  assert.deepEqual(events.filter((e) => e.error), []);
  const sounds = events.filter((e) => e.sound);
  const surfaces = new Set(sounds.filter((e) => e.sound === "footsteps").map((e) => e.surface));
  assert.deepEqual([...surfaces].sort(), ["gravel", "metal", "snow", "wood"]);
  assert.equal(sounds.filter((e) => e.sound === "door_open").length, 1);
  assert.equal(sounds.filter((e) => e.sound === "coin_pickup").length, 6);
  assert.equal(game.state.taken, 6);
  assert.equal(sounds.filter((e) => e.sound === "ui_select").length, 1);
  assert.ok(sounds.some((e) => e.sound === "bump"));
  const zones = events.filter((e) => e.zone).map((e) => e.zone);
  assert.deepEqual(zones, ["amb_brook", "amb_hearth", "amb_brook"]);
  assert.equal(audio.currentAmbience(), "amb_brook");
  // every footstep reached a real take of the surface's sound, and loops were started looping
  const steps = ctx.started.filter((s) => /step_/.test(s.node.buffer.src));
  assert.equal(steps.length, sounds.filter((e) => e.sound === "footsteps").length);
  const loops = ctx.started.filter((s) => /amb_/.test(s.node.buffer.src));
  assert.equal(loops.length, 3);
  assert.ok(loops.every((s) => s.node.loop && s.node.loopEnd > s.node.loopStart));
  // no back-to-back identical takes per sound
  const last = {};
  for (const s of ctx.started) {
    const id = s.node.buffer.src.replace(/_\d+\.(ogg|wav)$/, "");
    if (!/amb_/.test(id)) assert.notEqual(last[id], s.node.buffer.src, `repeat ${s.node.buffer.src}`);
    last[id] = s.node.buffer.src;
  }
  assert.ok(canvas.calls.fillRect > 0 && canvas.calls.fillText > 0);
});

test("footstep spacing follows the stride, and standing still is silent", () => {
  const events = [];
  const game = createGame({ onEvent: (e) => events.push(e) });
  for (let i = 0; i < 60; i++) game.update(1 / 60, { up: true }); // 3.2 tiles
  const n = events.filter((e) => e.sound === "footsteps").length;
  assert.ok(n >= 3 && n <= 4, String(n));
  const before = events.length;
  for (let i = 0; i < 120; i++) game.update(1 / 60, {});
  assert.equal(events.length, before);
});

test("index.html's script runs in a fake browser and starts the game", async () => {
  const html = fs.readFileSync(path.join(DEMO, "index.html"), "utf8");
  const inline = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((x) => x[1]);
  assert.equal(inline.length, 1);
  const srcs = [...html.matchAll(/<script src="([^"]+)"><\/script>/g)].map((x) => path.join(DEMO, x[1]));
  const m = manifestFor();
  const els = {};
  const el = (id) => els[id] || (els[id] = {
    id, value: id.startsWith("v-") ? "0.5" : "", textContent: "", disabled: false, clientWidth: 800, clientHeight: 500,
    width: 0, height: 0, handlers: {}, removed: false,
    addEventListener(k, f) { (this.handlers[k] = this.handlers[k] || []).push(f); },
    remove() { this.removed = true; },
    getContext: () => mockCanvas(),
  });
  const rafs = [];
  const win = {
    document: { getElementById: el },
    AudioContext: MockAudioContext,
    fetch: mockFetch(m),
    requestAnimationFrame: (f) => rafs.push(f),
    devicePixelRatio: 2,
    addEventListener: () => {},
    console, Math, JSON, Promise, Error, String, Number, Object, Array, Set, Map,
  };
  win.self = win; win.window = win; win.globalThis = win;
  const context = vm.createContext(win);
  for (const s of srcs) vm.runInContext(fs.readFileSync(s, "utf8"), context, { filename: s });
  vm.runInContext(inline[0], context, { filename: "index.html" });
  assert.ok(typeof win.OrbAudio === "function" && win.BrookCabin);
  await Promise.all(el("go").handlers.click.map((f) => f()));
  assert.equal(el("err").textContent, "");
  assert.ok(el("start").removed);
  // run a second of frames
  for (let i = 0; i < 60 && rafs.length; i++) rafs.shift()(i * 16.7);
  assert.ok(rafs.length > 0, "the frame loop keeps scheduling itself");
  el("v-sfx").value = "0.2";
  el("v-sfx").handlers.input[0]();
  el("v-sfx").handlers.change[0]();
});

// index.html in a vm with a fake DOM; `opts.AudioContext` and `opts.dpr` vary the browser
async function startIndex(opts = {}) {
  const html = fs.readFileSync(path.join(DEMO, "index.html"), "utf8");
  const inline = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  const els = {};
  const sizes = [];
  const el = (id) => els[id] || (els[id] = {
    id, value: "1", textContent: "", disabled: false, clientWidth: 853, clientHeight: 507, handlers: {}, removed: false,
    _w: 0, _h: 0,
    get width() { return this._w; }, set width(v) { this._w = Math.floor(v); sizes.push(["w", v]); },
    get height() { return this._h; }, set height(v) { this._h = Math.floor(v); sizes.push(["h", v]); },
    addEventListener(k, f) { (this.handlers[k] = this.handlers[k] || []).push(f); },
    remove() { this.removed = true; }, getContext: () => mockCanvas(),
  });
  const rafs = [], winHandlers = {};
  const win = {
    document: { getElementById: el }, AudioContext: opts.AudioContext || MockAudioContext, fetch: mockFetch(manifestFor()),
    requestAnimationFrame: (f) => rafs.push(f), devicePixelRatio: opts.dpr || 1,
    addEventListener: (k, f) => { (winHandlers[k] = winHandlers[k] || []).push(f); },
  };
  win.self = win;
  const context = vm.createContext(win);
  vm.runInContext(fs.readFileSync(path.join(DEMO, "../../runtime/orb-audio.js"), "utf8"), context);
  vm.runInContext(fs.readFileSync(path.join(DEMO, "game.js"), "utf8"), context);
  vm.runInContext(inline, context);
  const done = Promise.all(el("go").handlers.click.map((f) => f()));
  const r = await Promise.race([done.then(() => "done"), new Promise((ok) => setTimeout(() => ok("hung"), 500))]);
  return { r, el, rafs, sizes, winHandlers };
}

// Browser check: in headless Firefox (no audio device) AudioContext.resume() never settles; index.html
// awaited it before loading, so the page stayed on "Loading sounds..." for ever.
test("index.html starts even when AudioContext.resume() never settles, and says sound is paused", async () => {
  class Stuck extends MockAudioContext {
    constructor() { super(); this.state = "suspended"; }
    resume() { this.resumed = (this.resumed || 0) + 1; return new Promise(() => {}); }
  }
  const { r, el, winHandlers } = await startIndex({ AudioContext: Stuck });
  assert.equal(r, "done", "the Start handler hung");
  assert.ok(el("start").removed);
  assert.match(el("err").textContent, /paused/);
  assert.ok(winHandlers.pointerdown && winHandlers.keydown, "resumes on the next gesture");
});

// Browser check: at devicePixelRatio 1.5 the canvas was resized (and cleared) on every frame, because
// clientWidth * dpr is fractional and canvas.width is an integer.
test("index.html sizes the canvas once at a fractional devicePixelRatio", async () => {
  const { r, rafs, sizes } = await startIndex({ dpr: 1.5 });
  assert.equal(r, "done");
  for (let i = 0; i < 30 && rafs.length; i++) rafs.shift()(i * 16.7);
  assert.deepEqual(sizes, [["w", Math.round(853 * 1.5)], ["h", Math.round(507 * 1.5)]]);
});

// Browser check: overlapping one-shots (coin + footstep + UI) over the hearth peaked at +0.2 dBFS on the
// master: the demo now leaves 3 dB of headroom on the master bus.
test("index.html leaves headroom on the master bus", async () => {
  const gains = [];
  class Spy extends MockAudioContext { createGain() { const g = super.createGain(); gains.push(g); return g; } }
  const { r } = await startIndex({ AudioContext: Spy });
  assert.equal(r, "done");
  const master = gains.find((g) => g.outputs.some((n) => n.kind === "destination"));
  assert.ok(master, "a master gain feeds the destination");
  assert.ok(Math.abs(master.gain.valueAt(1) - 0.7) < 1e-9, String(master.gain.valueAt(1)));
});

// Browser check: the page asked for /favicon.ico, a failed request (404) on every load.
test("index.html declares its icon (no favicon.ico request)", () => {
  const html = fs.readFileSync(path.join(DEMO, "index.html"), "utf8");
  assert.match(html, /<link rel="icon" href="data:,">/);
});

test("index.html reports a missing pack instead of throwing", async () => {
  const html = fs.readFileSync(path.join(DEMO, "index.html"), "utf8");
  const inline = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  const els = {};
  const el = (id) => els[id] || (els[id] = { id, value: "1", textContent: "", handlers: {},
    addEventListener(k, f) { (this.handlers[k] = this.handlers[k] || []).push(f); }, remove() {}, getContext: () => mockCanvas() });
  const win = { document: { getElementById: el }, AudioContext: MockAudioContext,
    fetch: async () => ({ ok: false, status: 404 }), requestAnimationFrame: () => {}, addEventListener: () => {} };
  win.self = win;
  const context = vm.createContext(win);
  vm.runInContext(fs.readFileSync(path.join(DEMO, "../../runtime/orb-audio.js"), "utf8"), context);
  vm.runInContext(fs.readFileSync(path.join(DEMO, "game.js"), "utf8"), context);
  vm.runInContext(inline, context);
  await el("go").handlers.click[0]();
  assert.match(el("err").textContent, /404/);
  assert.match(el("err").textContent, /README/);
});
