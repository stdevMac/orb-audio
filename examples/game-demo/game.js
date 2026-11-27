/* The Brook Cabin: a small top-down level for the ORB game pack.
 *
 * Walk on snow, gravel, a metal footbridge and the cabin's wooden floor; walk
 * into the cabin door to open it; pick up the six coins; the ambience crossfades
 * from the brook outside to the hearth inside. All sound goes through
 * runtime/orb-audio.js. No dependencies; the game logic runs under node too
 * (examples/game-demo/test/demo.test.cjs).
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.BrookCabin = api;
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // # wall   ~ brook   s snow   . gravel   m metal footbridge   w wood floor   D door   H hearth
  const MAP = [
    "########################",
    "#sssssss~~.............#",
    "#sssssss~~.............#",
    "#sssssss~~.....#########",
    "#sssssss~~.....#wwwwwww#",
    "#sssssss~~.....#wwwwwww#",
    "#.......mm.....#wwwwwww#",
    "#.......mm.....DwwwwwwH#",
    "#.......mm.....#wwwwwww#",
    "#.......~~.....#wwwwwww#",
    "#.......~~.....#########",
    "#.......~~.............#",
    "#.......~~.............#",
    "########################",
  ];
  const W = MAP[0].length, H = MAP.length;
  const SURFACE = { s: "snow", ".": "gravel", m: "metal", w: "wood", D: "wood" };
  const COINS = [[13, 2], [9, 7], [5, 9], [3, 2], [18, 5], [20, 8]];
  const START = [12.5, 11.5];
  const SPEED = 3.2;        // tiles per second
  const STRIDE = 0.8;       // tiles between footsteps
  const RADIUS = 0.3;
  const BUMP_COOLDOWN = 0.6;
  const CABIN = { x0: 16, x1: 23, y0: 4, y1: 10 };

  function createGame(opts = {}) {
    const audio = opts.audio || null;
    const log = opts.onEvent || (() => {});
    const state = {
      x: START[0], y: START[1], time: 0, walked: 0,
      doorOpen: false, coins: COINS.map(([x, y]) => ({ x: x + 0.5, y: y + 0.5, taken: false })),
      taken: 0, zone: null, surface: "gravel", lastBump: -10, message: "",
    };

    const tile = (tx, ty) => (tx < 0 || ty < 0 || tx >= W || ty >= H ? "#" : MAP[ty][tx]);
    const blocked = (tx, ty) => {
      const c = tile(tx, ty);
      return c === "#" || c === "~" || c === "H" || (c === "D" && !state.doorOpen);
    };

    function sound(id, o) {
      log({ t: state.time, sound: id, ...(o || {}) });
      if (audio) try { return audio.play(id, o); } catch (e) { log({ t: state.time, error: String(e) }); }
      return null;
    }

    function setZone() {
      const inside = state.x >= CABIN.x0 - 0.5 && state.x < CABIN.x1 && state.y >= CABIN.y0 && state.y < CABIN.y1;
      const z = inside ? "amb_hearth" : "amb_brook";
      if (z !== state.zone) {
        state.zone = z;
        log({ t: state.time, zone: z });
        if (audio) try { audio.ambience(z, { fade: 2.0 }); } catch (e) { log({ t: state.time, error: String(e) }); }
      }
    }

    // Move along one axis; returns the tile that stopped us, or null.
    function moveAxis(dx, dy) {
      const nx = state.x + dx, ny = state.y + dy;
      const ex = nx + Math.sign(dx) * RADIUS, ey = ny + Math.sign(dy) * RADIUS;
      const probes = dx !== 0
        ? [[Math.floor(ex), Math.floor(ny - RADIUS)], [Math.floor(ex), Math.floor(ny + RADIUS)]]
        : [[Math.floor(nx - RADIUS), Math.floor(ey)], [Math.floor(nx + RADIUS), Math.floor(ey)]];
      for (const [tx, ty] of probes) if (blocked(tx, ty)) return [tx, ty];
      state.x = nx; state.y = ny;
      return null;
    }

    function hit(t) {
      const [tx, ty] = t;
      if (tile(tx, ty) === "D" && !state.doorOpen) {
        state.doorOpen = true;
        state.message = "The door creaks open.";
        sound("door_open");
        return;
      }
      // a wall or the hearth: a thud, not more than one per BUMP_COOLDOWN; the brook's bank: none
      if (tile(tx, ty) !== "~" && state.time - state.lastBump >= BUMP_COOLDOWN) {
        state.lastBump = state.time;
        sound("bump", { gain: 0.7 });
      }
    }

    function update(dt, input) {
      state.time += dt;
      if (state.zone === null) setZone();
      let vx = (input.right ? 1 : 0) - (input.left ? 1 : 0);
      let vy = (input.down ? 1 : 0) - (input.up ? 1 : 0);
      if (vx && vy) { vx *= Math.SQRT1_2; vy *= Math.SQRT1_2; }
      const x0 = state.x, y0 = state.y;
      if (vx) { const h = moveAxis(vx * SPEED * dt, 0); if (h) hit(h); }
      if (vy) { const h = moveAxis(0, vy * SPEED * dt); if (h) hit(h); }
      const d = Math.hypot(state.x - x0, state.y - y0);
      state.surface = SURFACE[tile(Math.floor(state.x), Math.floor(state.y))] || state.surface;
      if (d > 0) {
        state.walked += d;
        if (state.walked >= STRIDE) {
          state.walked -= STRIDE;
          sound("footsteps", { surface: state.surface });
        }
      } else {
        state.walked = Math.min(state.walked, STRIDE * 0.6); // first step comes soon after starting again
      }
      for (const c of state.coins) {
        if (!c.taken && Math.hypot(c.x - state.x, c.y - state.y) < 0.55) {
          c.taken = true;
          state.taken++;
          sound("coin_pickup", { pan: Math.max(-1, Math.min(1, (c.x - W / 2) / W)) });
          if (state.taken === state.coins.length) {
            state.message = "All six coins. Well walked.";
            sound("ui_select");
          }
        }
      }
      setZone();
    }

    const COLORS = {
      "#": "#3b3a40", "~": "#2f6f9e", s: "#e8eef4", ".": "#a39a8a", m: "#8c959e", w: "#9a6b3f", D: "#6b4424", H: "#2a2220",
    };

    function render(ctx, cw, ch) {
      const ts = Math.floor(Math.min(cw / W, ch / (H + 1)));
      const ox = Math.floor((cw - ts * W) / 2), oy = ts;
      ctx.fillStyle = "#1c1b20";
      ctx.fillRect(0, 0, cw, ch);
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
        let c = MAP[y][x];
        const px = ox + x * ts, py = oy + y * ts;
        ctx.fillStyle = c === "D" && state.doorOpen ? COLORS.w : COLORS[c];
        ctx.fillRect(px, py, ts, ts);
        if (c === "~") { // ripples
          ctx.fillStyle = "rgba(255,255,255,0.18)";
          const k = (state.time * 1.5 + y * 0.7) % 1;
          ctx.fillRect(px + ts * 0.15, py + ts * k, ts * 0.5, 2);
        } else if (c === "m") { // bridge plates
          ctx.fillStyle = "#6f7880";
          ctx.fillRect(px, py + ts * 0.45, ts, 2);
        } else if (c === "w" || (c === "D" && state.doorOpen)) { // planks
          ctx.fillStyle = "#7f5631";
          ctx.fillRect(px, py + (x % 2 ? ts * 0.33 : ts * 0.66), ts, 1);
        } else if (c === ".") {
          ctx.fillStyle = "#8a8172";
          ctx.fillRect(px + ((x * 7 + y * 3) % 5) * ts / 6, py + ((x * 5 + y) % 4) * ts / 5, 2, 2);
        } else if (c === "H") { // hearth fire
          const f = 0.5 + 0.5 * Math.sin(state.time * 9 + Math.sin(state.time * 3.7));
          ctx.fillStyle = `rgb(${220 + 35 * f | 0},${90 + 60 * f | 0},30)`;
          ctx.beginPath(); ctx.arc(px + ts / 2, py + ts / 2, ts * (0.28 + 0.06 * f), 0, Math.PI * 2); ctx.fill();
        } else if (c === "D") {
          ctx.fillStyle = "#c9a23a";
          ctx.fillRect(px + ts * 0.65, py + ts * 0.45, 3, 3);
        }
      }
      for (const c of state.coins) if (!c.taken) {
        const bob = Math.sin(state.time * 4 + c.x) * ts * 0.05;
        ctx.fillStyle = "#f2c230";
        ctx.beginPath(); ctx.arc(ox + c.x * ts, oy + c.y * ts + bob, ts * 0.2, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "#a57d0c"; ctx.lineWidth = 2; ctx.stroke();
      }
      ctx.fillStyle = "#d8452e";
      ctx.beginPath(); ctx.arc(ox + state.x * ts, oy + state.y * ts, ts * RADIUS, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#f4f1ea";
      ctx.font = `${Math.max(12, ts * 0.45) | 0}px system-ui, sans-serif`;
      ctx.textBaseline = "middle";
      const zone = state.zone === "amb_hearth" ? "cabin (hearth)" : "outside (brook)";
      ctx.fillText(`coins ${state.taken}/${state.coins.length}   ${state.surface}   ${zone}   ${state.message}`, ox, ts / 2);
    }

    return { state, update, render, MAP, COINS, surfaceAt: (x, y) => SURFACE[tile(Math.floor(x), Math.floor(y))] };
  }

  return { createGame, MAP, COINS, START };
});
