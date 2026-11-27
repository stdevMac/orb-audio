# v11 vocabulary freeze proposal (P13)

Status: proposal. Everything below comes from `src/orb/semantics.py`. The
tokenizer, the grammar mask, the remap and the resolver all derive from that one
file, so a change to a list is one edit there.

The planner fine-tune freezes these lists. After it trains, a list can only
grow at the end of its family, and every growth needs a remap.

## Token stream

```
SPEC DUR dddd TEX tex [BEDLVL lvl] MOOD mood [SPACE space] EVENTS
  EVENT role [ACT a] [OBJ o] [MAT m] [ON m] [KIND k]
        [SIZE lvl] [FORCE lvl] [RATE lvl] [PITCH lvl] [TONE lvl]
        T dddd D dddd G gain P pan S hh [DIST d] [MOVE mv]
END_EVENTS END_SPEC
```

The parts in brackets are optional and keep this order. If a Spec sets none of
the new fields, it encodes to exactly the v10 token names in the v10 order.

## Final lists

### Roles: 29 appended after the 120 legacy roles (EVENT_ROLES 120 -> 149)

| role | kind | character | apex | gain dB | dur s | engine preset |
|---|---|---|---|---|---|---|
| act | (from its action) | physical, everyday | (action) | (action) | (action) | solids/* via (action, obj, material, on) |
| unknown | hit | unsupported, silent | 0 | -12 | 1.0 | renders silence, keeps its time |
| bubbles | continuous | bubbling, liquid | 0 | -14 | 3 | liquids/bubbles |
| drain | continuous | gurgling, draining | 0 | -14 | 4 | liquids/drain |
| trickle | continuous | trickling, gentle | 0 | -16 | 4 | liquids/trickle |
| bottle_fill | continuous | filling, rising | 0 | -14 | 3 | liquids/fill |
| blender | continuous | whirring, grinding | 0 | -12 | 4 | rotary/blender |
| circular_saw | continuous | screaming, whining | 0 | -10 | 3 | rotary/circular_saw |
| fan | continuous | whirring, steady | 0 | -18 | 5 | rotary/fan |
| hair_dryer | continuous | blowing, whining | 0 | -14 | 4 | rotary/hair_dryer |
| motor_hum | continuous | humming, steady | 0 | -18 | 5 | rotary/motor_hum |
| small_motor | continuous | buzzing, whirring | 0 | -16 | 2 | rotary/motor_small |
| electric_toothbrush | continuous | buzzing, high | 0 | -16 | 3 | rotary/toothbrush |
| engine_rev | **hit** | revving, roaring | 0.5 | -8 | 2.5 | rotary/engine_rev |
| hail | continuous | pelting, icy | 0 | -12 | 5 | granular/hail |
| sand_pour | continuous | pouring, grainy | 0 | -16 | 3 | granular/sand |
| zipper | **hit** | zipping, toothy | 0 | -14 | 1 | granular/zipper |
| rain_on_roof | continuous | drumming, pattering | 0 | -14 | 5 | granular/rain_on_surface |
| hiss | continuous | hissing, steady | 0 | -16 | 3 | air/hiss |
| steam | continuous | hissing, steaming | 0 | -14 | 3 | air/steam |
| spray | **hit** | spraying, hissing | 0 | -14 | 1.2 | air/spray |
| wind_howl | continuous | howling, cold | 0.4 | -12 | 5 | air/howl |
| wind_whistle | continuous | whistling, thin | 0.4 | -16 | 4 | air/whistle |
| trees_rustle | continuous | rustling, leafy | 0 | -16 | 5 | air/trees |
| hand_clap | hit | sharp, dry | 0 | -10 | 0.3 | (none yet: silence) |
| finger_snap | hit | tight, crisp | 0 | -14 | 0.2 | (none yet: silence) |
| kettle_whistle | continuous | rising, piercing | 0.6 | -14 | 4 | (none yet: silence) |
| electric_buzz | continuous | steady, harsh | 0 | -18 | 3 | (none yet: silence) |
| electric_spark | hit | sharp, crackling | 0 | -12 | 0.5 | (none yet: silence) |

The last five (added at the freeze) have no engine preset yet. Their table row
has no candidate and no stand-in, so they render silence and the report says
so. No legacy role is close enough to stand in honestly.

**Hit / continuous split for the new named roles** (`semantics.V11_ROLE_KIND`,
in the same sense as `freetext.COUNTABLE` / `CONTINUOUS`):
- hit (counted, "two zips"): `engine_rev`, `zipper`, `spray`, `hand_clap`,
  `finger_snap`, `electric_spark`, `unknown`.
  Each one is a single gesture with a start and an end. velcro_rip and
  paper_tear are COUNTABLE in freetext for the same reason.
- continuous (has a rate or a length, not a count): bubbles, drain, trickle,
  bottle_fill, blender, circular_saw, fan, hair_dryer, motor_hum, small_motor,
  electric_toothbrush, hail, sand_pour, rain_on_roof, hiss, steam, wind_howl,
  wind_whistle, trees_rustle, kettle_whistle, electric_buzz. These match the legacy machines (drill, chainsaw,
  vacuum_cleaner) and the legacy liquids (tap_running, boiling_water), which are
  CONTINUOUS in freetext.
- `act` takes its kind from its action (table below).

### Per-action style (`semantics.ACTION_STYLE`; `act` takes its EVENT_STYLE row from this)

Each row is set close to the legacy role it generalises. Apex is 0 for impacts.

| action | kind | dur s | gain dB | apex | nearest legacy role(s) |
|---|---|---|---|---|---|
| hit | hit | 0.8 | -10 | 0 | metal_clang, knock |
| tap | hit | 0.25 | -16 | 0 | finger tap, quieter than knock |
| knock | hit | 0.7 | -12 | 0 | knock |
| drop | hit | 1.5 | -14 | 0 | coin_drop |
| bounce | hit | 2.0 | -10 | 0 | bouncing_ball |
| place | hit | 1.0 | -10 | 0 | cup_set_down |
| clink | hit | 0.8 | -12 | 0 | cutlery_clink, glass clink |
| break | hit | 1.6 | -8 | 0 | glass_break |
| crack | hit | 1.0 | -10 | 0 | branch_snap |
| snap | hit | 0.6 | -10 | 0 | branch_snap |
| crush | hit | 1.2 | -10 | 0 | can crush |
| crumple | continuous | 2.0 | -14 | 0 | paper_rustle, plastic_bag_rustle |
| tear | hit | 1.5 | -10 | 0 | paper_tear |
| scrape | hit | 1.5 | -12 | 0 | chair_scrape |
| scratch | continuous | 2.0 | -16 | 0 | scratching |
| drag | continuous | 2.5 | -12 | 0 | chair_scrape (longer) |
| slide | hit | 1.2 | -12 | 0 | drawer slide |
| rub | continuous | 2.0 | -16 | 0 | |
| squeak | hit | 0.6 | -14 | 0 | |
| creak | hit | 2.0 | -14 | 0.5 | wood_creak, door_open_creak |
| roll | continuous | 2.0 | -14 | 0 | skateboard_roll |
| spin | continuous | 2.5 | -14 | 0 | |
| wobble | continuous | 1.5 | -14 | 0 | |
| rattle | continuous | 1.5 | -12 | 0 | coins_jingle |
| shake | continuous | 2.0 | -12 | 0 | coins_jingle |
| stir | continuous | 3.0 | -16 | 0 | |
| open | hit | 1.0 | -12 | 0 | can_opening |
| close | hit | 1.0 | -10 | 0 | cabinet_close |
| rustle | continuous | 2.0 | -16 | 0 | plastic_bag_rustle, paper_rustle |
| lock | hit | 0.6 | -14 | 0 | (lock, unlock, latch, bolt, a key turning) |

An act event with no action is invalid, so act's own EVENT_STYLE row
(`ACT_STYLE`: physical, everyday / 0 / -12 / 1.0) exists only to satisfy
`set(EVENT_STYLE) == set(EVENT_ROLES)`. `grammar.event_style(role, action)`
returns the action row.

### Beds: 18 appended after the 13 legacy beds (TEXTURES 13 -> 31)

office_hvac, server_room, airplane_cabin, car_interior, underwater, spaceship,
desert_wind, blizzard, cafe, kitchen, workshop, subway, train_interior, harbor,
storm, cave, city_night, campfire

| bed | engine candidate | legacy stand-in |
|---|---|---|
| office_hvac | rotary/fan | room_cold |
| server_room | rotary/fan | room_cold |
| airplane_cabin | (none) | drone |
| car_interior | rotary/engine_idle | drone |
| underwater | liquids/bubbles | drone |
| spaceship | rotary/motor_hum | sci_fi |
| desert_wind | air/wind | wind |
| blizzard | air/howl | wind |
| cafe | granular/cutlery | city_hum |
| kitchen | (none) | room_cold |
| workshop | (none) | room_cold |
| subway | (none) | city_hum |
| train_interior | (none) | drone |
| harbor | (none) | ocean |
| storm | granular/rain | rain |
| cave | liquids/drip_water | drone |
| city_night | (none) | city_hum |
| campfire | granular/fire | fire |

### Event fields (value families)

| marker | field | family | values | count |
|---|---|---|---|---|
| ACT | action | act | the 30 actions above | 30 |
| OBJ | obj | obj | bottle cup plate bowl jar vase pan pot lid tray can bucket barrel bin coin keys chain cutlery dice marble ball pebble rock block stick branch plank log box crate door gate drawer cabinet table chair tile pane sheet bar pipe wheel pills book pencil bag lightbulb cube card | 49 |
| MAT | material | mat | wood metal glass ceramic stone plastic cardboard paper rubber ice concrete brick fabric leather carpet foil grass sand gravel dirt mud snow leaves water | 24 |
| ON | on (surface) | mat | (shared with MAT) | 0 new |
| KIND | kind (unknown only) | kind | voice animal music machine other | 5 |
| SIZE FORCE RATE PITCH TONE | size force rate pitch tone | lvl | vlow low high vhigh (absent = normal) | 4 |
| BEDLVL | Spec.bed_level | lvl | (shared) | 0 new |
| MOVE | motion | move | approach recede pass_lr pass_rl fade_in fade_out | 6 |

Validation (`semantics.event_semantic_errors`):
- act needs an action. action and obj are allowed only on act.
- unknown needs a kind and takes nothing else (no material, modifiers or motion).
- kind is allowed only on unknown.
- material, on, the five modifiers and motion are allowed on any named role.
- bed_level needs a bed (texture is not `none`).

The `voice` and `animal` values of KIND exist only so the planner can say
"I cannot make this" and render silence. They add no vocal or animal sound to
any list.

## Counts and vocabulary size

| block | v10 | v11 |
|---|---|---|
| specials, bytes, digits, moods, spaces, dist, ... (unchanged) | 365 | 365 |
| roles | 120 | 149 (+29) |
| beds | 13 | 31 (+18) |
| markers | 0 | 12 (BEDLVL ACT OBJ MAT ON KIND SIZE FORCE RATE PITCH TONE MOVE) |
| value tokens | 0 | 118 (act 30 + obj 49 + mat 24 + kind 5 + lvl 4 + move 6) |
| **total** | **498** | **675** (+177) |

The new roles are appended at the end of the role block, and the new beds after
the existing texture block. The marker and value families come after DIST.
Token ids after the role block shift (TEXEXT, NOBED, SPACE, DIST), but names do
not change, and the remap is by name. `src/orb/model/vocab_v10.txt` freezes the
498 v10 names, as `vocab_v9.txt` froze the 468.

MAX_EVENTS: 8 -> 16 in the Spec, the tokenizer and every grammar mask.
`semantics.LEGACY_MAX_EVENTS = 8` keeps the seeded samplers (`sample_spec`,
`sample_scene`, freetext) drawing exactly as before.

## Changes from the starting lists, with reasons

1. **Added role `bottle_fill`** (liquids/fill). Without it, pour and fill would
   both resolve to pouring_water. A vessel filling up, with its rising pitch, is
   a sound people ask for by name.
2. **Added role `wind_whistle`** (air/whistle). The air whistle preset is wind
   whistling through a gap, not a referee whistle (legacy whistle_blow), and no
   other role or bed reaches it.
3. **Added role `small_motor`** (rotary/motor_small). It is a small DC motor (a
   toy or a gadget fan). It is distinct from motor_hum, the large steady hum.
   The meaning is my reading of the preset name (see open question 3).
4. **Dropped candidate role `paper_crumple`**. `act` with crumple / - / paper
   says the same sound exactly, and two names for one sound split the
   training signal.
5. **Did not add candidate roles that a legacy role already covers**: boiling,
   pour, shower, splash, tap_running, toilet_flush, chainsaw, drill, helicopter,
   lawn_mower, vacuum, engine_idle, the footsteps, frying, keyboard, paper_tear,
   plastic_bag, rain_on_window, velcro, whoosh, fire, cutlery, bathtub and
   drip. `docs/internal/vocab-overlap.tsv` lists the address of each of the 131
   presets.
6. MATERIALS, LEVELS, MOTIONS and UNKNOWN_KINDS are unchanged from the starting
   lists. At the freeze, ACTIONS gained `rustle` and `lock`, OBJECTS gained
   `card`, and the named roles gained hand_clap, finger_snap, kettle_whistle,
   electric_buzz and electric_spark (each appended at the end of its list).
7. **Convention:** obj=cup with material=glass means a drinking glass
   (solids/break_glass, hit_glass_cup). marble is always the glass toy.

## Legacy-exact act addresses

These act triples (`semantics.LEGACY_EXACT`) name a sound that a legacy role
already makes. **The legacy role is the only form that labels and the data
builder write.** The resolver renders an act event at one of these addresses
exactly as the legacy role does, after `semantics.OBJECT_MATERIAL` fills a
missing material (so knock / door / - is `knock`).

| act address | legacy role |
|---|---|
| knock / door / wood | knock |
| creak / - / wood | wood_creak |
| creak / door / wood | door_open_creak |
| drop / coin / metal | coin_drop |
| break / cup / glass | glass_break |
| rattle / coin / metal | coins_jingle |
| snap / branch / wood | branch_snap |
| tear / - / paper | paper_tear |
| rustle / bag / plastic | plastic_bag_rustle |
| rustle / - / paper | paper_rustle |

### Default material per object (`semantics.OBJECT_MATERIAL`)

The material the resolver assumes when an act event names an object and no
material. Every object has one.

| material | objects |
|---|---|
| glass | bottle, jar, marble, pane, lightbulb |
| ceramic | cup, plate, bowl, vase, tile |
| metal | pan, pot, lid, tray, can, bucket, bin, coin, keys, chain, cutlery, gate, sheet, bar, pipe |
| plastic | dice, wheel, pills, bag |
| wood | barrel, block, stick, branch, plank, log, crate, door, drawer, cabinet, table, chair, pencil |
| stone | pebble, rock |
| rubber | ball |
| cardboard | box |
| ice | cube |
| paper | book, card |

`solids/roll_wheel` sits at roll / wheel / plastic (a plastic wheel on a stone
floor).

## For the data builder

- Import every list from `orb.semantics` and never copy one. `V11_ROLES`,
  `NEW_TEXTURES`, `ACTION_STYLE`, `V11_ROLE_KIND` and `EVENT_FIELDS` (token
  order) are the sources.
- Use `LEGACY_N_ROLES = 120`, `LEGACY_N_TEXTURES = 13` and
  `LEGACY_MAX_EVENTS = 8` to reproduce v10 data exactly. `grammar.MAX_EVENTS`
  is now 16.
- `freetext.py` still caps at 8 events (`LEGACY_MAX_EVENTS`, renamed import).
  Its TEXTURES_ALL and its role tables are legacy only.
- An act event takes its timing and level from `ACTION_STYLE[action]`
  (`grammar.event_style(role, action)`).

## Questions (answered at the freeze)

1. **engine_rev, zipper and spray stay hit.**
2. **All 18 beds stay**, including the seven without an engine candidate
   (airplane_cabin, kitchen, workshop, subway, train_interior, harbor,
   city_night). They render their legacy stand-in bed until an engine bed
   exists.
3. **small_motor and wind_whistle** are right as read.
4. **drag_box is cardboard.**
5. **bed_level** is a gain offset on the default bed level: vlow -12, low -6,
   high +6, vhigh +12 dB (`orb.semantics.BED_LEVEL_DB`). Accepted for now. It
   works for every bed, legacy or v11. A hand-written `bed_db` overrides it.
6. **Context length: 1536.** A plain event costs 19 tokens. A typical act
   event (action, obj, on) costs 25. An event with every field, plus DIST and
   MOVE, costs 41. The Spec header and footer cost 14 (18 with a bed level and
   a space). `spec_tokenizer.worst_case_spec_tokens()` walks the grammar and
   gives the worst Spec body: **674 tokens** (16 events, every field), pinned by
   a test. `MAX_CAPTION_BYTES = 850` is the largest round number that keeps
   prompt + worst Spec + BOS/SEP/EOS within 1536 (850 + 674 + 3 = 1527).
   `encode_pair` raises on a longer caption or a row over `max_len` (it used to
   cut silently), `api.plan` and `api.generate` refuse a longer prompt, and
   `Planner.generate` never crops: at ctx it raises `ContextFull` with the
   incomplete sequence. `scripts/remap_planner_vocab.py --ctx 1536` grows
   `pos_emb.weight` (the first 1024 rows kept exactly, new rows N(0, 0.02)) and
   writes ctx 1536 in the checkpoint config.

   | events | plain events | typical act events | every field |
   |---|---|---|---|
   | 4 | 90 | 114 | 182 |
   | 8 | 166 | 214 | 346 |
   | 12 | 242 | 314 | 510 |
   | 16 | 318 | 414 | 674 |

   The trainer's `max_len` (`src/orb/train/`, default 1024) must be set to
   1536 in the v11 config; a longer row now raises instead of being cut.
