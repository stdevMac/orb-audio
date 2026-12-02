# v11 training labels against the final labelling rulings

Source of the rulings: `docs/internal/labelling-rulings.md` and `label-tables.json` on the
ruler stage (read only). Counts are rows in which a v11 training label disagrees with a
ruling on its own text. Tranche 1 = the 12,393 agreed rows of `t1_final` (batches 1-34),
tranche 2 = the `ok_*` rows of `natural2`, template = 6,000 fresh template rows (seed 5).

"Probe" counts come from `probes/ruler_probe.py` (heuristic text matches, an upper bound).
"Build" counts are the rows the build now drops (`build3/data/v11_data.json`, natural info).
A row is dropped, never relabelled: the text of a written row cannot be changed and a label
is never bent to fit its text. Template text is changed so it no longer says the conflict.

| Ruling | What the answer key says | Probe t1 / t2 / template (before) | Template after | Change made | Proposal |
|---|---|---|---|---|---|
| B4 | uncounted gerund/present of a repeat verb on a hit sound is a run [2,4] | 1,085 / 42 / 401 | 18 | Template: one hit picks a role phrase without a run verb, the act gloss and "someone {ing}" fall back to the past form, "once" as a last resort; "pounding" left out of the v11 loudness words; bird_chirp one-bird words no longer "a bird chirping". Both tranches and template: `natural_v11.b4_conflict` drops the row. | Tranche-2 brief: the act gloss "knocking on {thing}", "{thing} clinking / squeaking / creaking" at times 1 should be the past or a noun ("a knock on {thing}") for future dumps. Biggest roles: wood_creak 205, door_open_creak 152, owl 139, bed_creak 105, frog 100, microwave_beep 98. |
| S1 / E14 | a size word on a sound is SIZE; heavy/light stay FORCE | 65 / 17 / 53 | 3 | `ruling_conflict` drops a row whose label has FORCE and no SIZE while the text says a size word on a sound (place nouns, "a little bit/while/louder", small_motor's own "small" excluded). Template one-bird words drop "a little bird". | Legacy plain class (`ft.say` with MODS "big", "huge", "massive" as loudness) is the source of the template cases; it is resampled now, the frozen MODS stay. |
| C5 | wind in/through trees is trees_rustle (alt: wind bed) | 11 / 0 / 2 | 0 | dropped (`ruling_conflict`) | The alt accepts the wind bed, so these rows only half disagree; dropping is the cautious side. |
| C6 | rain on a surface is rain_on_window / rain_on_roof with on | 155 / 4 / 22 | 28 | none | Nearly all matches are "rain on an umbrella", which is the legacy role `rain_on_umbrella`; the ruling's list should name it. The probe matches labelled rain_on_window rows are not counted. |
| C10 | a level word on a place/bed is bed_level | 8 / 3 / 15 | 0 | dropped (`ruling_conflict`) | A few matches are a trailing event level word followed by a new line ("quiet\ncity hum"). |
| C12 | a bed distance gives an alt with the bed's event role far | not counted | | none | The label writes the bed; the alt is the answer key's addition, the bed alone still passes. No conflict found. |
| D5 | own material = bare role; a foreign material needs MAT | 458 / 11 / 139 | 172 | none | The probe matches any material word anywhere; most are surfaces ("wooden floorboards", "tin roof"). v11 intents write MAT when the brief gives a material. A check tied to the role noun is proposed before any drop. |
| E8 | a level changing over time sets nothing | 0 found | | none | v11 template and brief never say a changing level as a field. |
| E9 | an event fade is its motion; a bed/whole-piece fade sets nothing | t1 up to 173, t2 up to 98 by grep | | `ruling_conflict` drops a row that says an event fade with no motion on any event (whole-piece and background fades let through). | The legacy gloss of swell, "a shimmering pad that fades in and blooms", makes most of these; the tranche-2 gloss should be "a shimmering pad that swells and blooms". |
| L1-L7 | one event per source, at most 16, lower bounds sum to 16 or less, duration only when said | L4: 0 / 0 / 0 | 0 | none | GenMode caps at 16 (MAX_EVENTS); duration is written only from the said clip length. |
| also_mention | a wanted and a refused unknown of the same kind | t1 53 same-kind, t2 2 | | `also_mention_conflict` drops the row (0005-384, 0029-270 among them); the template plain branch resamples. | |

Build drops (build3, stage commit 2492521, tranche 1 only: `t1_final` train batches 1-30,
dev 31-34, seed 11; from `build3/build.log` and `build3/data/v11_data.json`). Tranche 2 is not
in this build.

| Ruling | natural (train) | natural_dev |
|---|---|---|
| B4 | 811 | 115 |
| E9 | 140 | 21 |
| also_mention | 55 | 1 |
| S1 | 46 | 6 |
| C5 | 7 | 3 |
| C10 | 5 | 3 |
| total | 1,064 | 149 |

B4 train drops by role: wood_creak 137, door_open_creak 125, owl 105, microwave_beep 81,
bed_creak 77, shell_drop 73, frog 70, hammer_nail 33, car_horn 32, doorbell 21, knock 15,
bell 14, bicycle_bell 9, water_drop 6, mouse_click 5, church_bell 4, coin_drop 3, click 1.
Template rows that met a ruling are resampled, not dropped; the largest `rejected_draws` in
the v11 manifest: S1 1,746, also_mention 1,013, E9 480, B4 owl 351, C10 349, B4 car_horn 273,
B4 frog 251. Rows kept: natural 9,857, natural_dev 1,323, v11 240,000.

Home beds (`HOME_BED` against the data's home bed): the ruler table has `null` for 53 roles.
For the legacy ones the data's `room_cold` is what C4's `"unsaid"` accepts. Six new roles
differ: engine_rev → traffic, hail → rain, rain_on_roof → rain, wind_howl → wind,
wind_whistle → wind, trees_rustle → forest in the data; proposal: the ruler adds these or the
data stops giving them a home bed.

Kinds against countable: whoosh, swell, noise_sweep are continuous in the ruler and countable
in the data (B1 reads their bare plurals as one event); 17 roles are hit in the ruler but never
counted in the data (toilet_flush, hooves, shell_drop, microwave_beep, bottle_open_fizz,
car_pass, drill, hammer_nail, coins_jingle, door_open_creak, chair_scrape, sliding_door,
bed_creak, ping_pong, skateboard_roll, bouncing_ball, unknown). B4 now uses the ruler's kind
for them.
