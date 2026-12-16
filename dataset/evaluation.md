# Evaluation on the team dataset (QB in all black)

28 clips (IMG_1171–IMG_1199) of one right-handed QB in all black, filmed handheld at 30 fps under floodlights, from in front, behind and at angles, often with other players in shot. One clip (IMG_1196) was filmed upside down.

The answer key (`release_s_by_eye` in `clip_log.csv`) was made by stepping through each clip at 10 frames per second and noting when the ball leaves his hand, so it is itself accurate to about ±0.05 s.

## Release detection

| | |
|---|---|
| His throws (clear passes) | 21 |
| Found | **21 / 21** |
| Median timing error | **0.04 s** (about 1 frame) |
| Within 0.10 s (3 frames) | **19 / 21 (90%)** |
| Within 0.20 s | 21 / 21 |
| Worst | 0.17 s early (IMG_1188) |
| Clips with no pass from him | 6 |
| Correctly found nothing | 5 / 6 |
| False detection | IMG_1176 (arm swinging over his head while walking) |

## What else the run shows

- **Person tracking:** follows the QB in all black through the clip, drops out instead of switching when he leaves shot (IMG_1176, IMG_1173), and ignores the other QB in grey (IMG_1171–1176) and receivers running past.
- **Camera angle:** throws were seen as 11 side-on, 6 in front, 2 angled and 2 behind (from the direction his chest faces at release).
- **C vs U:** 12 throws called **C**, 2 unclear (the two cues disagree), 7 not assessed (mostly front-on clips, where the ball hides his hand). **No U throws were filmed**, so the C/U thresholds can't be checked yet.
- **Arm slot:** median 53° (3/4), most throws between 44° and 62°.
- **Foot plant:** found in 13 of 21 throws. In the rest, MediaPipe's foot tracking was too noisy around release, so plant-based checks say "not assessed" instead of guessing.

## What still needs doing

1. **Coach labels.** Fill in `coach_label` (C or U) in `clip_log.csv`, then run `calibrate`. Until then, every flag uses placeholder thresholds and is marked as provisional.
2. **Some deliberate U throws** (and ideally a second QB), so the C/U split has both sides to learn from and test against.
3. **Stride, separation, elbow and feet thresholds** need the coach's view on what counts as good for this level of player.
