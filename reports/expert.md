# Expert-labelled check

Model scored on reference calls labelled by researchers (SFU call library, Ford, Deecke & Pilkington 2026, OGL-Canada 2.0; Orcasound reference clips). None were used in training. Small sample: 4-10 calls per type, clean recordings.

| Source | Calls | Answered | Right when answering | Forced top-1 |
|---|---|---|---|---|
| SFU | 65 | 58% | 89% (34/38) | 71% |
| Orcasound | 11 | 64% | 100% (7/7) | 82% |
| all | 76 | 59% | 91% (41/45) | 72% |

| Type | Forced top-1 right |
|---|---|
| S1 | 5/5 |
| S12 | 2/5 |
| S13 | 3/5 |
| S16 | 4/5 |
| S17 | 6/6 |
| S18 | 5/5 |
| S19 | 10/10 |
| S22 | 3/9 |
| S2ii | 2/4 |
| S36 | 5/5 |
| S4 | 3/5 |
| S42 | 4/4 |
| S44 | 3/8 |

Most common confusions (expert label -> model): S4 -> S18 (2), S12 -> S1 (2), S13 -> S19 (2), S22 -> S12 (2), S44 -> S1 (2), S22 -> S18 (1), S44 -> S18 (1), S2ii -> S44 (1)
