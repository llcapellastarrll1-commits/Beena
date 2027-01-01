# BEENA

BEENA is a prototype that forecasts crowding half an hour before it happens, across 10 virtual zones inspired by the Grand Mosque in Makkah. It turns each forecast into a plan: where crowding will build up, why, and how many staff each zone needs.

Finding out about crowding after it starts leaves little time to act. The project therefore focuses on early warning, and compares its results with a simple formula to show what the model really adds.

> **All movement and crowding data here is simulated.** The project is not affiliated with any official entity and must not be used for operational decisions.

![Home](docs/home.png)
![Monitoring](docs/monitor.png)

## What it does
- **Crowding forecast:** the level of each zone 30 minutes ahead, with a confidence score.
- **Volume forecast:** occupancy and arrivals from 30 minutes to 24 hours ahead, with an 80% range.
- **Unusual movement:** alerts that state their reason.
- **Staff allocation:** a suggested plan that accounts for walking time between zones.
- **Arabic assistant:** answers common questions from the model results.
- **Interactive map:** the current and forecast level of each zone.

The interface is in Arabic.

## Built with
Python, XGBoost, FastAPI, SQLite, SciPy, JavaScript, GitHub Actions

## Structure
| Folder | Contents |
|---|---|
| `simulator/` | Data generator |
| `ml_pipeline/` | Training, evaluation, engines, assistant and API |
| `web/` | Interface |
| `tests/` | Tests |
| `tools/` | Scripts that build the site pages |

## Results
The v3 model was trained on the year 2024 from 11 simulated worlds with different capacities and lengths of stay, and tuned on 2025. It was tested once, on 2026 from new worlds (seeds 7001-7005).

The baseline is a **simple formula**: current occupancy plus its change over the last 30 minutes. It is much stronger than assuming nothing will change.

| Capacity | Crowding caught before it starts | Formula | Early warnings that were correct | Formula | Macro F1 | Formula |
|---|---|---|---|---|---|---|
| Original | 85% (82–86) | 77% | 82% (81–85) | 65% | 0.955 | 0.912 |
| 20% lower | 80% (78–82) | 70% | 81% (77–84) | 56% | 0.954 | 0.897 |
| 20% higher | 86% (79–92) | 84% | 79% (74–82) | 65% | 0.951 | 0.924 |

Figures are the average of 5 runs, with the lowest and highest run in brackets. The previous version, v2, caught only 10–13% early when capacity was cut by 20%.

- Catching all high and critical crowding: model 97.5%, formula 96.8%, no-change assumption 88.3%. **The gap here is small**; the model's value is in early warning.
- Average occupancy error: 29 people at 30 minutes (last value: 113), and 131 at 24 hours (last value: 187).

### By zone (original capacity, all five runs)
| Zone | High/critical cases | Caught | Correct alerts |
|---|---|---|---|
| Mataf | 2656 | 99.7% | 98% |
| Masaa | 2546 | 99% | 99% |
| North gate | 790 | 90% | 82% |
| South gate | 192 | 81% | 74% |
| Prayer hall | 21 | 90% | 90% |
| East gate | 19 | 74% | 78% |
| North corridor | 9 | 78% | 58% |
| South corridor | 8 | 88% | 78% |
| North exit | 6 | 67% | 57% |
| South exit | 0 | - | - |

Zones with fewer than 50 cases do not have enough data to judge accuracy.

## Calibration
- **Level confidence:** when it says 81% for a high or critical alert, it is right 87% of the time.
- **80% range:** it holds 75–81% of the time during crowding (previously 65–77% on the same runs, with the same range width). The weakest is the 24-hour forecast (75%).

## Unusual movement and staff allocation
The detector checks only four things (capacity, route, gate, demand) and gives the reason for each alert. Results are the average of 5 new runs (seeds 5201-5205):

| Data | Alert precision: previous | Current | Events caught: previous | Current |
|---|---|---|---|---|
| Clean | 28% | **90%** | 99% | 92% |
| With ±15% counting error | 4% | **77%** | 100% | 94% |
| With ±25% counting error (not tuned for) | - | 46% | - | 92% |

The figure closest to reality is 77% or lower, because the simulator is cleaner than any real count. The previous detector caught slightly more events because it raised so many alerts.

Staff allocation uses one engine that respects walking time. It cuts the staff shortfall by about 17% in simulation (26,021 to 21,664, seed 7101).

## Known limitations
- Training and testing use the same simulator, so the figures prove nothing about the real world.
- High and critical cases are rare (0.7% of the data).
- Entry control and zone capacities are assumptions, not field standards.
- The 80% range for 3-hour and 24-hour forecasts is still slightly below its stated level during crowding.
- The displayed walking speed comes from the Weidmann equation, but length of stay is not derived from it.
- The model was tested on different capacities within the training range, not on a different layout or crowd behaviour.
- Zone areas are hypothetical, and the densities at full capacity (3 for walking and Sa'i, 4 for Tawaf, 1.2 for prayer, in people per m²) need specialist approval. References are in simulator/generate.py.
- The unusual-movement detector knows only four types, and its precision falls to 46% when counting error reaches ±25%.
- Staff allocation relies on an assumed rule (one staff member per 250 people).
- Without a language model, the assistant understands only certain phrasings. The language model mode was tested only with a fake model.

## Security
- **With no users**, the site opens on the local machine only. **Once the first user is added**, everyone must sign in:
  `python3.13 ml_pipeline/users.py add NAME admin` (roles: `viewer` views, `operator` acknowledges alerts and asks the assistant, `admin` sees the audit log).
- Passwords are stored as scrypt hashes, sign-in attempts and requests are limited, and assistant questions have a daily limit (`BEENA_ASK_PER_DAY`).
- It has had no independent penetration test. Any public deployment needs HTTPS.
