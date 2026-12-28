# Operations & Agent Handoff — ennuste.dronehinaus.eu

Everything an agent (Hermes, Antigravity, or any coding assistant) needs to know about how this forecast is built, triggered, hosted and watched. Project context/spec lives in
[agentic_workflow_handoff_finland_paragliding_thermal_forecast.md](agentic_workflow_handoff_finland_paragliding_thermal_forecast.md).

## Build → Deploy pipeline

- **Repo:** `Hyplast/ThermalForecastFin` (branch `main`), public.
- **Workflow:** `.github/workflows/daily-forecast.yml` — *Daily Thermal Forecast (ennuste.dronehinaus.eu)*.
  Steps: checkout → Python 3.12 + `pip install -e ".[ml]"` → restore `data/processed/*bias_log.parquet` from orphan `data` branch → MEPS verification (`--skip-ensemble || true`) → commit updated bias logs to the `data` branch (keeps `main` clean) → generate map → `outputs/thermal_map.html` + `outputs/summary.json` + `static/*` → `site/` → `wrangler pages deploy site --project-name=ennuste-dronehinaus-eu --branch=main` → `POST /dispatch` on `thermal-forecast-push`.
- **Hosting:** Cloudflare Pages project `ennuste-dronehinaus-eu`, custom domain `ennuste.dronehinaus.eu`, direct upload (no Git integration).
- **Secrets:** `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` in GitHub Actions secrets.
- **Note:** the workflow contains two `|| true` guards (MEPS verification step and bias-log `git push`) that swallow failures silently.

## Triggering (important)

Since 2026-12-22 the build is triggered **from the operator's Mac mini by three Hermes cron jobs** running five times per UTC day, aligned to the MEPS cycles (`03:00`, `05:45`, `08:45`, `11:45`, `15:30` UTC — ~150 Pages deploys/month). UTC replaces the earlier Europe/Helsinki 06:15/11:15 slots, confirmed by the operator on 2026-12-22:

- **Hermes cron jobs** (script-only, `no_agent`, LLM not involved, deliver only on failure, timezone UTC):
  - `e3d89515b8a3` — `0 3 * * *` (00Z MEPS + 00Z sounding + 00Z ensemble)
  - `90ad338e222f` — `45 5,8,11 * * *` (03Z, 06Z + ensemble, 09Z MEPS)
  - `7c5ced2ae708` — `30 15 * * *` (12Z MEPS + 12Z sounding + 12Z ensemble; forecasts tomorrow after 13:00 UTC rollover)
  - Each runs the same script below; the single-expression-per-cron limitation is why the slots are split across three jobs.
  - **Compatible with the existing Watchdog crons unchanged:** `45 4` (3 h window) covers the 03:00 run; `45 9` (2 h window) covers the 08:45 run. The 05:45, 11:45 and 15:30 runs have no watchdog cron check; failures are caught only if the next Hermes run's watchdog query reports `ok:false`.
- **Script:** `~/.hermes/scripts/thermal_forecast_trigger.py` (on the Mac mini; not in this repo).
  Behaviour: POST `workflow_dispatch` to `daily-forecast.yml` → wait 240 s → GET `https://thermal-forecast-watchdog.sseveri.workers.dev` →
  `ok:true` ⇒ silent exit; trigger failure or `ok:false` ⇒ retry once, then print an alert containing watchdog `issues` and the latest Actions run URL.
- **Auth:** script reads `THERMAL_GH_TOKEN` from env or `~/.hermes/.env` (fine-grained PAT intended, *Actions: read/write* on this repo only); if absent it falls back to the `gh` CLI login on the Mac.
- **GitHub triggers:** old GitHub `schedule:` entries have been removed from `.github/workflows/daily-forecast.yml`; only `workflow_dispatch` (used by Hermes / manual runs) and `push` (workflow-file path only) remain.

## Watchdog

- **Worker:** `thermal-forecast-watchdog` (Cloudflare Worker, `watchdog/` in this repo), `https://thermal-forecast-watchdog.sseveri.workers.dev`.
- Crons: `45 4 * * *` and `45 9 * * *` UTC — 30 min after the new triggers complete. Sends an alert email (Cloudflare Email Sending → `sseveri@gmail.com`) only on scheduled runs with issues; `GET /` is read-only and reports JSON `{ok, issues, site{origin_utc,...}, github{latest_run,...}}`.
- Checks: site HTTP 200, HTML ≥ 100 kB, embedded `origin_utc` age ≤ 12 h; GitHub Actions: latest completed run success within window (3 h morning / 2 h midday / 20 h for manual HTTP checks).
- **Auth fix (commit `06d3623`):** the GitHub API call now sends `Authorization: Bearer $GITHUB_TOKEN` if the Worker secret `GITHUB_TOKEN` is set. Without it, unauthenticated calls from Cloudflare egress IPs hit 403/429 and the watchdog falsely reported `ok:false` every day.
- **Secret status:** the Worker secret currently holds the operator's `gh` CLI OAuth token as a stopgap. Replace with the fine-grained `hermes-thermal-forecast` PAT when available (and use the same token for `THERMAL_GH_TOKEN` in `~/.hermes/.env`).

## Operational notes for agents

- Neither the Hermes cron job nor `thermal_forecast_trigger.py` is stored in this repo; they live on the Mac mini. This file is the source of truth for them.
- Pushing commits that don't touch `.github/workflows/daily-forecast.yml` does not trigger a build.
- Manual trigger: `gh workflow run daily-forecast.yml -R Hyplast/ThermalForecastFin --ref main`, then `gh run list -R Hyplast/ThermalForecastFin --limit 3`.
- Verify deployment: `curl -s https://ennuste.dronehinaus.eu/ | grep -o '"origin_utc":"[^"]*"'` (should advance after a run) and `curl -s https://thermal-forecast-watchdog.sseveri.workers.dev`.

## Handoff to Hermes (2026-12-22)

### Verified status (`1c3d928` / `cf80d6a`)

- Old GitHub `schedule:` triggers removed from `.github/workflows/daily-forecast.yml` (`1c3d928`); only `workflow_dispatch` and workflow-file `push` triggers remain. Hermes solely owns scheduled runs.
- Verification run `#51034467073` (`1c3d928`) completed `success` (`2026-12-22T10:29–10:31Z`) and committed updated bias logs (`cf80d6a`).
- Live site `https://ennuste.dronehinaus.eu` is `HTTP 200` (`1.51 MB`), serving `origin_utc: 2026-12-22T06:00:00Z`.
- Watchdog `https://thermal-forecast-watchdog.sseveri.workers.dev` returns `ok: true`, `issues: []`.

### Upstream data cadence & quotas

- **FMI MEPS (`harmonie_scandinavia_hybrid` + `surface`):** 8 cycles/day (`00Z, 03Z, 06Z, 09Z, 12Z, 15Z, 18Z, 21Z`), available ~2–2.5 h after cycle time.
- **MET Norway 30-member ensemble:** 4×/day (`00Z, 06Z, 12Z, 18Z`), ~2.5–3 h lag.
- **Jokioinen radiosonde (`02963`):** 2×/day (`00Z, 12Z`), ~1.5 h lag.
- **`cli.py` date rollover:** before `13:00 UTC` forecasts today (`06Z–18Z`); at/after `13:00 UTC` automatically switches to tomorrow.
- **Quotas:** GitHub Actions is unlimited on this public repo; Cloudflare Pages free limit is 500 deploys/month (~16/day).

### Next actions for Hermes

1. **Sync checkout:** `git pull` on the Mac mini checkout to bring `AGENTS.md` up to date.
2. **Applied 2026-12-22 — cron `e3d89515b8a3` split into three jobs for 5×/day MEPS-aligned UTC triggers** (operator confirmed):
   - Recommended UTC schedule (~150 deploys/month):
     - `03:00 UTC` (`00Z` MEPS + `00Z` sounding + `00Z` ensemble)
     - `05:45 UTC` (`03Z` MEPS)
     - `08:45 UTC` (`06Z` MEPS + `06Z` ensemble)
     - `11:45 UTC` (`09Z` MEPS)
     - `15:30 UTC` (`12Z` MEPS + `12Z` sounding + `12Z` ensemble → builds tomorrow's forecast)
   - *Watchdog compatibility:* Compatible with existing Cloudflare Watchdog crons (`45 4 * * *` with 3 h window and `45 9 * * *` with 2 h window) without modifying the Worker. Update `AGENTS.md` if the cron schedule changes.
3. **Security hygiene (when operator provides PAT):** Replace the stopgap `gh` OAuth token in `~/.hermes/.env` (`THERMAL_GH_TOKEN`) and Cloudflare Worker secret `GITHUB_TOKEN` on `thermal-forecast-watchdog` with the fine-grained PAT `hermes-thermal-forecast` (scoped strictly to `Hyplast/ThermalForecastFin`, `Actions: Read & Write`), then update `AGENTS.md`.
