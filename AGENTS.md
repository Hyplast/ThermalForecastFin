# Operations & Agent Handoff — ennuste.dronehinaus.eu

Everything an agent (Hermes, Antigravity, or any coding assistant) needs to know about how this forecast is built, triggered, hosted and watched. Project context/spec lives in
[agentic_workflow_handoff_finland_paragliding_thermal_forecast.md](agentic_workflow_handoff_finland_paragliding_thermal_forecast.md).

## Build → Deploy pipeline

- **Repo:** `Hyplast/ThermalForecastFin` (branch `main`), public.
- **Workflow:** `.github/workflows/daily-forecast.yml` — *Daily Thermal Forecast (ennuste.dronehinaus.eu)*.
  Steps: checkout → Python 3.12 + `pip install -e ".[ml]"` → MEPS verification (`--skip-ensemble || true`) → commit updated
  `data/processed/*bias_log.parquet` → generate map → `outputs/thermal_map.html` → `site/index.html` → `wrangler pages deploy site
  --project-name=ennuste-dronehinaus-eu --branch=main`.
- **Hosting:** Cloudflare Pages project `ennuste-dronehinaus-eu`, custom domain `ennuste.dronehinaus.eu`, direct upload (no Git integration).
- **Secrets:** `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` in GitHub Actions secrets.
- **Note:** the workflow contains two `|| true` guards (MEPS verification step and bias-log `git push`) that swallow failures silently.

## Triggering (important)

Since 2026-12-22 the build is triggered **from the operator's Mac mini by a Hermes cron job**, so it runs at exact local times year-round (Europe/Helsinki, DST handled automatically):

- **Hermes cron job** `e3d89515b8a3`, name “Thermal forecast trigger (ennuste.dronehinaus.eu)”, schedule `15 6,11 * * *` in `Europe/Helsinki` (06:15 and 11:15). Script-only (`no_agent`), LLM not involved, delivers only on failure.
- **Script:** `~/.hermes/scripts/thermal_forecast_trigger.py` (on the Mac mini; not in this repo).
  Behaviour: POST `workflow_dispatch` to `daily-forecast.yml` → wait 240 s → GET `https://thermal-forecast-watchdog.sseveri.workers.dev` →
  `ok:true` ⇒ silent exit; trigger failure or `ok:false` ⇒ retry once, then print an alert containing watchdog `issues` and the latest Actions run URL.
- **Auth:** script reads `THERMAL_GH_TOKEN` from env or `~/.hermes/.env` (fine-grained PAT intended, *Actions: read/write* on this repo only); if absent it falls back to the `gh` CLI login on the Mac.
- **Pending:** the old GitHub `schedule:` entries in `daily-forecast.yml` (`17 3`, `17 4`, `17 9` UTC) are **still present** and must be removed to avoid duplicate runs alongside the Hermes 06:15/11:15 triggers. Keep `push` (workflow-file path) and `workflow_dispatch`.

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
