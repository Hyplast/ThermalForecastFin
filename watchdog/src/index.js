/**
 * Cloud watchdog for Thermal Forecast (ennuste.dronehinaus.eu).
 *
 * Checks both the live deployed site and GitHub Actions workflow runs after
 * the scheduled morning and midday forecast windows. Sends an alert email via
 * Cloudflare Email Sending ONLY on scheduled runs when an issue is detected.
 * HTTP requests (GET /) are strictly read-only and never send email.
 */

const MIN_HTML_BYTES = 100_000;
const MAX_ORIGIN_AGE_HOURS = 12;

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function windowHoursForCron(cron) {
  if (cron === "45 4 * * *") return 3; // covers 03:17 or 04:17 UTC morning runs
  if (cron === "45 9 * * *") return 2; // covers 09:17 UTC midday run
  return 20; // read-only HTTP liveness check
}

async function checkSite(env, nowMs) {
  const result = {
    url: env.SITE_URL,
    status: null,
    bytes: null,
    origin_utc: null,
    origin_age_hours: null,
  };
  const issues = [];

  try {
    const resp = await fetch(env.SITE_URL, {
      headers: {
        "Cache-Control": "no-cache",
        "User-Agent": "thermal-forecast-watchdog",
      },
    });
    result.status = resp.status;
    if (resp.status !== 200) {
      issues.push(`Live site returned HTTP ${resp.status} (${env.SITE_URL}).`);
      return { result, issues };
    }

    const html = await resp.text();
    result.bytes = new TextEncoder().encode(html).byteLength;
    if (result.bytes < MIN_HTML_BYTES) {
      issues.push(
        `Live site HTML is unexpectedly small (${result.bytes} bytes < ${MIN_HTML_BYTES}).`
      );
    }

    const match = html.match(/"origin_utc"\s*:\s*"([^"]+)"/);
    if (!match) {
      issues.push("Live site HTML is missing embedded origin_utc timestamp.");
    } else {
      result.origin_utc = match[1];
      const originMs = Date.parse(match[1]);
      if (!Number.isFinite(originMs)) {
        issues.push(`Live site origin_utc is unparseable: ${match[1]}.`);
      } else {
        const ageHours = (nowMs - originMs) / 3_600_000;
        result.origin_age_hours = Number(ageHours.toFixed(2));
        if (ageHours > MAX_ORIGIN_AGE_HOURS) {
          issues.push(
            `Live forecast is stale: origin_utc ${match[1]} is ${result.origin_age_hours}h old (limit ${MAX_ORIGIN_AGE_HOURS}h).`
          );
        }
      }
    }
  } catch (err) {
    issues.push(`Failed to fetch live site ${env.SITE_URL}: ${String(err)}`);
  }

  return { result, issues };
}

async function checkGitHub(env, nowMs, cron, siteOriginAgeHours) {
  const windowHours = windowHoursForCron(cron);
  const result = {
    repo: env.GITHUB_REPO,
    window_hours: windowHours,
    latest_run: null,
    recent_success: false,
    active_run: null,
  };
  const issues = [];

  try {
    const apiUrl = `https://api.github.com/repos/${env.GITHUB_REPO}/actions/runs?per_page=10`;
    const headers = {
      "User-Agent": "thermal-forecast-watchdog",
      Accept: "application/vnd.github+json",
    };
    // Optional token avoids the unauthenticated 60 req/h limit on shared
    // Cloudflare egress IPs (which surfaced as HTTP 403/429 issues).
    if (env.GITHUB_TOKEN) {
      headers.Authorization = `Bearer ${env.GITHUB_TOKEN}`;
    }
    const resp = await fetch(apiUrl, { headers });
    if (!resp.ok) {
      issues.push(`GitHub API returned HTTP ${resp.status} for ${env.GITHUB_REPO}.`);
      return { result, issues };
    }

    const data = await resp.json();
    const runs = Array.isArray(data.workflow_runs) ? data.workflow_runs : [];
    if (runs.length === 0) {
      issues.push(`No GitHub Actions runs found for ${env.GITHUB_REPO}.`);
      return { result, issues };
    }

    const latest = runs[0];
    result.latest_run = {
      id: latest.id,
      event: latest.event,
      status: latest.status,
      conclusion: latest.conclusion,
      created_at: latest.created_at,
      updated_at: latest.updated_at,
      html_url: latest.html_url,
    };

    const latestCompleted = runs.find((r) => r.status === "completed");
    if (latestCompleted && latestCompleted.conclusion !== "success") {
      issues.push(
        `Latest completed GitHub Actions run #${latestCompleted.id} (${latestCompleted.event}) ended with "${latestCompleted.conclusion}": ${latestCompleted.html_url}`
      );
    }

    const recentSuccess = runs.find((r) => {
      if (r.status !== "completed" || r.conclusion !== "success") return false;
      const updatedMs = Date.parse(r.updated_at);
      return Number.isFinite(updatedMs) && (nowMs - updatedMs) / 3_600_000 <= windowHours;
    });
    result.recent_success = Boolean(recentSuccess);

    const activeRun = runs.find((r) => {
      if (r.status !== "queued" && r.status !== "in_progress") return false;
      const createdMs = Date.parse(r.created_at);
      return Number.isFinite(createdMs) && (nowMs - createdMs) / 3_600_000 <= windowHours;
    });
    if (activeRun) {
      result.active_run = {
        id: activeRun.id,
        event: activeRun.event,
        status: activeRun.status,
        created_at: activeRun.created_at,
        html_url: activeRun.html_url,
      };
    }

    const siteIsFresh =
      siteOriginAgeHours !== null && siteOriginAgeHours <= MAX_ORIGIN_AGE_HOURS;
    if (!recentSuccess && !(activeRun && siteIsFresh)) {
      issues.push(
        `Missed or skipped run: no successful GitHub Actions run completed in the last ${windowHours}h (latest run #${latest.id} was ${latest.event}/${latest.status}/${latest.conclusion} at ${latest.updated_at}).`
      );
    }
  } catch (err) {
    issues.push(`Failed to query GitHub Actions API: ${String(err)}`);
  }

  return { result, issues };
}

async function runCheck(env, cron) {
  const now = new Date();
  const nowMs = now.getTime();
  const siteCheck = await checkSite(env, nowMs);
  const githubCheck = await checkGitHub(
    env,
    nowMs,
    cron,
    siteCheck.result.origin_age_hours
  );
  const issues = [...siteCheck.issues, ...githubCheck.issues];

  return {
    ok: issues.length === 0,
    checked_at_utc: now.toISOString(),
    cron,
    issues,
    site: siteCheck.result,
    github: githubCheck.result,
  };
}

function buildAlertEmail(report) {
  const issueLinesText = report.issues.map((item) => `- ${item}`).join("\n");
  const issueItemsHtml = report.issues
    .map((item) => `<li>${escapeHtml(item)}</li>`)
    .join("");

  const text = [
    "Thermal Forecast Watchdog detected an issue.",
    "",
    `Checked at (UTC): ${report.checked_at_utc}`,
    `Cron trigger: ${report.cron ?? "manual"}`,
    "",
    "Issues:",
    issueLinesText,
    "",
    `Live site: ${report.site.url} (HTTP ${report.site.status ?? "n/a"}, origin_utc: ${report.site.origin_utc ?? "n/a"}, age: ${report.site.origin_age_hours ?? "n/a"}h)`,
    `Latest GitHub run: ${report.github.latest_run ? `#${report.github.latest_run.id} (${report.github.latest_run.event} / ${report.github.latest_run.status} / ${report.github.latest_run.conclusion}) ${report.github.latest_run.html_url}` : "n/a"}`,
    "",
    `Actions page: https://github.com/${report.github.repo}/actions`,
  ].join("\n");

  const html = `
    <div style="font-family: system-ui, -apple-system, sans-serif; line-height: 1.5; color: #111;">
      <h2 style="margin: 0 0 12px; color: #b91c1c;">Thermal Forecast Watchdog Alert</h2>
      <p style="margin: 0 0 12px;">
        <strong>Checked (UTC):</strong> ${escapeHtml(report.checked_at_utc)}<br>
        <strong>Cron trigger:</strong> ${escapeHtml(report.cron ?? "manual")}
      </p>
      <h3 style="margin: 16px 0 8px;">Issues</h3>
      <ul style="margin: 0 0 16px; padding-left: 20px;">${issueItemsHtml}</ul>
      <p style="margin: 0 0 8px;">
        <strong>Live site:</strong> <a href="${escapeHtml(report.site.url)}">${escapeHtml(report.site.url)}</a>
        (HTTP ${escapeHtml(report.site.status ?? "n/a")}, origin_utc: ${escapeHtml(report.site.origin_utc ?? "n/a")}, age: ${escapeHtml(report.site.origin_age_hours ?? "n/a")}h)
      </p>
      <p style="margin: 0;">
        <strong>GitHub Actions:</strong> <a href="https://github.com/${escapeHtml(report.github.repo)}/actions">Open workflow runs</a>
      </p>
    </div>
  `.trim();

  return { text, html };
}

export default {
  async fetch(_request, env) {
    const report = await runCheck(env, null);
    return Response.json(report, {
      status: report.ok ? 200 : 503,
      headers: { "Cache-Control": "no-store" },
    });
  },

  async scheduled(controller, env, ctx) {
    const report = await runCheck(env, controller.cron);
    console.log(JSON.stringify({ event: "watchdog_check", ...report }));

    if (report.ok) return;

    const { text, html } = buildAlertEmail(report);
    const sendPromise = (async () => {
      try {
        const res = await env.EMAIL.send({
          from: {
            email: env.FROM_EMAIL,
            name: "Thermal Forecast Watchdog",
          },
          to: env.TO_EMAIL,
          subject: "[ALERT] Thermal Forecast watchdog issue",
          text,
          html,
        });
        console.log(
          JSON.stringify({ event: "alert_sent", messageId: res?.messageId ?? null })
        );
      } catch (err) {
        console.error(
          JSON.stringify({
            event: "alert_send_failed",
            code: err && typeof err === "object" && "code" in err ? err.code : null,
            message: String(err),
          })
        );
      }
    })();

    ctx.waitUntil(sendPromise);
  },
};
