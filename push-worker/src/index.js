import { buildPushPayload } from "@block65/webcrypto-web-push";

function isAllowedOrigin(origin) {
  if (!origin) return false;
  if (origin === "https://ennuste.dronehinaus.eu") return true;
  if (/^https:\/\/[a-z0-9-]+\.ennuste-dronehinaus-eu\.pages\.dev$/i.test(origin)) {
    return true;
  }
  if (/^http:\/\/localhost(:\d+)?$/i.test(origin)) return true;
  return false;
}

function corsHeaders(request) {
  const origin = request.headers.get("Origin") || "";
  const headers = {
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Vary": "Origin",
    "Cache-Control": "no-store",
  };
  if (isAllowedOrigin(origin)) {
    headers["Access-Control-Allow-Origin"] = origin;
  }
  return headers;
}

function jsonResponse(request, data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...corsHeaders(request),
    },
  });
}

function clamp(num, min, max, fallback) {
  const v = Number(num);
  if (!Number.isFinite(v)) return fallback;
  return Math.max(min, Math.min(max, v));
}

function getVapid(env) {
  return {
    subject: env.VAPID_SUBJECT || "mailto:watchdog@watchdog.dronehinaus.eu",
    publicKey: env.VAPID_PUBLIC_KEY,
    privateKey: env.VAPID_PRIVATE_KEY,
  };
}

async function sendWebPush(env, sub, payloadObj) {
  const vapid = getVapid(env);
  if (!vapid.publicKey || !vapid.privateKey) {
    return { ok: false, status: 500, reason: "vapid_not_configured" };
  }
  const subscription = {
    endpoint: sub.endpoint,
    keys: {
      p256dh: sub.p256dh,
      auth: sub.auth,
    },
  };
  const message = {
    data: JSON.stringify(payloadObj),
    options: {
      ttl: 3600 * 6,
      urgency: "normal",
    },
  };
  const packet = await buildPushPayload(message, subscription, vapid);
  const resp = await fetch(sub.endpoint, {
    method: "POST",
    headers: packet.headers,
    body: packet.body,
  });
  if (resp.status === 404 || resp.status === 410) {
    await env.DB.prepare("DELETE FROM subscriptions WHERE endpoint = ?")
      .bind(sub.endpoint)
      .run();
    await env.DB.prepare("DELETE FROM sent_notifications WHERE endpoint = ?")
      .bind(sub.endpoint)
      .run();
    return { ok: false, status: resp.status, deleted: true };
  }
  return { ok: resp.ok, status: resp.status };
}

function evaluateSubscriber(summary, sub) {
  if (!summary || !summary.sites || typeof summary.sites !== "object") {
    return null;
  }
  const minFly = Number(sub.min_flyability ?? 65);
  const minWstar = Number(sub.min_wstar ?? 1.2);

  let candidates = [];
  if (sub.site && sub.site !== "ANY" && summary.sites[sub.site]) {
    candidates = [[sub.site, summary.sites[sub.site]]];
  } else {
    candidates = Object.entries(summary.sites);
  }

  let best = null;
  for (const [icao, s] of candidates) {
    const statusOk = s.best_status === "GO" || s.best_status === "MARGINAL";
    const wstar = Number(s.peak_w_star_ms ?? 0);
    const fly = Number(s.max_ml_flyability_pct ?? summary.ml_flyability_pct ?? 0);
    if (!statusOk || wstar < minWstar || fly < minFly) continue;

    if (!best || wstar > best.wstar || (wstar === best.wstar && fly > best.fly)) {
      best = {
        icao,
        name: s.name || icao,
        status: s.best_status,
        wstar,
        zi: Math.round(Number(s.peak_zi_m ?? 0)),
        fly: Math.round(fly),
        window: s.flyable_window || "",
      };
    }
  }
  return best;
}

async function runNotificationDispatch(env, cron) {
  const resp = await fetch(env.SUMMARY_URL, {
    headers: { "Cache-Control": "no-cache", "User-Agent": "thermal-forecast-push" },
  });
  if (!resp.ok) {
    console.log(JSON.stringify({ event: "summary_fetch_failed", status: resp.status, cron }));
    return { sent: 0, checked: 0, error: `summary HTTP ${resp.status}` };
  }
  const summary = await resp.json();
  const forecastDate = summary.forecast_date;
  if (!forecastDate) {
    console.log(JSON.stringify({ event: "summary_missing_date", cron }));
    return { sent: 0, checked: 0, error: "missing forecast_date" };
  }

  const { results } = await env.DB.prepare(
    `SELECT s.endpoint, s.p256dh, s.auth, s.site, s.min_flyability, s.min_wstar
     FROM subscriptions s
     WHERE NOT EXISTS (
       SELECT 1 FROM sent_notifications n
       WHERE n.endpoint = s.endpoint AND n.forecast_date = ?
     )`
  )
    .bind(forecastDate)
    .all();

  const subs = Array.isArray(results) ? results : [];
  let sent = 0;
  let failed = 0;
  const nowIso = new Date().toISOString();

  for (const sub of subs) {
    const match = evaluateSubscriber(summary, sub);
    if (!match) continue;

    const sky = summary.best_sky_label || "Thermals";
    const winPart = match.window ? ` (${match.window})` : "";
    const payload = {
      title: `Flyable Day (${forecastDate}): ${match.name}`,
      body: `${match.status} • w* ${match.wstar.toFixed(1)} m/s • Top ${match.zi} m • ${sky} • Fly ${match.fly}%${winPart}`,
      url: env.SITE_URL || "https://ennuste.dronehinaus.eu/",
      tag: `flyable-${forecastDate}`,
      icon: "/icon-192.png",
    };

    try {
      const res = await sendWebPush(env, sub, payload);
      if (res.ok) {
        await env.DB.prepare(
          "INSERT OR IGNORE INTO sent_notifications (endpoint, forecast_date, sent_at) VALUES (?, ?, ?)"
        )
          .bind(sub.endpoint, forecastDate, nowIso)
          .run();
        sent += 1;
      } else {
        failed += 1;
        console.log(JSON.stringify({ event: "push_failed", status: res.status, deleted: Boolean(res.deleted) }));
      }
    } catch (err) {
      failed += 1;
      console.error(JSON.stringify({ event: "push_error", message: String(err) }));
    }
  }

  console.log(
    JSON.stringify({
      event: "push_dispatch_done",
      cron,
      forecast_date: forecastDate,
      flyable_overall: Boolean(summary.flyable_overall),
      checked: subs.length,
      sent,
      failed,
    })
  );
  return { checked: subs.length, sent, failed, forecast_date: forecastDate };
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: corsHeaders(request) });
    }

    if (request.method === "GET" && url.pathname === "/health") {
      const row = await env.DB.prepare("SELECT COUNT(*) AS cnt FROM subscriptions").first();
      return jsonResponse(request, {
        ok: true,
        subscriber_count: Number(row?.cnt ?? 0),
        vapid_configured: Boolean(env.VAPID_PUBLIC_KEY && env.VAPID_PRIVATE_KEY),
      });
    }

    if (request.method === "GET" && url.pathname === "/vapid-public-key") {
      if (!env.VAPID_PUBLIC_KEY) {
        return jsonResponse(request, { error: "VAPID public key not configured" }, 500);
      }
      return jsonResponse(request, { publicKey: env.VAPID_PUBLIC_KEY });
    }

    if (request.method === "POST" && url.pathname === "/subscribe") {
      let body;
      try {
        body = await request.json();
      } catch {
        return jsonResponse(request, { error: "Invalid JSON" }, 400);
      }

      const sub = body?.subscription;
      const endpoint = typeof sub?.endpoint === "string" ? sub.endpoint.trim() : "";
      const p256dh = typeof sub?.keys?.p256dh === "string" ? sub.keys.p256dh.trim() : "";
      const auth = typeof sub?.keys?.auth === "string" ? sub.keys.auth.trim() : "";
      if (!endpoint.startsWith("https://") || !p256dh || !auth) {
        return jsonResponse(request, { error: "Invalid PushSubscription" }, 400);
      }

      const siteRaw = typeof body?.site === "string" ? body.site.toUpperCase().trim() : "ANY";
      const site = /^[A-Z]{3,4}$/.test(siteRaw) ? siteRaw : "ANY";
      const minFly = Math.round(clamp(body?.min_flyability, 0, 100, 65));
      const minWstar = Number(clamp(body?.min_wstar, 0.3, 4.0, 1.2).toFixed(2));
      const nowIso = new Date().toISOString();

      await env.DB.prepare(
        `INSERT INTO subscriptions (endpoint, p256dh, auth, site, min_flyability, min_wstar, created_at, updated_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(endpoint) DO UPDATE SET
           p256dh = excluded.p256dh,
           auth = excluded.auth,
           site = excluded.site,
           min_flyability = excluded.min_flyability,
           min_wstar = excluded.min_wstar,
           updated_at = excluded.updated_at`
      )
        .bind(endpoint, p256dh, auth, site, minFly, minWstar, nowIso, nowIso)
        .run();

      if (body?.send_welcome === true) {
        const welcome = {
          title: "Thermal FI Alerts Active",
          body: `You'll be notified for ${site === "ANY" ? "Southern Finland" : site} when Flyability ≥ ${minFly}% and w* ≥ ${minWstar.toFixed(1)} m/s.`,
          url: env.SITE_URL || "https://ennuste.dronehinaus.eu/",
          tag: "thermal-fi-welcome",
          icon: "/icon-192.png",
        };
        ctx.waitUntil(
          sendWebPush(env, { endpoint, p256dh, auth }, welcome).catch((err) => {
            console.error(JSON.stringify({ event: "welcome_push_error", message: String(err) }));
          })
        );
      }

      return jsonResponse(request, {
        ok: true,
        site,
        min_flyability: minFly,
        min_wstar: minWstar,
      });
    }

    if (request.method === "POST" && url.pathname === "/unsubscribe") {
      let body;
      try {
        body = await request.json();
      } catch {
        return jsonResponse(request, { error: "Invalid JSON" }, 400);
      }
      const endpoint = typeof body?.endpoint === "string" ? body.endpoint.trim() : "";
      if (!endpoint) {
        return jsonResponse(request, { error: "Missing endpoint" }, 400);
      }
      await env.DB.prepare("DELETE FROM subscriptions WHERE endpoint = ?").bind(endpoint).run();
      await env.DB.prepare("DELETE FROM sent_notifications WHERE endpoint = ?").bind(endpoint).run();
      return jsonResponse(request, { ok: true });
    }

    if (request.method === "POST" && url.pathname === "/dispatch") {
      const stats = await runNotificationDispatch(env, "deploy-hook");
      return jsonResponse(request, { ok: !stats.error, ...stats });
    }

    return jsonResponse(request, { error: "Not found" }, 404);
  },

  async scheduled(controller, env, ctx) {
    ctx.waitUntil(runNotificationDispatch(env, controller.cron));
  },
};
