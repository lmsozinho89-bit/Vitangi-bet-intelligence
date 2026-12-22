"use strict";

(async function vitangiLiveSummary() {
  const byId = id => document.getElementById(id);
  const setText = (id, value) => { const node = byId(id); if (node) node.textContent = String(value); };
  const saDay = value => new Intl.DateTimeFormat("en-CA", {
    timeZone: "Africa/Johannesburg", year: "numeric", month: "2-digit", day: "2-digit"
  }).format(value);
  const now = Date.now();
  const today = saDay(new Date(now));

  async function readJson(path) {
    const response = await fetch(path + "?vbi=" + encodeURIComponent(String(now)), { cache: "no-store" });
    if (!response.ok) throw new Error(path + " unavailable (" + response.status + ")");
    return response.json();
  }

  try {
    const [feed, predictions, approval, refresh] = await Promise.all([
      readJson("./data/fixtures.json"),
      readJson("./data/predictions.json"),
      readJson("./data/model_approval.json"),
      readJson("./data/refresh_status.json")
    ]);
    const freshAt = Date.parse(refresh.lastSuccessfulRefresh || "");
    const healthy = refresh.status === "HEALTHY" && Number.isFinite(freshAt) && now - freshAt <= 36 * 60 * 60 * 1000;
    const fixtures = Array.isArray(feed.fixtures) ? feed.fixtures : [];
    const upcoming = fixtures.filter(f => Number(f.timestamp) * 1000 > now && ["NS", "TBD"].includes(f.status));
    const todayCount = upcoming.filter(f => saDay(new Date(Number(f.timestamp) * 1000)) === today).length;
    const estimated = (Array.isArray(predictions.predictions) ? predictions.predictions : [])
      .filter(p => p.status === "ESTIMATED" && Number(p.timestamp) * 1000 > now).length;

    setText("vbi-stat-today", healthy ? todayCount : "—");
    setText("vbi-stat-today-note", healthy ? "Scheduled in South Africa today" : "Provider refresh is not verified");
    setText("vbi-stat-upcoming", healthy ? upcoming.length : "—");
    setText("vbi-stat-upcoming-note", healthy ? "Upcoming fixtures in current feed" : "Live fixture count suppressed");
    setText("vbi-stat-analysed", healthy ? estimated : "—");
    setText("vbi-stat-analysed-note", healthy ? "Experimental estimates · not approved tips" : "Prediction display suppressed");
    setText("vbi-stat-gate", approval.activationAllowed === true ? "REVIEW" : "NO BET");
    setText("vbi-stat-gate-note", approval.activationAllowed === true
      ? "Approval report permits controlled review only"
      : "Independent model approval is blocked");

    const pill = byId("vbi-live-pill");
    if (pill) pill.textContent = healthy ? "Sportmonks healthy" : "Feed blocked";
    const panel = byId("vbi-live-summary");
    if (panel) {
      const stamp = Number.isFinite(freshAt)
        ? new Date(freshAt).toLocaleString("en-ZA", { timeZone: "Africa/Johannesburg", dateStyle: "medium", timeStyle: "short" }) + " SAST"
        : "Not available";
      const counts = Object.entries(approval.markets || {}).map(([key, value]) =>
        key.replace(/_/g, " ") + ": " + String(value.status || "NOT READY")
      );
      panel.innerHTML = healthy
        ? "<strong>Sportmonks feed verified</strong><span>Last successful refresh: " + stamp +
          " · " + upcoming.length + " upcoming fixtures · " + estimated +
          " experimental estimates.</span><span class=\"vbi-market-status\">" +
          counts.map(s => s.replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))).join(" · ") +
          "</span>"
        : "<strong>Live feed not verified — NO BET</strong><span>Last successful refresh: " + stamp +
          ". Stale or unavailable data is not presented as current.</span>";
      panel.dataset.feedState = healthy ? "healthy" : "blocked";
    }
  } catch (error) {
    setText("vbi-stat-today", "—");
    setText("vbi-stat-upcoming", "—");
    setText("vbi-stat-analysed", "—");
    setText("vbi-stat-gate", "NO BET");
    setText("vbi-stat-today-note", "Live summary unavailable");
    setText("vbi-stat-upcoming-note", "Check data refresh");
    setText("vbi-stat-analysed-note", "No unverified estimate shown");
    setText("vbi-stat-gate-note", "Approval cannot be confirmed");
    const pill = byId("vbi-live-pill");
    if (pill) pill.textContent = "Data unavailable";
    const panel = byId("vbi-live-summary");
    if (panel) {
      panel.innerHTML = "<strong>Dashboard data unavailable — NO BET</strong><span>VITANGI could not verify all required live data and approval files. Refresh after the provider workflow succeeds.</span>";
      panel.dataset.feedState = "blocked";
    }
  }
})();
