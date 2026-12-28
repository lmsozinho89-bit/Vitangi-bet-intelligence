"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

test("every inline dashboard script parses as JavaScript", () => {
  const html = fs.readFileSync("index.html", "utf8");
  const scripts = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/gi)]
    .map(match => match[1])
    .filter(source => source.trim());
  assert.ok(scripts.length > 0, "expected at least one inline dashboard script");
  scripts.forEach((source, index) => {
    assert.doesNotThrow(
      () => new vm.Script(source, { filename: "index.html:inline-script-" + index }),
      "inline script " + index + " must parse"
    );
  });
});


test("dashboard market labels match the agreed production thresholds", () => {
  const html = fs.readFileSync("index.html", "utf8");
  assert.match(html, /Over 1\.5 Goals · 80%\+/);
  assert.match(html, /Team to Score · 75%\+/);
  assert.match(html, /Home Team to Score · 75%\+/);
  assert.match(html, /Away Team to Score · 75%\+/);
  assert.match(html, /Team to score at least one goal/);
  assert.match(html, /Select one team — home or away — to score at least one goal/);
  assert.match(html, /different from BTTS/);
  assert.match(html, /Straight Win · 70%\+/);
  assert.match(html, /One of 4–5 daily picks · 70%\+/);
  assert.match(html, /BTTS · 70%\+/);
  assert.doesNotMatch(html, /Either Team to Score · 80%\+/);
  assert.match(html, /BTTS · 70%\+/);
  assert.match(html, /Straight Win · 70%\+/);
});

test("dashboard clearly separates experimental catalogue markets from automated selections", () => {
  const html = fs.readFileSync("index.html", "utf8");
  assert.match(html, /Prediction Markets/);
  assert.match(html, /Experimental probability available; independent approval pending/);
  assert.match(html, /BTTS No · 75%\+/);
  assert.match(html, /Draw · 75%\+/);
  assert.match(html, /Double Chance · 80%\+/);
  assert.match(html, /Standalone outcome probability calculated; independent backtest and approval required/);
});

test("service worker shell cache is versioned and old caches are cleared", () => {
  const worker = fs.readFileSync("sw.js", "utf8");
  assert.match(worker, /const CACHE_NAME = "vbi-shell-v[0-9]+";/);
  assert.match(worker, /keys\.filter\(key => key !== CACHE_NAME\)/);
  assert.match(worker, /self\.skipWaiting\(\)/);
  assert.match(worker, /self\.clients\.claim\(\)/);
});


test("dashboard does not expose an unapproved experimental-estimates panel", () => {
  const html = fs.readFileSync("index.html", "utf8");
  assert.doesNotMatch(html, /id="experimental-estimates"/);
  assert.doesNotMatch(html, /EXPERIMENTAL VIEW:.*approval is still pending/);
  assert.doesNotMatch(html, /approval is not required to display them/);
  for (const id of ["market-over15", "market-team-score", "market-win", "market-btts"]) {
    assert.match(html, new RegExp('id="' + id + '"'));
  }
});

test("runtime market allocation thresholds match the agreed policy", () => {
  const html = fs.readFileSync("index.html", "utf8");
  assert.match(html, /const thresholds=\{over_1_5:0\.80,team_score:0\.75,straight_win:0\.70,btts:0\.70\};/);
});


test("Android dashboard loads a verified daily Pages data bundle with a bundled fallback", () => {
  const html = fs.readFileSync("index.html", "utf8");
  assert.match(html, /VBI_REMOTE_DATA_BASE='https:\/\/lmsozinho89-bit\.github\.io\/Vitangi-bet-intelligence\//);
  assert.match(html, /async function fetchVbiData\(path\)/);
  assert.match(html, /verifyReleaseAt\(VBI_REMOTE_DATA_BASE\)/);
  assert.match(html, /verifyReleaseAt\('\.\/'\)/);
  assert.match(html, /fetchVbiData\('data\/fixtures\.json'\)/);
  assert.match(html, /Remote Sportmonks snapshot/);
  assert.match(html, /Bundled offline snapshot/);
});

test("GitHub Pages rebuilds model evidence and publishes the approved cover asset", () => {
  const workflow = fs.readFileSync(".github/workflows/deploy-pages.yml", "utf8");
  assert.match(workflow, /python scripts\/backtest\.py/);
  assert.match(workflow, /python scripts\/probability_engine\.py/);
  assert.match(workflow, /cp -R assets _site\/assets/);
  assert.match(workflow, /test -s _site\/assets\/vitangi-cover\.webp/);
});

test("approval gate is visible and fails closed when its report is unavailable", () => {
  const html = fs.readFileSync("index.html", "utf8");
  assert.match(html, /id="matches-tested"/);
  assert.match(html, /report\.historyFixtures\?\?0/);
  assert.match(html, /const testedCount=document\.getElementById\('matches-tested'\)/);
  assert.match(html, /testedCount\.textContent=Number\.isFinite\(historicalFixtures\)/);
  assert.match(html, /id="approval-status"/);
  assert.match(html, /id="approval-summary"/);
  assert.match(html, /get\('data\/model_approval\.json'\)/);
  assert.match(html, /get\('data\/backtest\.json'\)/);
  assert.match(html, /get\('data\/release_manifest\.json'\)/);
  assert.match(html, /verifyReleaseAt\(VBI_REMOTE_DATA_BASE\)/);
  assert.match(html, /activationAllowed===true/);
  assert.match(html, /All markets remain NO BET until verified/);
  assert.match(html, /not activated and is not a betting recommendation/);
});

test("approval dashboard reads the actual model approval report schema", () => {
  const report = JSON.parse(fs.readFileSync("data/model_approval.json", "utf8"));
  const html = fs.readFileSync("index.html", "utf8");
  assert.ok(report.markets && report.teamToScoreSideAssessments?.sides);
  for (const key of ["over_1_5", "team_to_score", "btts", "straight_win"]) {
    assert.ok(report.markets[key], "missing approval market: " + key);
  }
  assert.match(html, /report\.teamToScoreSideAssessments\?\.sides/);
  assert.match(html, /m\.calibratedHoldout/);
});


test("dashboard exposes an install action and handles browser install events", () => {
  const html = fs.readFileSync("index.html", "utf8");
  assert.match(html, /id="install-app"/);
  assert.match(html, /\.\/assets\/vitangi-cover\.webp/);
  assert.match(html, /vbi-cover-art/);
  assert.match(html, /MAX_DAILY_FIXTURES/);
  assert.match(html, /Daily Safe Games/);
  assert.match(html, /3\.00–4\.00/);
  assert.match(html, /beforeinstallprompt/);
  assert.match(html, /appinstalled/);
  assert.match(html, /Add to Home screen/);
});

test("service worker refreshes all JSON data before using offline cache", () => {
  const worker = fs.readFileSync("sw.js", "utf8");
  assert.match(worker, /const CACHE_NAME = "vbi-shell-v[0-9]+"/);
  assert.match(worker, /isAppData/);
  assert.match(worker, /\.json\$/);
  assert.match(worker, /fetch\(event\.request, \{ cache: "no-store" \}\)/);
  assert.match(worker, /X-VBI-Data-Source/);
  assert.match(worker, /market_allocation\.js/);
});


test("PWA manifest is installable and every declared icon exists", () => {
  const manifest = JSON.parse(fs.readFileSync("manifest.webmanifest", "utf8"));
  assert.equal(manifest.display, "standalone");
  assert.ok(manifest.name && manifest.short_name);
  assert.ok(manifest.start_url && manifest.scope);
  assert.ok(Array.isArray(manifest.icons) && manifest.icons.length > 0);
  for (const icon of manifest.icons) {
    assert.ok(icon.src, "every manifest icon needs a source path");
    assert.ok(fs.existsSync(icon.src), "manifest icon must exist: " + icon.src);
    assert.match(icon.type || "", /^image\//, "manifest icon must declare an image MIME type");
    assert.ok(icon.sizes, "manifest icon must declare its supported dimensions");
  }
});

test("PWA install shell caches the manifest and declared icon", () => {
  const manifest = JSON.parse(fs.readFileSync("manifest.webmanifest", "utf8"));
  const worker = fs.readFileSync("sw.js", "utf8");
  assert.match(worker, /\.\/manifest\.webmanifest/);
  for (const icon of manifest.icons) {
    assert.ok(worker.includes("./" + icon.src) || worker.includes('"' + icon.src + '"'),
      "service worker shell must cache manifest icon: " + icon.src);
  }
});
