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
  assert.match(html, /Team to Score · 70%\+/);
  assert.match(html, /Straight Win · 70%\+/);
  assert.match(html, /BTTS · 70%\+/);
  assert.doesNotMatch(html, /Either Team to Score · 80%\+/);
  assert.doesNotMatch(html, /BTTS · 75%\+/);
  assert.doesNotMatch(html, /Straight Win · 75%\+/);
});


test("runtime market allocation thresholds match the agreed policy", () => {
  const html = fs.readFileSync("index.html", "utf8");
  assert.match(html, /const thresholds=\{over_1_5:0\.80,team_score:0\.70,straight_win:0\.70,btts:0\.70\};/);
});
