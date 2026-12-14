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


test("service worker shell cache is versioned and old caches are cleared", () => {
  const worker = fs.readFileSync("sw.js", "utf8");
  assert.match(worker, /const CACHE_NAME = "vbi-shell-v[0-9]+";/);
  assert.match(worker, /keys\.filter\(key => key !== CACHE_NAME\)/);
  assert.match(worker, /self\.skipWaiting\(\)/);
  assert.match(worker, /self\.clients\.claim\(\)/);
});
