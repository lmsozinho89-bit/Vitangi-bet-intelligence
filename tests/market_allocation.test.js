const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function runAllocator(predictions) {
  const html = fs.readFileSync('index.html', 'utf8');
  const start = html.indexOf(' const config=[');
  const endMarker = " document.getElementById('model-status')?.remove();";
  const end = html.indexOf(endMarker, start);
  assert.notEqual(start, -1, 'market allocator must exist in index.html');
  assert.notEqual(end, -1, 'market allocator must have its expected end marker');
  const allocator = html.slice(start, end);

  const hosts = new Map();
  const document = {
    getElementById(id) {
      if (!hosts.has(id)) hosts.set(id, { className: '', innerHTML: '' });
      return hosts.get(id);
    }
  };
  vm.runInNewContext(allocator, {
    predictions,
    document,
    escapeHtml: value => String(value ?? ''),
    Map,
    Number,
    String,
    Math
  });
  return hosts;
}

function prediction(id, markets, home = 'Home FC', away = 'Away FC') {
  return { fixtureId: id, date: '2026-12-14', league: 'Test League', home, away, markets };
}

test('assigns a fixture to only its highest-probability qualifying market', () => {
  const hosts = runAllocator([prediction('one', {
    over_1_5: { probability: 0.91 },
    btts: { probability: 0.84 },
    straight_win: { probability: 0.79, selection: 'HOME' }
  })]);
  assert.match(hosts.get('market-over15').innerHTML, /Home FC/);
  for (const id of ['market-team-score', 'market-win', 'market-btts']) {
    assert.match(hosts.get(id).innerHTML, /No qualifying selections/);
  }
});

test('keeps different fixtures in their own market sections without duplicates', () => {
  const hosts = runAllocator([
    prediction('one', { over_1_5: { probability: 0.88 }, btts: { probability: 0.76 } }),
    prediction('two', { btts: { probability: 0.82 } })
  ]);
  assert.match(hosts.get('market-over15').innerHTML, /Home FC/);
  assert.match(hosts.get('market-btts').innerHTML, /Home FC/);
  assert.equal((hosts.get('market-over15').innerHTML.match(/Home FC/g) || []).length, 1);
  assert.equal((hosts.get('market-btts').innerHTML.match(/Home FC/g) || []).length, 1);
});

test('enforces the configured minimum thresholds and ignores invalid probabilities', () => {
  const hosts = runAllocator([prediction('one', {
    over_1_5: { probability: 0.79 },
    btts: { probability: 'not-a-number' },
    straight_win: { probability: 0.75 }
  })]);
  for (const id of ['market-over15', 'market-btts']) {
    assert.match(hosts.get(id).innerHTML, /No qualifying selections/);
  }
  assert.match(hosts.get('market-win').innerHTML, /Home FC/);
});

test('team-to-score selects the stronger side only', () => {
  const hosts = runAllocator([prediction('one', {
    home_team_to_score: { probability: 0.86 },
    away_team_to_score: { probability: 0.83 }
  })]);
  assert.match(hosts.get('market-team-score').innerHTML, /Home FC to score/);
  assert.doesNotMatch(hosts.get('market-team-score').innerHTML, /Away FC to score/);
});

test('uses fixture identity fallback to prevent duplicate team pair entries', () => {
  const hosts = runAllocator([
    { date: '2026-12-14', home: 'Home FC', away: 'Away FC', markets: { over_1_5: { probability: 0.90 }, btts: { probability: 0.80 } } },
    { date: '2026-12-14', home: 'Home FC', away: 'Away FC', markets: { over_1_5: { probability: 0.85 } } }
  ]);
  assert.equal((hosts.get('market-over15').innerHTML.match(/Home FC/g) || []).length, 1);
});
