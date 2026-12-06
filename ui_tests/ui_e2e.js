const { JSDOM, VirtualConsole } = require('jsdom');
const fs = require('fs');
const BASE = process.env.INCIDEX_URL || 'http://127.0.0.1:8000';
const dir = '' + require('path').join(__dirname, '..', 'apps/api/app/static') + '/';
const errors = [];
const vc = new VirtualConsole(); vc.on('jsdomError', (e) => errors.push(String(e.message || e))); vc.on('error', (e) => errors.push(String(e)));
(async () => {
  const dom = new JSDOM(fs.readFileSync(dir + 'index.html', 'utf8'), { url: BASE + '/', runScripts: 'outside-only', pretendToBeVisual: true, virtualConsole: vc });
  const w = dom.window, d = w.document;
  w.localStorage.setItem('incidex.role', 'supervisor');
  w.fetch = (u, o) => fetch(new URL(u, BASE), o);
  w.eval(fs.readFileSync(dir + 'app.js', 'utf8'));
  const until = async (fn, what, ms = 8000) => { const t = Date.now(); while (Date.now() - t < ms) { try { const v = fn(); if (v) return v; } catch (e) { /* retry */ } await new Promise((r) => setTimeout(r, 50)); } throw new Error('timeout: ' + what); };
  const btn = (t) => [...d.querySelectorAll('button')].find((b) => b.textContent.trim() === t);
  const field = (label) => [...d.querySelectorAll('label.f')].find((l) => l.textContent.startsWith(label)).nextElementSibling;
  const ok = (c, m) => { if (!c) throw new Error('FAIL: ' + m); console.log('ok -', m); };

  await until(() => /LLM|Rules/.test(d.querySelector('#engine').textContent), 'engine pill');
  ok(d.querySelector('#engine').textContent === 'Rules fallback' || d.querySelector('#engine').textContent.includes('LLM'), 'engine status shown: ' + d.querySelector('#engine').textContent);
  await until(() => d.querySelector('#who').textContent.includes('supervisor'), 'who pill');
  await until(() => d.querySelector('#main').textContent.includes('No cases yet'), 'empty inbox');
  ok(true, 'inbox renders empty state');

  w.location.hash = '#/new';
  await until(() => btn('Load demo text'), 'new view');
  btn('Load demo text').click(); btn('Analyse report').click();
  await until(() => w.location.hash.startsWith('#/case/'), 'navigate to case');
  await until(() => d.querySelector('.split mark'), 'highlights');
  const marks = d.querySelectorAll('#report mark');
  ok(marks.length >= 3, 'evidence highlights rendered: ' + marks.length);
  ok(field('Event category').value === 'fall' && field('Event date').value === '2024-03-12', 'form populated (category fall, date 2024-03-12)');
  ok(d.querySelectorAll('.factor').length >= 1, 'factors listed');

  field('Location').value = 'Lahore, PK';
  btn('Save edits').click();
  await until(() => [...d.querySelectorAll('.tag.h')].length >= 1, 'edited tag after save');
  ok(d.body.textContent.includes('Audit trail') && d.body.textContent.includes('edited by supervisor'), 'audit trail shows edit');

  const ap = btn('Approve'); ok(!ap.disabled, 'approve enabled for supervisor');
  ap.click();
  await until(() => d.querySelector('.badge.APPROVED'), 'approved badge');
  ok(btn('Save edits').disabled, 'approved case is read-only');

  // XSS: hostile report must render as text only
  const r = await fetch(BASE + '/api/v1/cases', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text: 'Worker slipped near <img src=x onerror=alert(1)> the dock and bruised his arm on a wet floor today.', source_id: '<b>x</b>' }) });
  const c2 = await r.json(); w.location.hash = '#/case/' + c2.id;
  await until(() => d.querySelector('#report') && d.querySelector('#report').textContent.includes('<img'), 'hostile text shown');
  ok(!d.querySelector('#report img') && !d.querySelector('b + span img'), 'no HTML injection in report');

  w.location.hash = '#/dashboard';
  await until(() => d.querySelector('.chart .r'), 'dashboard charts');
  ok([...d.querySelectorAll('.chart .r')].some((x) => x.textContent.startsWith('fall')), 'dashboard shows aggregated category');

  w.location.hash = '#/admin';
  await until(() => d.body.textContent.includes('Outbox'), 'admin view');
  ok(true, 'admin view renders for supervisor');

  w.location.hash = '#/inbox';
  await until(() => d.querySelector('tbody tr.click'), 'inbox rows');
  ok(d.querySelectorAll('tbody tr.click').length >= 2, 'inbox lists cases');
  ok(errors.length === 0, 'no runtime errors ' + JSON.stringify(errors));
  console.log('ALL UI CHECKS PASSED'); process.exit(0);
})().catch((e) => { console.error(e.message); console.error('runtime errors:', errors); process.exit(1); });
