'use strict';
/* INCIDEX front end: dependency-free SPA served by the API (same origin) or hosted elsewhere (set base URL in Settings). */
const $ = (s, r = document) => r.querySelector(s);
const LS = (k, d) => { try { return localStorage.getItem('incidex.' + k) ?? d; } catch { return d; } };
const setLS = (k, v) => { try { localStorage.setItem('incidex.' + k, v); } catch { /* ignore */ } };

function h(tag, attrs, ...kids) {
  const e = document.createElement(tag), late = {};
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'style') e.style.cssText = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k === 'value' || k === 'checked' || k === 'disabled') late[k] = v;
    else e.setAttribute(k, v === true ? '' : v);
  }
  for (const c of kids.flat(Infinity)) if (c != null && c !== false) e.append(c.nodeType ? c : document.createTextNode(String(c)));
  for (const [k, v] of Object.entries(late)) e[k] = v;
  return e;
}

const S = { base: LS('base', ''), key: LS('key', ''), role: LS('role', 'analyst'), user: LS('user', ''), taxo: null, health: null, me: null };
const role = () => (S.me && S.me.role) || S.role;
const canApprove = () => ['supervisor', 'admin'].includes(role());

class ApiError extends Error {
  constructor(status, detail) { super(typeof detail === 'string' ? detail : (detail && detail.message) || JSON.stringify(detail)); this.status = status; this.detail = detail; }
}
function authHeaders(json) {
  const hd = {};
  if (json) hd['Content-Type'] = 'application/json';
  if (S.key) hd['X-API-Key'] = S.key; else { hd['X-Role'] = S.role; hd['X-User'] = S.user || S.role; }
  return hd;
}
async function api(path, { method = 'GET', body, form } = {}) {
  const opt = { method, headers: authHeaders(!form) };
  if (form) opt.body = form; else if (body !== undefined) opt.body = JSON.stringify(body);
  let r;
  try { r = await fetch(S.base + '/api/v1' + path, opt); }
  catch { throw new ApiError(0, 'Cannot reach the backend at ' + (S.base || location.origin) + '. Is it running?'); }
  const t = await r.text(); let j; try { j = t ? JSON.parse(t) : null; } catch { j = t; }
  if (!r.ok) throw new ApiError(r.status, j && j.detail !== undefined ? j.detail : j);
  return j;
}
async function download(path, name) {
  const r = await fetch(S.base + '/api/v1' + path, { headers: authHeaders(false) });
  if (!r.ok) throw new ApiError(r.status, (await r.text()).slice(0, 200));
  const a = h('a', { href: URL.createObjectURL(await r.blob()), download: name }); document.body.append(a); a.click(); a.remove();
}

function toast(msg, kind = '') {
  const t = h('div', { class: 'toast ' + kind }, msg); $('#toasts').append(t); setTimeout(() => t.remove(), kind === 'bad' ? 7000 : 3500);
}
const fail = (e) => toast(e.message || String(e), 'bad');
function dialog(content) {
  const d = $('#dlg'); d.replaceChildren(...[].concat(content));
  if (d.showModal) { if (!d.open) d.showModal(); } else d.setAttribute('open', '');
  return d;
}
function closeDialog() { const d = $('#dlg'); if (d.close) d.close(); else d.removeAttribute('open'); }
function ask(title, text, { yes = 'OK', input = null, danger = false } = {}) {
  return new Promise((res) => {
    const inp = input != null ? h('input', { value: input }) : null;
    dialog([h('h1', {}, title), h('p', {}, text), inp, h('div', { class: 'row', style: 'margin-top:12px;justify-content:flex-end' },
      h('button', { onclick: () => { closeDialog(); res(null); } }, 'Cancel'),
      h('button', { class: danger ? 'danger' : 'primary', onclick: () => { closeDialog(); res(inp ? inp.value : true); } }, yes))]);
  });
}

const BLOCKING = ['schema_invalid', 'invalid_date', 'low_confidence', 'low_retrieval_similarity', 'possible_prompt_injection'];
const ISSUE_HELP = {
  low_confidence: 'Classification confidence is below the threshold. Check incident type and category, then edit them or tick "Confirm classification".',
  low_retrieval_similarity: 'Hybrid RAG similarity was below the abstention threshold. Verify incident type and category, then edit or tick "Confirm classification".',
  possible_prompt_injection: 'The report contains instruction-like text. Read the report, then tick "I reviewed flagged content".',
  invalid_date: 'The proposed date was invalid or in the future. Enter a valid date or clear it.',
  schema_invalid: 'The model output failed validation, so no record was built. Use Reprocess or resubmit.',
  evidence_not_found: 'An extracted field lacked a verbatim quote in the report and was cleared for safety. Check and fill from the text if needed.',
  factor_rejected: 'One or more proposed factors were rejected because their justification is not in the report.',
  factor_stage_failed: 'Factor inference returned invalid output, so no factors were recorded.',
  rules_fallback: 'The local LLM was unreachable; the rule-based baseline produced this record. Reprocess once Ollama is running.',
};
const fmt = (s) => (s ? String(s).replace('T', ' ').slice(0, 16) : '');
const badge = (s) => h('span', { class: 'badge ' + s }, s.replaceAll('_', ' '));
const conf = (c) => (c == null ? h('span', { class: 'muted' }, '-') : h('div', { class: 'row', style: 'gap:6px;flex-wrap:nowrap' }, h('div', { class: 'bar', style: 'width:60px' }, h('i', { style: `width:${Math.round(c * 100)}%` })), h('span', { class: 'small' }, c.toFixed(2))));

/* ---------------- shell ---------------- */
async function refreshHealth() {
  try {
    const r = await fetch(S.base + '/health'); S.health = await r.json(); const e = $('#engine'), hl = S.health;
    if (hl.effective_backend === 'llm') {
      e.className = 'pill ' + (hl.models_missing.length ? 'warn' : 'ok');
      e.textContent = hl.models_missing.length ? 'LLM: missing ' + hl.models_missing.join(', ') : 'LLM (Ollama)';
      e.title = hl.models_missing.length ? 'Run: ollama pull ' + hl.models_missing[0] : 'Local model server active';
    } else { e.className = 'pill warn'; e.textContent = 'Rules fallback'; e.title = 'Ollama not reachable: using the rule-based baseline'; }
  } catch { const e = $('#engine'); e.className = 'pill bad'; e.textContent = 'API offline'; }
}
function renderWho() { const w = $('#who'); w.textContent = (S.me ? S.me.user + ' · ' : '') + role(); }
function setBanner(msg, bad) { const b = $('#banner'); b.textContent = msg || ''; b.className = 'banner' + (msg ? '' : ' hidden') + (bad ? ' bad' : ''); }

function openSettings() {
  const base = h('input', { value: S.base, placeholder: 'empty = same origin, e.g. http://127.0.0.1:8000' });
  const key = h('input', { type: 'password', value: S.key, placeholder: 'only if the server sets INCIDEX_API_KEYS' });
  const rl = h('select', {}, ['analyst', 'supervisor', 'admin'].map((r) => h('option', { value: r }, r))); rl.value = S.role;
  const user = h('input', { value: S.user, placeholder: 'name shown in the audit log' });
  dialog([h('h1', {}, 'Settings'),
    h('label', { class: 'f' }, 'Backend URL'), base,
    h('label', { class: 'f', style: 'margin-top:8px' }, 'API key'), key,
    h('label', { class: 'f', style: 'margin-top:8px' }, 'Role (demo mode, ignored when an API key is set)'), rl,
    h('label', { class: 'f', style: 'margin-top:8px' }, 'Your name'), user,
    h('div', { class: 'row', style: 'margin-top:14px;justify-content:flex-end' }, h('button', { onclick: closeDialog }, 'Cancel'),
      h('button', { class: 'primary', onclick: async () => {
        S.base = base.value.trim().replace(/\/$/, ''); S.key = key.value.trim(); S.role = rl.value; S.user = user.value.trim();
        setLS('base', S.base); setLS('key', S.key); setLS('role', S.role); setLS('user', S.user); closeDialog(); await boot();
      } }, 'Save'))]);
}

async function boot() {
  setBanner('');
  await refreshHealth();
  try { S.me = await api('/me'); S.taxo = await api('/taxonomy'); }
  catch (e) {
    S.me = null; renderWho();
    if (e.status === 401) { setBanner('API key required or invalid. Open Settings and enter a valid key.', true); }
    else setBanner(e.message, true);
    $('#main').replaceChildren(h('div', { class: 'card' }, 'Cannot load the application: ' + e.message)); return;
  }
  renderWho(); route();
}

/* ---------------- router ---------------- */
function route() {
  const parts = (location.hash || '#/inbox').replace(/^#\//, '').split('/');
  const name = parts[0] || 'inbox', root = $('#main');
  document.querySelectorAll('#nav a').forEach((a) => a.classList.toggle('on', a.dataset.r === (name === 'case' ? 'inbox' : name)));
  root.replaceChildren();
  const views = { inbox: viewInbox, new: viewNew, case: viewCase, dashboard: viewDashboard, admin: viewAdmin };
  (views[name] || viewInbox)(root, parts[1]).catch(fail);
}

/* ---------------- inbox ---------------- */
const IB = { q: '', status: '', cat: '', sort: 'created_desc', offset: 0, limit: 25 };
async function viewInbox(root) {
  const kp = h('div', { class: 'kpis' }), tbl = h('div', { class: 'card', style: 'padding:0;overflow:auto' }), pg = h('div', { class: 'row', style: 'margin-top:8px' });
  let t;
  const search = h('input', { value: IB.q, placeholder: 'Search report text or summary', oninput: (e) => { clearTimeout(t); t = setTimeout(() => { IB.q = e.target.value; IB.offset = 0; load(); }, 250); } });
  const st = h('select', { onchange: (e) => { IB.status = e.target.value; IB.offset = 0; load(); } }, h('option', { value: '' }, 'All statuses'),
    ['NEEDS_REVIEW', 'READY_FOR_ANALYST', 'UNDER_REVIEW', 'APPROVED', 'RETURNED'].map((s) => h('option', { value: s }, s.replaceAll('_', ' ')))); st.value = IB.status;
  const ct = h('select', { onchange: (e) => { IB.cat = e.target.value; IB.offset = 0; load(); } }, h('option', { value: '' }, 'All categories'), S.taxo.event_categories.map((c) => h('option', { value: c }, c))); ct.value = IB.cat;
  const so = h('select', { onchange: (e) => { IB.sort = e.target.value; load(); } },
    [['created_desc', 'Newest first'], ['created_asc', 'Oldest first'], ['confidence_asc', 'Lowest confidence'], ['confidence_desc', 'Highest confidence']].map(([v, l]) => h('option', { value: v }, l))); so.value = IB.sort;
  root.append(h('h1', {}, 'Inbox'), kp, h('div', { class: 'row', style: 'margin-bottom:10px' }, h('div', { class: 'grow' }, search), st, ct, so,
    h('button', { class: 'primary', onclick: () => { location.hash = '#/new'; } }, 'New report')), tbl, pg);
  api('/metrics').then((m) => {
    const kpi = (v, l) => h('div', { class: 'kpi' }, h('b', {}, v ?? '-'), h('span', {}, l));
    kp.replaceChildren(kpi(m.cases, 'cases'), kpi(m.by_status.NEEDS_REVIEW || 0, 'need review'), kpi(m.by_status.APPROVED || 0, 'approved'),
      kpi(m.abstention_rate != null ? Math.round(m.abstention_rate * 100) + '%' : '-', 'abstention at intake'),
      kpi(m.latency_ms_median != null ? m.latency_ms_median + ' ms' : '-', 'median latency'));
  }).catch(() => {});
  async function load() {
    const p = new URLSearchParams({ limit: IB.limit, offset: IB.offset, sort: IB.sort });
    if (IB.q) p.set('q', IB.q); if (IB.status) p.set('status', IB.status); if (IB.cat) p.set('event_category', IB.cat);
    const r = await api('/cases?' + p);
    if (!r.items.length) { tbl.replaceChildren(h('div', { style: 'padding:20px', class: 'muted' }, r.total === 0 && !IB.q && !IB.status && !IB.cat ? 'No cases yet. Create one with "New report".' : 'No cases match these filters.')); pg.replaceChildren(); return; }
    tbl.replaceChildren(h('table', {}, h('thead', {}, h('tr', {}, ['Status', 'Category', 'Type', 'Confidence', 'Flags', 'Assignee', 'Edits', 'Summary', 'Created'].map((c) => h('th', {}, c)))),
      h('tbody', {}, r.items.map((c) => h('tr', { class: 'click', onclick: () => { location.hash = '#/case/' + c.id; } },
        h('td', {}, badge(c.status)), h('td', {}, c.event_category || '-'), h('td', {}, c.incident_type || '-'), h('td', {}, conf(c.confidence)),
        h('td', {}, c.issue_codes.filter((x) => BLOCKING.includes(x)).map((x) => h('span', { class: 'chip bad' }, x.replaceAll('_', ' '))), c.backend === 'rules' ? h('span', { class: 'chip' }, 'rules') : null),
        h('td', { class: 'small' }, c.assignee || ''), h('td', {}, c.human_edits || ''), h('td', { class: 'sum' }, c.summary || c.source_id), h('td', { class: 'small muted' }, fmt(c.created_at)))))));
    const last = Math.min(IB.offset + IB.limit, r.total);
    pg.replaceChildren(h('span', { class: 'muted small' }, `${IB.offset + 1}-${last} of ${r.total}`), h('span', { class: 'sp' }),
      h('button', { disabled: IB.offset === 0, onclick: () => { IB.offset = Math.max(0, IB.offset - IB.limit); load(); } }, 'Previous'),
      h('button', { disabled: last >= r.total, onclick: () => { IB.offset += IB.limit; load(); } }, 'Next'));
  }
  await load();
}

/* ---------------- new report ---------------- */
const EXAMPLE = 'On 2024-03-12 a scaffolder at a construction site in Lahore stepped onto an unguarded edge while carrying planks and fell 3 metres. He fractured his left wrist. No harness was in use and the supervisor was not on site. (Demo text for trying the interface.)';
async function viewNew(root) {
  const body = h('div'); let tab = 'paste';
  const tabs = h('div', { class: 'tabs' });
  const draw = () => {
    tabs.replaceChildren(...[['paste', 'Paste text'], ['file', 'Upload file'], ['batch', 'Batch (CSV / JSONL)']].map(([k, l]) => h('button', { class: tab === k ? 'on' : '', onclick: () => { tab = k; draw(); } }, l)));
    body.replaceChildren({ paste: pasteForm, file: fileForm, batch: batchForm }[tab]());
  };
  root.append(h('h1', {}, 'New report'), tabs, h('div', { class: 'card' }, body)); draw();
}
async function submitCase(make, again) {
  try { const c = await make(false); location.hash = '#/case/' + c.id; }
  catch (e) {
    if (e.status === 409 && e.detail && e.detail.existing_case_id) {
      dialog([h('h1', {}, 'Duplicate report'), h('p', {}, 'The same report text already exists as a case.'),
        h('div', { class: 'row', style: 'justify-content:flex-end' }, h('button', { onclick: closeDialog }, 'Cancel'),
          h('button', { onclick: () => { closeDialog(); location.hash = '#/case/' + e.detail.existing_case_id; } }, 'Open existing'),
          h('button', { class: 'primary', onclick: async () => { closeDialog(); try { const c = await make(true); location.hash = '#/case/' + c.id; } catch (x) { fail(x); } } }, 'Create anyway'))]);
    } else fail(e);
  }
}
function pasteForm() {
  const ta = h('textarea', { rows: 9, placeholder: 'Paste an incident or accident narrative (at least 20 characters)…' });
  const sid = h('input', { placeholder: 'Reference / source id (optional)' });
  const dom = h('select', {}, [
    h('option', { value: 'auto' }, 'Auto (industrial + traffic)'),
    h('option', { value: 'industrial' }, 'Industrial hazard'),
    h('option', { value: 'traffic' }, 'Traffic / vehicle'),
  ]);
  const img = h('input', { type: 'file', accept: 'image/*' });
  const preview = h('div', { class: 'row hidden', style: 'margin-top:8px' });
  const clr = h('button', { type: 'button', onclick: () => { img.value = ''; preview.replaceChildren(); preview.classList.add('hidden'); } }, 'Remove image');
  img.addEventListener('change', () => {
    const f = img.files[0];
    if (!f) { preview.replaceChildren(); preview.classList.add('hidden'); return; }
    const url = URL.createObjectURL(f);
    preview.classList.remove('hidden');
    preview.replaceChildren(h('img', { class: 'thumb-preview', src: url, alt: 'Scene preview' }), h('span', { class: 'small muted' }, f.name), clr);
  });
  const go = h('button', { class: 'primary', onclick: async () => {
    if (ta.value.trim().length < 20) return toast('Enter at least 20 characters', 'bad');
    go.disabled = true; go.textContent = 'Analysing…';
    const hasImg = !!(img.files && img.files[0]);
    const useMultimodal = hasImg || dom.value !== 'auto';
    await submitCase((dup) => {
      if (useMultimodal) {
        const fd = new FormData();
        fd.append('text', ta.value);
        fd.append('source_id', sid.value || 'ui');
        fd.append('domain', dom.value);
        if (dup) fd.append('allow_duplicate', 'true');
        if (hasImg) fd.append('image', img.files[0]);
        return api('/cases/analyze-multimodal', { method: 'POST', form: fd });
      }
      return api('/cases' + (dup ? '?allow_duplicate=true' : ''), { method: 'POST', body: { text: ta.value, source_id: sid.value || 'ui' } });
    });
    go.disabled = false; go.textContent = 'Analyse report';
  } }, 'Analyse report');
  return h('div', {}, ta,
    h('div', { class: 'row', style: 'margin-top:10px' },
      h('div', { class: 'grow' }, h('label', { class: 'f' }, 'Source ID'), sid),
      h('div', { class: 'grow' }, h('label', { class: 'f' }, 'Detection domain'), dom),
      h('div', { class: 'grow' }, h('label', { class: 'f' }, 'Scene image (optional, YOLOv11)'), img)),
    preview,
    h('div', { class: 'row', style: 'margin-top:10px;justify-content:flex-end' },
      h('button', { onclick: () => { ta.value = EXAMPLE; } }, 'Load demo text'), go));
}
function fileForm() {
  const f = h('input', { type: 'file', accept: '.txt,.pdf' });
  const go = h('button', { class: 'primary', onclick: async () => {
    if (!f.files[0]) return toast('Choose a .txt or .pdf file', 'bad');
    go.disabled = true;
    await submitCase((dup) => { const fd = new FormData(); fd.append('file', f.files[0]); return api('/cases/upload' + (dup ? '?allow_duplicate=true' : ''), { method: 'POST', form: fd }); });
    go.disabled = false;
  } }, 'Upload and analyse');
  return h('div', {}, h('div', { class: 'drop' }, 'Text or text-layer PDF. Scanned PDFs and images are an Extended feature and are rejected.', h('div', { style: 'margin-top:10px' }, f)), h('div', { class: 'row', style: 'margin-top:10px;justify-content:flex-end' }, go));
}
function batchForm() {
  const f = h('input', { type: 'file', accept: '.csv,.jsonl' }), col = h('input', { value: 'text' }), idc = h('input', { placeholder: 'optional' });
  const out = h('div', { style: 'margin-top:10px' });
  const go = h('button', { class: 'primary', onclick: async () => {
    if (!f.files[0]) return toast('Choose a .csv or .jsonl file', 'bad');
    const fd = new FormData(); fd.append('file', f.files[0]); go.disabled = true;
    try {
      const q = new URLSearchParams(); if (f.files[0].name.endsWith('.csv')) { q.set('text_col', col.value || 'text'); if (idc.value) q.set('id_col', idc.value); }
      let j = await api('/cases/batch/upload?' + q, { method: 'POST', form: fd });
      const bar = h('i', { style: 'width:0' }), msg = h('div', { class: 'small' }); out.replaceChildren(h('div', { class: 'prog' }, bar), msg);
      while (j.status === 'queued' || j.status === 'running') {
        const d = j.done + j.skipped + j.failed; bar.style.width = (j.total ? 100 * d / j.total : 0) + '%';
        msg.textContent = `${d}/${j.total} processed (created ${j.done}, duplicates skipped ${j.skipped}, failed ${j.failed})`;
        await new Promise((r) => setTimeout(r, 1200)); j = await api('/jobs/' + j.id);
      }
      bar.style.width = '100%'; msg.textContent = `Batch ${j.status}: ${j.done} created, ${j.skipped} duplicates skipped, ${j.failed} failed.`;
      out.append(...j.errors.slice(0, 5).map((e) => h('div', { class: 'small', style: 'color:var(--bad)' }, `Row ${e.index + 1}: ${e.error}`)), h('div', { style: 'margin-top:8px' }, h('a', { href: '#/inbox' }, 'Open inbox')));
    } catch (e) { fail(e); }
    go.disabled = false;
  } }, 'Start batch');
  return h('div', {}, h('div', { class: 'drop' }, 'CSV (pick the text column) or JSONL with {"text", "source_id"} per line.', h('div', { style: 'margin-top:10px' }, f)),
    h('div', { class: 'row', style: 'margin-top:10px' }, h('div', { class: 'grow' }, h('label', { class: 'f' }, 'CSV text column'), col), h('div', { class: 'grow' }, h('label', { class: 'f' }, 'CSV id column'), idc), go), out);
}

/* ---------------- case review ---------------- */
const FIELDS = [
  { k: 'summary', l: 'Summary', t: 'area', full: true, get: (i) => i.summary },
  { k: 'event_date', l: 'Event date', t: 'date', ev: 'event_date', get: (i) => i.event_date },
  { k: 'location', l: 'Location', ev: 'location', get: (i) => i.location },
  { k: 'activity', l: 'Activity', ev: 'activity', full: true, get: (i) => i.activity },
  { k: 'nature', l: 'Injury nature', ev: 'injury_or_damage', get: (i) => i.injury_or_damage.nature },
  { k: 'body_part', l: 'Body part', ev: 'injury_or_damage', get: (i) => i.injury_or_damage.body_part },
  { k: 'severity', l: 'Severity', t: 'sel', opts: () => S.taxo.severities, blank: true, ev: 'injury_or_damage', get: (i) => i.injury_or_damage.severity },
  { k: 'incident_type', l: 'Incident type', t: 'sel', opts: () => S.taxo.incident_types, get: (i) => i.incident_type },
  { k: 'event_category', l: 'Event category', t: 'sel', opts: () => S.taxo.event_categories, get: (i) => i.event_category },
];
const keyLabel = (k) => (k.startsWith('factor:') ? 'Factor: ' + k.slice(7) : { injury_or_damage: 'Injury / damage' }[k] || k.replaceAll('_', ' '));

function reportNodes(text, prov) {
  const ranges = prov.filter((p) => p.span).map((p) => ({ s: p.span.start, e: p.span.end, k: p.field, t: p.field.startsWith('factor:') ? 'factor' : 'field' }));
  const pts = [...new Set([0, text.length, ...ranges.flatMap((r) => [r.s, r.e])])].filter((x) => x >= 0 && x <= text.length).sort((a, b) => a - b), out = [];
  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i], b = pts[i + 1], act = ranges.filter((r) => r.s <= a && r.e >= b), chunk = text.slice(a, b);
    out.push(act.length ? h('mark', { class: act[0].t, 'data-k': act.map((r) => r.k).join(' '), title: act.map((r) => keyLabel(r.k)).join(', '), onclick: (e) => focusEv(act[0].k, e.target) }, chunk) : chunk);
  }
  return out;
}
function focusEv(key) {
  const m = [...document.querySelectorAll('mark')].filter((x) => (x.dataset.k || '').split(' ').includes(key));
  if (!m.length) return toast('No evidence span for this item', 'bad');
  m[0].scrollIntoView({ block: 'center', behavior: 'smooth' }); m.forEach((x) => { x.classList.add('flash'); setTimeout(() => x.classList.remove('flash'), 1400); });
}

async function viewCase(root, id) {
  const c = await api('/cases/' + id), r = c.record, inc = r.incident, locked = c.status === 'APPROVED';
  const orig = {}, ctl = {};
  const issues = r.issues, blocking = issues.filter((i) => BLOCKING.includes(i.code));
  const hasLow = issues.some((i) => i.code === 'low_confidence' || i.code === 'low_retrieval_similarity'), hasInj = issues.some((i) => i.code === 'possible_prompt_injection');

  const head = h('div', { class: 'row', style: 'margin-bottom:10px' }, h('a', { href: '#/inbox' }, '← Inbox'), badge(c.status),
    r.decision === 'ABSTAIN' ? h('span', { class: 'badge ABSTAIN' }, 'ABSTAIN') : null,
    h('span', { class: 'muted small' }, `${r.backend === 'llm' ? 'LLM' : 'Rules'} · ${r.model_version} · ${r.latency_ms} ms · taxonomy ${r.taxonomy_version}`), h('span', { class: 'sp' }),
    h('span', { class: 'muted small' }, c.source_id));

  const issuesBox = issues.length || (r.rejected_factors || []).length ? h('div', { class: 'card' }, h('h2', {}, 'Issues'),
    issues.map((i) => h('div', { class: 'issue' + (BLOCKING.includes(i.code) ? ' blocking' : '') }, h('b', {}, i.code.replaceAll('_', ' ') + (BLOCKING.includes(i.code) ? ' (blocks approval)' : '')),
      h('div', {}, ISSUE_HELP[i.code] || i.message)))) : null;

  const visUrl = r.annotated_image_url || c.annotated_image_url;
  const visList = r.visual_evidence || c.detections || [];
  const visBox = visUrl ? h('div', { class: 'card' },
    h('div', { class: 'row', style: 'margin-bottom:6px' },
      h('h2', { style: 'margin:0' }, 'Scene Visual Evidence (YOLOv11)'),
      h('span', { class: 'sp' }),
      r.domain ? h('span', { class: 'chip' }, r.domain) : null),
    h('img', { class: 'scene-preview', src: S.base + visUrl, alt: 'Annotated scene detections' }),
    visList.length ? h('div', {}, visList.map((d) => h('span', { class: 'chip' }, `${d.class_name} (${Math.round(d.confidence * 100)}%)`)))
      : h('div', { class: 'small muted' }, 'No hazards detected above confidence threshold.')) : null;

  const left = h('div', {}, visBox, h('div', { class: 'card' }, h('h2', {}, 'Report (highlighted = extracted evidence)'),
    h('div', { class: 'row small', style: 'margin-bottom:6px' }, h('mark', { class: 'field' }, 'field'), h('mark', { class: 'factor' }, 'factor')),
    h('div', { class: 'report', id: 'report' }, reportNodes(c.text, r.provenance))));

  let right;
  if (!inc) right = h('div', { class: 'card' }, h('h2', {}, 'Extracted record'), 'No incident was extracted. Use Reprocess or resubmit the report.');
  else {
    const humanKeys = new Set(r.provenance.filter((p) => p.method === 'human').map((p) => p.field));
    const form = h('div', { class: 'fgrid' }, FIELDS.map((f) => {
      const v = f.get(inc) ?? ''; orig[f.k] = v;
      const el = f.t === 'area' ? h('textarea', { rows: 3 }) : f.t === 'sel' ? h('select', {}, f.blank ? h('option', { value: '' }, '') : null, f.opts().map((o) => h('option', { value: o }, o))) : h('input', { type: f.t === 'date' ? 'date' : 'text' });
      el.value = v; el.disabled = locked; ctl[f.k] = el;
      const p = f.ev && r.provenance.find((x) => x.field === f.ev && x.span);
      return h('div', { class: f.full ? 'full' : '' }, h('label', { class: 'f' }, f.l, p ? h('span', { class: 'ev', onclick: () => focusEv(f.ev) }, 'evidence') : null,
        humanKeys.has(f.k) ? h('span', { class: 'tag h' }, 'edited') : null), el);
    }));
    const factors = inc.factors.map((f) => {
      const cb = h('input', { type: 'checkbox', disabled: locked, 'data-code': f.code });
      return h('div', { class: 'factor' }, cb, h('div', {}, h('b', {}, f.code.replaceAll('_', ' ')), ' ', h('q', { onclick: () => focusEv('factor:' + f.code) }, f.justification_span.quote), f.rationale ? h('div', { class: 'muted small' }, f.rationale) : null));
    });
    const rej = (r.rejected_factors || []).map((f) => h('div', { class: 'small muted', style: 'padding:3px 0' }, `Rejected: ${f.code} (justification not found in report)`));
    const addCode = h('select', { disabled: locked }, h('option', { value: '' }, 'Add factor…'), S.taxo.factors.map((x) => h('option', { value: x }, x))), addQ = h('input', { disabled: locked, placeholder: 'Exact quote from the report' });
    const cf = h('input', { type: 'checkbox', disabled: locked }), ak = h('input', { type: 'checkbox', disabled: locked });
    ctl._cf = cf; ctl._ak = ak; ctl._addCode = addCode; ctl._addQ = addQ;
    const save = h('button', { class: 'primary', disabled: locked, onclick: () => saveCase(c, orig, ctl, factors) }, 'Save edits');
    right = h('div', {}, h('div', { class: 'card' }, h('h2', {}, 'Extracted record'), form,
      h('div', { class: 'small muted', style: 'margin-top:8px' }, `Confidence ${inc.confidence}` + (r.retrieval_top_similarity != null ? ` · hybrid sim ${r.retrieval_top_similarity}` : '') + (inc.classification_support != null ? ` · retrieval support ${inc.classification_support}` : ''))),
      h('div', { class: 'card' }, h('h2', {}, 'Contributing factors'), factors.length ? factors : h('div', { class: 'muted small' }, 'No supported factors.'), rej,
        h('div', { class: 'row', style: 'margin-top:8px' }, h('div', { class: 'grow' }, addCode), h('div', { class: 'grow', style: 'flex:2' }, addQ))),
      h('div', { class: 'card' }, h('h2', {}, 'Review'),
        h('label', { class: 'small row', style: 'gap:6px' }, cf, 'Confirm classification' + (hasLow ? ' (clears low confidence)' : '')),
        h('label', { class: 'small row', style: 'gap:6px;margin:4px 0 10px' }, ak, 'I reviewed flagged content' + (hasInj ? ' (clears injection flag)' : '')),
        h('div', { class: 'row' }, save)));
  }
  const asg = h('input', { value: c.assignee || '', placeholder: 'assign to email' });
  const actions = h('div', { class: 'card' }, h('h2', {}, 'Actions'), h('div', { class: 'row' },
    h('button', { class: 'primary', id: 'approveBtn', disabled: locked || !canApprove() || !inc || blocking.length > 0, title: !canApprove() ? 'Supervisor or admin only' : blocking.length ? 'Resolve blocking issues first' : '', onclick: async () => { try { await api(`/cases/${id}/approve`, { method: 'POST' }); toast('Approved', 'ok'); route(); } catch (e) { fail(e); } } }, 'Approve'),
    h('button', { disabled: locked, onclick: async () => { const reason = await ask('Return case', 'Reason (optional)', { yes: 'Return', input: '' }); if (reason === null) return; try { await api(`/cases/${id}/return`, { method: 'POST', body: { reason } }); toast('Returned'); route(); } catch (e) { fail(e); } } }, 'Return'),
    h('button', { disabled: locked, onclick: async () => {
      let force = false;
      if (c.status === 'UNDER_REVIEW') { if (!(await ask('Reprocess', 'This discards analyst edits and re-runs the pipeline.', { yes: 'Discard and reprocess', danger: true }))) return; force = true; }
      try { await api(`/cases/${id}/reprocess` + (force ? '?force=true' : ''), { method: 'POST' }); toast('Reprocessed', 'ok'); route(); } catch (e) { fail(e); } } }, 'Reprocess'),
    h('span', { class: 'sp' }), h('div', { class: 'grow' }, asg),
    h('button', { onclick: async () => { try { const x = await api(`/cases/${id}/assign`, { method: 'POST', body: { email: asg.value } }); toast('Assigned. Email: ' + x.notification.status, x.notification.status === 'sent' ? 'ok' : ''); route(); } catch (e) { fail(e); } } }, 'Assign')));

  const sim = h('div', { class: 'card' }, h('h2', {}, 'Similar cases & Hybrid RAG'), h('button', { onclick: async (ev) => {
    ev.target.disabled = true; try { const s = await api(`/cases/${id}/similar?k=5`); sim.replaceChildren(h('h2', {}, 'Similar cases & Hybrid RAG'),
      h('div', { class: 'small muted' }, 'Hybrid RAG (BM25 + BGE-small RRF)'), (s.hybrid_docs && s.hybrid_docs.length) ? s.hybrid_docs.map((x) => h('div', { class: 'small', style: 'padding:3px 0' }, h('span', { class: 'chip' }, `${x.code} · rrf ${x.rrf_score}` + (x.dense_similarity != null ? ` · sim ${x.dense_similarity}` : '')), x.text)) : h('div', { class: 'small muted' }, 'None'),
      h('div', { class: 'small muted', style: 'margin-top:8px' }, 'Labelled reference cases'), s.reference.length ? s.reference.map((x) => h('div', { class: 'small', style: 'padding:3px 0' }, h('span', { class: 'chip' }, x.event_category), x.text)) : h('div', { class: 'small muted' }, 'None (build data/processed first)'),
      h('div', { class: 'small muted', style: 'margin-top:8px' }, 'In this system'), s.local.length ? s.local.map((x) => h('div', { class: 'small', style: 'padding:3px 0' }, h('a', { href: '#/case/' + x.case_id }, (x.summary || x.case_id).slice(0, 110)), ' ', h('span', { class: 'chip' }, x.status))) : h('div', { class: 'small muted' }, 'None')); } catch (e) { fail(e); ev.target.disabled = false; } } }, 'Find similar'));

  const tl = h('div', { class: 'card' }, h('h2', {}, 'Audit trail'), h('div', { class: 'tl' }, c.audit.map((a) => {
    let d = ''; try { const o = a.detail_json ? JSON.parse(a.detail_json) : null; if (o && o.changes) d = Object.entries(o.changes).map(([k, [x, y]]) => `${k}: ${JSON.stringify(x)} → ${JSON.stringify(y)}`).join('; '); else if (o) d = JSON.stringify(o); } catch { /* ignore */ }
    return h('div', {}, h('b', {}, a.action), ` by ${a.actor} (${a.role}) · ${a.prev_state || ''}${a.prev_state !== a.new_state ? ' → ' + (a.new_state || '') : ''} · `, h('span', { class: 'muted' }, fmt(a.ts)), d ? h('div', { class: 'small muted' }, d.slice(0, 400)) : null);
  })));
  root.append(head, h('div', { class: 'split' }, left, h('div', {}, issuesBox, right, actions)), sim, tl);
}
async function saveCase(c, orig, ctl, factorRows) {
  const body = {}, nv = (v) => (v === '' ? null : v);
  for (const f of FIELDS) { const v = ctl[f.k].value; if ((v || '') !== (orig[f.k] || '')) body[f.k] = nv(v); }
  const rm = [...document.querySelectorAll('.factor input:checked')].map((x) => x.dataset.code); if (rm.length) body.remove_factors = rm;
  if (ctl._addCode.value && ctl._addQ.value) body.add_factors = [{ code: ctl._addCode.value, justification: ctl._addQ.value }];
  if (ctl._cf.checked) body.confirm_classification = true; if (ctl._ak.checked) body.acknowledge_flags = true;
  if (!Object.keys(body).length) return toast('Nothing to save');
  try { await api('/cases/' + c.id, { method: 'PATCH', body }); toast('Saved and revalidated', 'ok'); route(); } catch (e) { fail(e); }
}

/* ---------------- dashboard ---------------- */
function chart(title, obj) {
  const e = Object.entries(obj || {}), max = Math.max(1, ...e.map(([, v]) => v));
  return h('div', { class: 'card chart' }, h('h2', {}, title), e.length ? e.map(([k, v]) => h('div', { class: 'r' }, h('span', {}, k.replaceAll('_', ' ')), h('div', { class: 'bar' }, h('i', { style: `width:${100 * v / max}%` })), h('b', {}, v))) : h('div', { class: 'muted small' }, 'No data'));
}
async function viewDashboard(root) {
  let scope = 'approved'; const box = h('div');
  const draw = async () => {
    const [a, m] = await Promise.all([api('/aggregate?scope=' + scope), api('/metrics')]);
    const kpi = (v, l) => h('div', { class: 'kpi' }, h('b', {}, v ?? '-'), h('span', {}, l)), pct = (x) => (x == null ? '-' : Math.round(x * 100) + '%');
    box.replaceChildren(h('div', { class: 'kpis' }, kpi(a.records, scope + ' records'), kpi(m.cases, 'all cases'), kpi(pct(m.approved_without_edits_rate), 'approved without edits'),
      kpi(m.mean_human_field_edits, 'mean field edits / case'), kpi(m.latency_ms_median != null ? m.latency_ms_median + ' ms' : '-', 'median latency'), kpi(m.latency_ms_p95 != null ? m.latency_ms_p95 + ' ms' : '-', 'p95 latency')),
      h('div', { class: 'grid2' }, chart('By event category', a.event_category), chart('By incident type', a.incident_type), chart('By severity', a.severity), chart('Top contributing factors', a.factor),
        chart('By month', Object.fromEntries(Object.entries(a.month).sort())), chart('Case status', a.by_status)));
  };
  root.append(h('div', { class: 'row', style: 'margin-bottom:12px' }, h('h1', { style: 'margin:0' }, 'Dashboard'), h('span', { class: 'sp' }),
    h('select', { style: 'width:auto', onchange: (e) => { scope = e.target.value; draw().catch(fail); } }, h('option', { value: 'approved' }, 'Approved only'), h('option', { value: 'all' }, 'All cases')),
    h('button', { onclick: () => download('/export.csv?scope=' + scope, `incidex_${scope}.csv`).catch(fail) }, 'Export CSV'),
    h('button', { onclick: () => download('/export.parquet?scope=' + scope, `incidex_${scope}.parquet`).catch(fail) }, 'Export Parquet')), box);
  await draw();
}

/* ---------------- admin ---------------- */
async function viewAdmin(root) {
  root.append(h('h1', {}, 'Admin'));
  const jobs = await api('/jobs?limit=10');
  root.append(h('div', { class: 'card' }, h('h2', {}, 'Recent batch jobs'), jobs.length ? h('table', {}, h('thead', {}, h('tr', {}, ['Status', 'Done', 'Skipped', 'Failed', 'Total', 'Updated'].map((x) => h('th', {}, x)))),
    h('tbody', {}, jobs.map((j) => h('tr', {}, h('td', {}, j.status), h('td', {}, j.done), h('td', {}, j.skipped), h('td', {}, j.failed), h('td', {}, j.total), h('td', { class: 'small muted' }, fmt(j.updated_at)))))) : h('div', { class: 'muted small' }, 'No jobs yet.')));
  try {
    const obs = await api('/observability?limit=20');
    root.append(h('div', { class: 'card', style: 'overflow:auto' }, h('h2', {}, 'AI Observability (Ollama / Embedding / YOLO)'),
      obs.items.length ? h('table', {}, h('thead', {}, h('tr', {}, ['Time', 'Case', 'Component', 'Model', 'Prompt', 'Latency', 'Cost', 'Status'].map((x) => h('th', {}, x)))),
        h('tbody', {}, obs.items.map((o) => h('tr', {},
          h('td', { class: 'small muted' }, fmt(o.ts)),
          h('td', { class: 'small' }, (o.case_id || '').slice(0, 8)),
          h('td', {}, h('span', { class: 'chip' }, o.component)),
          h('td', { class: 'small' }, o.model_name),
          h('td', { class: 'small muted' }, o.prompt_version || '-'),
          h('td', { class: 'small' }, o.latency_ms + ' ms'),
          h('td', { class: 'small' }, '$' + Number(o.cost_usd || 0).toFixed(2)),
          h('td', {}, h('span', { class: 'chip' + (o.status === 'error' ? ' bad' : '') }, o.status))))))
        : h('div', { class: 'muted small' }, 'No AI calls logged yet.')));
  } catch { /* ignore */ }
  if (!canApprove()) { root.append(h('div', { class: 'card muted' }, 'Notifications and audit export require the supervisor or admin role (Settings).')); return; }
  const to = h('input', { placeholder: 'recipient email (or server default)' }), out = h('div', { class: 'card' });
  const loadOut = async () => { const n = await api('/notifications?limit=20');
    out.replaceChildren(h('h2', {}, 'Outbox'), n.length ? h('table', {}, h('thead', {}, h('tr', {}, ['Time', 'To', 'Subject', 'Status'].map((x) => h('th', {}, x)))),
      h('tbody', {}, n.map((x) => h('tr', {}, h('td', { class: 'small muted' }, fmt(x.ts)), h('td', {}, x.to_addr), h('td', {}, x.subject), h('td', {}, h('span', { class: 'chip' }, x.status), x.error ? h('div', { class: 'small muted' }, x.error) : null))))) : h('div', { class: 'muted small' }, 'Empty.')); };
  root.append(h('div', { class: 'card' }, h('h2', {}, 'Digest and audit'), h('div', { class: 'row' }, h('div', { class: 'grow' }, to),
    h('button', { onclick: async () => { try { const x = await api('/notifications/digest', { method: 'POST', body: { to: to.value || null } }); toast('Digest: ' + x.status, x.status === 'sent' ? 'ok' : ''); loadOut(); } catch (e) { fail(e); } } }, 'Send review digest'),
    h('button', { onclick: () => download('/audit.csv', 'incidex_audit.csv').catch(fail) }, 'Download audit CSV'))), out);
  await loadOut();
}

/* ---------------- init ---------------- */
window.addEventListener('hashchange', () => { if (S.taxo) route(); });
$('#settingsBtn').addEventListener('click', openSettings);
document.addEventListener('keydown', (e) => { if ((e.ctrlKey || e.metaKey) && e.key === 's') { const b = [...document.querySelectorAll('button.primary')].find((x) => x.textContent === 'Save edits' && !x.disabled); if (b) { e.preventDefault(); b.click(); } } });
boot(); setInterval(refreshHealth, 20000);
