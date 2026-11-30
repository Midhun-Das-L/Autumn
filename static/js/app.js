import { renderMarkdown } from './markdown.js';

/* ======================================================================
   Utilities
   ====================================================================== */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const icon = (id) => `<svg><use href="#i-${id}"/></svg>`;
const store = {
  get: (k, d = null) => { try { return localStorage.getItem(k) ?? d; } catch { return d; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
};

function workspaceId() {
  let id = store.get('autumn.ws');
  if (!id || !/^[A-Za-z0-9_-]{8,64}$/.test(id)) {
    id = (crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2) + Date.now().toString(36)).replace(/-/g, '');
    store.set('autumn.ws', id);
  }
  return id;
}

const state = {
  ws: workspaceId(),
  config: null,
  docs: [],
  convs: [],
  conv: null, // current conversation (null = new chat)
  messages: [],
  pendingScope: [], // doc ids chosen before the first message of a new chat
  pendingFilters: {}, // metadata filters chosen before the first message
  pipeline: null, // technique catalogue from /api/pipeline
  options: (() => { try { return JSON.parse(store.get('autumn.options', '{}')) || {}; } catch { return {}; } })(),
  streaming: null, // { controller, el, text, sources }
  source: null, // { message, n }
  stick: true,
};

async function api(path, { method = 'GET', body, form, raw } = {}) {
  const headers = { 'X-Workspace': state.ws };
  let payload;
  if (form) payload = form;
  else if (body !== undefined) {
    headers['Content-Type'] = 'application/json';
    payload = JSON.stringify(body);
  }
  const res = await fetch(path, { method, headers, body: payload });
  if (raw) return res;
  let data = null;
  try { data = await res.json(); } catch { /* empty */ }
  if (!res.ok) {
    const detail = data?.detail;
    throw new Error(typeof detail === 'string' ? detail : `Request failed (${res.status})`);
  }
  return data;
}

function toast(text, kind = '') {
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = text;
  $('#toasts').appendChild(el);
  setTimeout(() => el.remove(), 3600);
}

function timeAgo(ts) {
  const s = Date.now() / 1000 - ts;
  if (s < 60) return 'just now';
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return `${Math.floor(s / 86400)}d ago`;
}
const fmtSize = (b) => (b < 1024 ? `${b} B` : b < 1048576 ? `${(b / 1024).toFixed(0)} KB` : `${(b / 1048576).toFixed(1)} MB`);
const ext = (name) => (name.split('.').pop() || 'doc').slice(0, 4).toUpperCase();

/* ======================================================================
   Theme, layout & navigation
   ====================================================================== */
function setTheme(t) {
  document.documentElement.dataset.theme = t;
  store.set('autumn.theme', t);
  $('#theme-toggle').innerHTML = icon(t === 'dark' ? 'sun' : 'moon');
  document.querySelector('meta[name=theme-color]').content = t === 'dark' ? '#0b1020' : '#f6f7fb';
}
setTheme(document.documentElement.dataset.theme || 'light');
$('#theme-toggle').onclick = () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');

const app = $('#app');
$('#open-sidebar').onclick = () => app.classList.add('sidebar-open');
$('#close-sidebar').onclick = $('#scrim').onclick = () => app.classList.remove('sidebar-open');

function openDrawer(tab) {
  app.classList.add('drawer-open');
  $('#drawer').setAttribute('aria-hidden', 'false');
  setTab(tab);
}
function closeDrawer() {
  app.classList.remove('drawer-open');
  $('#drawer').setAttribute('aria-hidden', 'true');
}
function setTab(tab) {
  $$('.tab').forEach((t) => t.classList.toggle('active', t.dataset.tab === tab));
  $$('.drawer-body').forEach((p) => (p.hidden = p.dataset.pane !== tab));
  if (tab === 'graph') loadGraph();
}
$$('.tab').forEach((t) => (t.onclick = () => setTab(t.dataset.tab)));
$('#close-drawer').onclick = closeDrawer;
$('#open-library').onclick = () => { app.classList.remove('sidebar-open'); openDrawer('library'); };
$('#scope-pill').onclick = $('#scope-btn').onclick = () => openDrawer('library');

/* ======================================================================
   Documents / library
   ====================================================================== */
const scope = () => (state.conv ? state.conv.doc_ids : state.pendingScope) || [];
const filtersOf = () => (state.conv ? state.conv.filters : state.pendingFilters) || {};

function docMatchesFilters(d, f = filtersOf()) {
  if (f.tags?.length && !f.tags.some((t) => d.tags.includes(t))) return false;
  if (f.types?.length && !f.types.includes(d.filetype)) return false;
  const day = new Date(d.created_at * 1000).toISOString().slice(0, 10);
  if (f.after && day < f.after) return false;
  if (f.before && day > f.before) return false;
  return true;
}

async function setFilters(next) {
  const clean = { tags: next.tags || [], types: next.types || [], after: next.after || null, before: next.before || null };
  if (state.conv) {
    state.conv.filters = clean;
    try { await api(`/api/conversations/${state.conv.id}`, { method: 'PATCH', body: { filters: clean } }); } catch (e) { toast(e.message, 'error'); }
  } else state.pendingFilters = clean;
  renderDocs();
}

function renderFilters() {
  const f = filtersOf();
  const tags = [...new Set(state.docs.flatMap((d) => d.tags))].sort();
  const types = [...new Set(state.docs.map((d) => d.filetype))].sort();
  $('#filter-tags').innerHTML = tags.map((t) => `<button class="chip ${f.tags?.includes(t) ? 'on' : ''}" data-ftag="${esc(t)}">${esc(t)}</button>`).join('') || '<span class="muted small">No tags yet</span>';
  $('#filter-types').innerHTML = types.map((t) => `<button class="chip ${f.types?.includes(t) ? 'on' : ''}" data-ftype="${esc(t)}">.${esc(t)}</button>`).join('');
  $('#filter-after').value = f.after || '';
  $('#filter-before').value = f.before || '';
}
$('#filters').addEventListener('click', (e) => {
  const f = { ...filtersOf() };
  const tag = e.target.closest('[data-ftag]')?.dataset.ftag;
  const type = e.target.closest('[data-ftype]')?.dataset.ftype;
  if (tag) { const s = new Set(f.tags || []); s.has(tag) ? s.delete(tag) : s.add(tag); f.tags = [...s]; setFilters(f); }
  if (type) { const s = new Set(f.types || []); s.has(type) ? s.delete(type) : s.add(type); f.types = [...s]; setFilters(f); }
});
$('#filter-after').onchange = (e) => setFilters({ ...filtersOf(), after: e.target.value });
$('#filter-before').onchange = (e) => setFilters({ ...filtersOf(), before: e.target.value });
$('#clear-filters').onclick = () => setFilters({});

async function loadDocs() {
  state.docs = await api('/api/documents');
  const valid = new Set(state.docs.map((d) => d.id));
  if (state.conv) state.conv.doc_ids = state.conv.doc_ids.filter((id) => valid.has(id));
  state.pendingScope = state.pendingScope.filter((id) => valid.has(id));
  renderDocs();
}

function renderDocs() {
  const sel = new Set(scope());
  const all = sel.size === 0;
  $('#lib-count').textContent = state.docs.length;
  $('#doc-list').innerHTML = state.docs.length
    ? state.docs
        .map(
          (d, i) => `<li class="doc ${docMatchesFilters(d) ? '' : 'filtered-out'}" style="animation-delay:${i * 25}ms" title="${docMatchesFilters(d) ? '' : 'Excluded by the metadata filters'}">
        <input type="checkbox" data-doc="${d.id}" ${all || sel.has(d.id) ? 'checked' : ''} aria-label="Search ${esc(d.title)}">
        <span class="doc-icon">${esc(ext(d.filename))}</span>
        <div class="doc-info"><div class="doc-title" title="${esc(d.title)}">${esc(d.title)}</div>
        <div class="doc-meta">${d.public ? '<span class="badge">sample</span>' : ''}${d.pages > 1 ? `${d.pages} pages · ` : ''}${d.parents} sections · ${d.chunks} chunks · ${fmtSize(d.size)}</div>
        <div class="doc-tags">${d.tags.map((t) => `<span class="doc-tag">${esc(t)}</span>`).join('')}${d.public ? '' : `<button class="doc-tag add" data-addtag="${d.id}">+ tag</button>`}</div></div>
        ${d.public ? '<span></span>' : `<button class="del" data-del="${d.id}" title="Delete document" aria-label="Delete ${esc(d.title)}">${icon('trash')}</button>`}
      </li>`
        )
        .join('')
    : '<li class="muted">No documents yet — upload one above.</li>';

  renderFilters();
  const f = filtersOf();
  const nFilters = (f.tags?.length || 0) + (f.types?.length || 0) + (f.after ? 1 : 0) + (f.before ? 1 : 0);
  const label = nFilters ? `${all ? 'All documents' : `${sel.size} documents`} · ${nFilters} filter${nFilters > 1 ? 's' : ''}` : all ? 'All documents' : sel.size === 1 ? state.docs.find((d) => sel.has(d.id))?.title || '1 document' : `${sel.size} documents`;
  $('#scope-label').textContent = label;
  $('#scope-btn-label').textContent = all ? 'All docs' : `${sel.size} doc${sel.size === 1 ? '' : 's'}`;
  $('#select-all').textContent = all ? 'Searching all' : 'Select all';

  $('#composer-chips').innerHTML = all
    ? ''
    : state.docs
        .filter((d) => sel.has(d.id))
        .map((d) => `<span class="doc-chip">${icon('file')}<span>${esc(d.title)}</span></span>`)
        .join('');
  renderLibSummary();
}

async function setScope(ids) {
  const allIds = state.docs.map((d) => d.id);
  const normalized = ids.length === allIds.length ? [] : ids;
  if (state.conv) {
    state.conv.doc_ids = normalized;
    renderDocs();
    try { await api(`/api/conversations/${state.conv.id}`, { method: 'PATCH', body: { doc_ids: normalized } }); } catch (e) { toast(e.message, 'error'); }
  } else {
    state.pendingScope = normalized;
    renderDocs();
    loadSuggestions();
  }
}

$('#doc-list').addEventListener('change', (e) => {
  const box = e.target.closest('[data-doc]');
  if (!box) return;
  const checked = $$('[data-doc]').filter((b) => b.checked).map((b) => Number(b.dataset.doc));
  if (!checked.length) {
    box.checked = true;
    return toast('Keep at least one document selected');
  }
  setScope(checked);
});
$('#select-all').onclick = () => setScope([]);
$('#doc-list').addEventListener('click', async (e) => {
  const add = e.target.closest('[data-addtag]');
  if (add) {
    const doc = state.docs.find((d) => d.id === Number(add.dataset.addtag));
    const t = prompt(`Tags for “${doc.title}” (comma separated)`, doc.tags.join(', '));
    if (t === null) return;
    try { await api(`/api/documents/${doc.id}`, { method: 'PATCH', body: { tags: t.split(',') } }); await loadDocs(); } catch (err) { toast(err.message, 'error'); }
    return;
  }
  const b = e.target.closest('[data-del]');
  if (!b) return;
  const doc = state.docs.find((d) => d.id === Number(b.dataset.del));
  if (!doc || !confirm(`Delete “${doc.title}” from your library?`)) return;
  try {
    await api(`/api/documents/${doc.id}`, { method: 'DELETE' });
    toast('Document deleted');
    await loadDocs();
    loadSuggestions();
  } catch (err) { toast(err.message, 'error'); }
});

async function uploadFiles(fileList) {
  const files = [...fileList];
  if (!files.length) return;
  openDrawer('library');
  const maxMb = state.config?.max_upload_mb || 10;
  const rows = files.map((f) => {
    const row = document.createElement('div');
    row.className = 'upload-row';
    row.innerHTML = `${icon('file')}<span class="name">${esc(f.name)}</span><span class="bar"><i></i></span>`;
    $('#uploads').prepend(row);
    return row;
  });
  const valid = files.filter((f, i) => {
    if (f.size > maxMb * 1048576) {
      rows[i].className = 'upload-row err';
      rows[i].querySelector('.bar').outerHTML = `<span class="state">Over ${maxMb} MB</span>`;
      return false;
    }
    return true;
  });
  if (!valid.length) return;
  const form = new FormData();
  valid.forEach((f) => form.append('files', f));
  if ($('#upload-tags').value.trim()) form.append('tags', $('#upload-tags').value.trim());
  try {
    const res = await api('/api/documents', { method: 'POST', form });
    const byName = new Map(res.documents.map((d) => [d.filename, d]));
    const errs = new Map(res.errors.map((e) => [e.filename, e.error]));
    files.forEach((f, i) => {
      const row = rows[i];
      if (row.classList.contains('err')) return;
      const d = byName.get(f.name);
      row.className = `upload-row ${d ? 'ok' : 'err'}`;
      row.querySelector('.bar').outerHTML = d
        ? `<span class="state">${icon('check')}</span>`
        : `<span class="state" title="${esc(errs.get(f.name) || 'Failed')}">Failed</span>`;
      if (!d && errs.get(f.name)) toast(`${f.name}: ${errs.get(f.name)}`, 'error');
      setTimeout(() => row.remove(), d ? 2500 : 6000);
    });
    if (res.documents.length) {
      toast(`Added ${res.documents.length} document${res.documents.length > 1 ? 's' : ''} to your library 🍂`);
      const before = scope();
      await loadDocs();
      if (before.length) await setScope([...before, ...res.documents.map((d) => d.id)]);
      loadSuggestions();
    }
  } catch (err) {
    rows.forEach((r) => { r.className = 'upload-row err'; r.querySelector('.bar')?.remove(); });
    toast(err.message, 'error');
  }
}
$('#file-input').onchange = (e) => { uploadFiles(e.target.files); e.target.value = ''; };
$('#attach').onclick = () => $('#file-input').click();

// drag & drop anywhere
let dragDepth = 0;
const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes('Files');
window.addEventListener('dragenter', (e) => { if (!hasFiles(e)) return; dragDepth++; $('#drop-overlay').classList.add('show'); });
window.addEventListener('dragleave', () => { if (--dragDepth <= 0) { dragDepth = 0; $('#drop-overlay').classList.remove('show'); } });
window.addEventListener('dragover', (e) => { if (hasFiles(e)) e.preventDefault(); });
window.addEventListener('drop', (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = 0;
  $('#drop-overlay').classList.remove('show');
  uploadFiles(e.dataTransfer.files);
});

/* ======================================================================
   Conversations sidebar
   ====================================================================== */
async function loadConvs() {
  state.convs = await api('/api/conversations');
  renderConvs();
}

function renderConvs() {
  const q = $('#chat-search').value.trim().toLowerCase();
  const list = state.convs.filter((c) => !q || c.title.toLowerCase().includes(q) || (c.preview || '').toLowerCase().includes(q));
  if (!list.length) {
    $('#conv-list').innerHTML = `<div class="conv-empty">${q ? 'No chats match your search.' : 'Your conversations will appear here.'}</div>`;
    return;
  }
  const now = new Date();
  const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime() / 1000;
  const group = (c) => (c.pinned ? 'Pinned' : c.updated_at >= startToday ? 'Today' : c.updated_at >= startToday - 86400 ? 'Yesterday' : c.updated_at >= startToday - 6 * 86400 ? 'Previous 7 days' : 'Older');
  let html = '';
  let last = '';
  for (const c of list) {
    const g = group(c);
    if (g !== last) { html += `<div class="conv-group">${g}</div>`; last = g; }
    html += `<div class="conv ${state.conv?.id === c.id ? 'active' : ''}" data-id="${c.id}" title="${esc(c.title)}">
      ${c.pinned ? `<svg class="pin-mark"><use href="#i-pin"/></svg>` : ''}
      <span class="conv-title">${esc(c.title)}</span>
      <span class="conv-actions">
        <button data-act="pin" title="${c.pinned ? 'Unpin' : 'Pin'}" aria-label="Pin">${icon('pin')}</button>
        <button data-act="rename" title="Rename" aria-label="Rename">${icon('edit')}</button>
        <button data-act="delete" title="Delete" aria-label="Delete">${icon('trash')}</button>
      </span></div>`;
  }
  $('#conv-list').innerHTML = html;
}
$('#chat-search').addEventListener('input', renderConvs);

$('#conv-list').addEventListener('click', async (e) => {
  const row = e.target.closest('.conv');
  if (!row) return;
  const id = row.dataset.id;
  const act = e.target.closest('[data-act]')?.dataset.act;
  const conv = state.convs.find((c) => c.id === id);
  if (act === 'pin') {
    await api(`/api/conversations/${id}`, { method: 'PATCH', body: { pinned: !conv.pinned } });
    return loadConvs();
  }
  if (act === 'rename') return startRename(row, conv);
  if (act === 'delete') {
    if (!confirm(`Delete “${conv.title}”?`)) return;
    await api(`/api/conversations/${id}`, { method: 'DELETE' });
    if (state.conv?.id === id) newChat();
    toast('Chat deleted');
    return loadConvs();
  }
  app.classList.remove('sidebar-open');
  openConversation(id);
});

function startRename(row, conv) {
  const span = row.querySelector('.conv-title');
  span.innerHTML = `<input value="${esc(conv.title)}" maxlength="120">`;
  const input = span.querySelector('input');
  input.focus();
  input.select();
  const done = async (save) => {
    input.onblur = null;
    const title = input.value.trim();
    if (save && title && title !== conv.title) await renameConv(conv.id, title);
    else renderConvs();
  };
  input.onkeydown = (e) => { if (e.key === 'Enter') done(true); if (e.key === 'Escape') done(false); e.stopPropagation(); };
  input.onblur = () => done(true);
  input.onclick = (e) => e.stopPropagation();
}

async function renameConv(id, title) {
  try {
    const c = await api(`/api/conversations/${id}`, { method: 'PATCH', body: { title } });
    if (state.conv?.id === id) { state.conv.title = c.title; $('#chat-title').textContent = c.title; }
    await loadConvs();
  } catch (e) { toast(e.message, 'error'); }
}

// rename from the top bar
const titleEl = $('#chat-title');
titleEl.onclick = () => {
  if (!state.conv) return;
  titleEl.contentEditable = 'true';
  titleEl.focus();
  document.getSelection().selectAllChildren(titleEl);
};
titleEl.onkeydown = (e) => {
  if (e.key === 'Enter') { e.preventDefault(); titleEl.blur(); }
  if (e.key === 'Escape') { titleEl.textContent = state.conv?.title || 'New chat'; titleEl.blur(); }
};
titleEl.onblur = () => {
  if (titleEl.contentEditable !== 'true') return;
  titleEl.contentEditable = 'false';
  const t = titleEl.textContent.trim();
  if (state.conv && t && t !== state.conv.title) renameConv(state.conv.id, t);
  else titleEl.textContent = state.conv?.title || 'New chat';
};

$('#clear-chats').onclick = async () => {
  if (!state.convs.length) return toast('No chats to delete');
  if (!confirm('Delete all of your chats? This cannot be undone.')) return;
  await api('/api/conversations', { method: 'DELETE' });
  newChat();
  await loadConvs();
  toast('All chats deleted');
};

$('#export-chat').onclick = async () => {
  if (!state.conv || !state.messages.length) return toast('Start a conversation first');
  const res = await api(`/api/conversations/${state.conv.id}/export`, { raw: true });
  const blob = await res.blob();
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = (res.headers.get('Content-Disposition') || '').match(/filename="(.+)"/)?.[1] || 'autumn-chat.md';
  a.click();
  URL.revokeObjectURL(a.href);
};

/* ======================================================================
   Chat view
   ====================================================================== */
function greeting() {
  const h = new Date().getHours();
  const part = h < 5 ? 'Still up' : h < 12 ? 'Good morning' : h < 17 ? 'Good afternoon' : 'Good evening';
  return `${part}, <em>curious mind</em>`;
}

function showWelcome(show) {
  $('#welcome').hidden = !show;
  $('#thread').style.visibility = show ? 'hidden' : 'visible';
  if (show) { $('#greeting').innerHTML = greeting(); leaves.start(); } else leaves.stop();
}

function renderLibSummary() {
  const sel = new Set(scope());
  const docs = sel.size ? state.docs.filter((d) => sel.has(d.id)) : state.docs;
  $('#lib-summary').innerHTML = docs.length
    ? `<span>Searching</span>${docs.slice(0, 3).map((d) => `<span class="doc-chip">${icon('file')}<span>${esc(d.title)}</span></span>`).join('')}${docs.length > 3 ? `<span>+${docs.length - 3} more</span>` : ''}`
    : '';
}

async function loadSuggestions() {
  if (state.conv) return;
  try {
    const ids = scope().join(',');
    const { suggestions } = await api(`/api/suggestions${ids ? `?doc_ids=${ids}` : ''}`);
    $('#suggestions').innerHTML = suggestions
      .map((s) => `<button class="suggestion" data-q="${esc(s)}">${icon('leaf')}<span>${esc(s)}</span></button>`)
      .join('');
  } catch { /* non-critical */ }
}
$('#suggestions').addEventListener('click', (e) => {
  const b = e.target.closest('[data-q]');
  if (b) send(b.dataset.q);
});

function newChat() {
  stopStreaming();
  state.conv = null;
  state.messages = [];
  state.source = null;
  state.pendingFilters = {};
  $('#thread-inner').innerHTML = '';
  $('#chat-title').textContent = 'New chat';
  history.replaceState(null, '', '/');
  showWelcome(true);
  renderDocs();
  renderConvs();
  loadSuggestions();
  $('#input').focus();
}
$('#new-chat').onclick = () => { app.classList.remove('sidebar-open'); newChat(); };

async function openConversation(id) {
  stopStreaming();
  try {
    const data = await api(`/api/conversations/${id}`);
    const { messages, ...conv } = data;
    state.conv = conv;
    state.messages = messages;
    $('#chat-title').textContent = conv.title;
    history.replaceState(null, '', `#/c/${conv.id}`);
    showWelcome(messages.length === 0);
    renderThread();
    renderDocs();
    renderConvs();
    scrollToBottom(true);
  } catch (e) {
    toast(e.message, 'error');
    newChat();
  }
}

function citeButton(msgKey) {
  return (n) => `<button class="cite-chip" data-cite="${n}" data-msg="${msgKey}" title="Show source ${n}">${n}</button>`;
}

function messageHTML(m, i) {
  if (m.role === 'user') {
    return `<div class="msg user" data-index="${i}"><div class="bubble">${esc(m.content)}</div></div>`;
  }
  return `<div class="msg assistant" data-index="${i}">
    <div class="avatar">${icon('leaf')}</div>
    <div class="answer">
      <div class="status" hidden></div>
      <div class="md">${renderMarkdown(m.content || '', { cite: citeButton(i) })}</div>
      ${m.meta?.stopped ? '<div class="stopped-note">Stopped early</div>' : ''}
      ${m.meta?.error ? `<div class="error-note">${esc(m.meta.error)}</div>` : ''}
      ${sourcesHTML(m, i)}
      ${inspectorHTML(m)}
      ${actionsHTML(m, i)}
    </div></div>`;
}

function sourcesHTML(m, i) {
  const src = m.sources || [];
  if (!src.length) return '';
  const cited = src.filter((s) => s.cited);
  const shown = cited.length ? cited : src.slice(0, 3);
  const rest = src.length - shown.length;
  const card = (s) => `<button class="source-card ${s.cited || !cited.length ? '' : 'dim'}" data-cite="${s.n}" data-msg="${i}">
      <span class="source-top"><span class="cite-chip static">${s.n}</span><span class="source-title">${esc(s.doc_title)}</span></span>
      <span class="source-meta">${s.section ? esc(s.section) : ''}${s.page > 1 ? `${s.section ? ' · ' : ''}page ${s.page}` : ''}</span>
      <span class="source-snippet">${esc(s.snippet)}</span></button>`;
  return `<div class="sources"><div class="sources-head">${icon('books')}<span>${cited.length ? 'Sources' : 'Related passages'}</span>
      ${rest > 0 ? `<button data-more="${i}">+${rest} more searched</button>` : ''}</div>
      <div class="source-cards">${shown.map(card).join('')}</div></div>`;
}

const STEP_NUM = { filter: '05', rewrite: '06', decompose: '07', hyde: '08', agent: '13', plan: '13', retrieve: '04', rerank: '09', small_to_big: '10', compress: '11' };

function groundBadge(ev) {
  const f = ev?.faithfulness;
  if (!f || f.score == null) return '';
  const pct = Math.round(f.score * 100);
  const cls = pct >= 85 ? 'good' : pct >= 60 ? 'mid' : 'low';
  return `<span class="ground ${cls}" title="Faithfulness: ${f.supported} of ${f.total} claims supported by the cited passages (${f.method})">${icon('shield')}${pct}% grounded</span>`;
}

function inspectorHTML(m) {
  const steps = m.meta?.steps || [];
  const ev = m.meta?.eval || {};
  if (!steps.length && !ev.faithfulness) return '';
  const total = steps.reduce((a, s) => a + (s.ms || 0), 0);
  const claims = ev.faithfulness?.claims || [];
  return `<details class="inspector">
    <summary>${icon('flow')}<span>How this answer was made · ${steps.length} step${steps.length === 1 ? '' : 's'}${total ? ` · ${total.toFixed(0)} ms retrieval` : ''}</span><svg class="chev"><use href="#i-chev"/></svg></summary>
    <ol class="steps">${steps.map((s) => `<li><span class="step-num">${STEP_NUM[s.id] || '··'}</span><div class="step-body"><b>${esc(s.label)}</b><span>${esc(s.detail)}</span></div><span class="step-ms">${s.ms ? `${s.ms} ms` : ''}</span></li>`).join('')}
      ${claims.length ? `<li><span class="step-num">14</span><div class="step-body"><b>Faithfulness</b><span>${ev.faithfulness.supported}/${ev.faithfulness.total} claims supported · ${esc(ev.faithfulness.method)}</span></div><span class="step-ms">${ev.ms ?? ''} ms</span></li>
      <li><span class="step-num">15</span><div class="step-body"><b>Context precision</b><span>${ev.cited} of ${ev.retrieved} passages cited (${Math.round((ev.context_precision || 0) * 100)}%)</span></div><span></span></li>` : ''}
    </ol>
    ${claims.length ? `<ul class="claims">${claims.map((c) => `<li><span class="${c.supported ? 'ok' : 'bad'}">${c.supported ? '✓' : '✗'}</span><span>${esc(c.text)}</span><span class="sup">${c.support != null ? Math.round(c.support * 100) + '%' : ''}</span></li>`).join('')}</ul>` : ''}
    <div class="inspector-foot">${Object.entries(m.meta?.options || {}).filter(([, v]) => !v).map(([k]) => `<span class="pill">${esc(k.replace('_', '-'))} off</span>`).join('')}<span class="pill">${esc(m.meta?.embedder || '')}</span><span class="pill">${esc(m.meta?.engine || '')}</span></div>
  </details>`;
}

function actionsHTML(m, i) {
  if (!m.id) return '';
  const isLast = i === state.messages.length - 1;
  const secs = m.meta?.ms ? `${(m.meta.ms / 1000).toFixed(1)}s` : '';
  return `<div class="actions">
    <button class="act" data-action="copy" data-i="${i}" title="Copy">${icon('copy')}</button>
    ${isLast ? `<button class="act" data-action="retry" title="Regenerate">${icon('retry')}</button>` : ''}
    <button class="act ${m.feedback === 1 ? 'on' : ''}" data-action="up" data-i="${i}" title="Good answer">${icon('up')}</button>
    <button class="act ${m.feedback === -1 ? 'on' : ''}" data-action="down" data-i="${i}" title="Needs work">${icon('down')}</button>
    ${groundBadge(m.meta?.eval)}
    <span class="meta">${secs}</span></div>`;
}

function renderThread() {
  const inner = $('#thread-inner');
  inner.innerHTML = state.messages.map(messageHTML).join('');
  const lastA = [...inner.querySelectorAll('.msg.assistant')].pop();
  lastA?.classList.add('last');
}

// event delegation for citations, source cards and actions
$('#thread-inner').addEventListener('click', async (e) => {
  const cite = e.target.closest('[data-cite]');
  if (cite) {
    const key = cite.dataset.msg;
    const msg = key === 'live' ? { sources: state.streaming?.sources || [] } : state.messages[Number(key)];
    return showSource(msg, Number(cite.dataset.cite));
  }
  const more = e.target.closest('[data-more]');
  if (more) return showSource(state.messages[Number(more.dataset.more)], 1);
  const copyCode = e.target.closest('.copy-code');
  if (copyCode) {
    await navigator.clipboard?.writeText(copyCode.closest('.code-block').querySelector('code').innerText);
    copyCode.textContent = 'Copied';
    return setTimeout(() => (copyCode.textContent = 'Copy'), 1400);
  }
  const act = e.target.closest('[data-action]');
  if (!act) return;
  const m = state.messages[Number(act.dataset.i)];
  switch (act.dataset.action) {
    case 'copy':
      try {
        await navigator.clipboard.writeText(m.content);
        act.innerHTML = icon('check');
        setTimeout(() => (act.innerHTML = icon('copy')), 1400);
      } catch { toast('Copy failed'); }
      break;
    case 'retry':
      regenerate();
      break;
    case 'up':
    case 'down': {
      const value = act.dataset.action === 'up' ? 1 : -1;
      const next = m.feedback === value ? 0 : value;
      m.feedback = next;
      act.parentElement.querySelectorAll('[data-action=up],[data-action=down]').forEach((b) => b.classList.remove('on'));
      if (next) act.classList.add('on');
      api(`/api/messages/${m.id}/feedback`, { method: 'POST', body: { value: next } }).catch(() => {});
      if (next) toast(next > 0 ? 'Thanks for the feedback! 🍂' : 'Thanks — that helps Autumn improve');
      break;
    }
  }
});

/* ======================================================================
   Source panel
   ====================================================================== */
async function showSource(message, n) {
  const sources = message?.sources || [];
  const s = sources.find((x) => x.n === n);
  if (!s) return;
  state.source = { message, n };
  openDrawer('source');
  const view = $('#source-view');
  view.innerHTML = `
    <div class="source-nav">${sources.map((x) => `<button class="${x.n === n ? 'active' : ''} ${x.cited ? 'cited' : ''}" data-nav="${x.n}" title="${esc(x.doc_title)}">${x.n}</button>`).join('')}</div>
    <div class="source-doc"><span class="doc-icon">${esc(ext(state.docs.find((d) => d.id === s.doc_id)?.filename || 'md'))}</span>
      <div><h3>${esc(s.doc_title)}</h3><p>${s.section ? esc(s.section) : 'Passage'}${s.page > 1 ? ` · page ${s.page}` : ''}</p></div></div>
    <div class="section-label">Parent section · matched chunk highlighted</div>
    <div class="passage"><div class="skeleton"></div><div class="skeleton" style="width:85%"></div><div class="skeleton" style="width:70%"></div></div>
    <div class="source-foot"><span>${s.cited ? 'Cited in this answer' : 'Retrieved, not cited'}</span><span>score ${s.score}</span></div>
    ${Object.keys(s.retrievers || {}).length ? `<div class="section-label">Found by (rank per retriever)</div><div class="retr-chips">${Object.entries(s.retrievers).map(([k, v]) => `<span class="retr">${esc(k)} #${v}</span>`).join('')}</div>` : ''}
    ${s.features ? `<div class="section-label">Reranker signals</div><div class="features">${Object.entries(s.features).map(([k, v]) => `<span>${esc(k.replace('_', ' '))}</span><span class="bar"><i style="width:${Math.min(100, Math.round(v * 100))}%"></i></span><span>${Number(v).toFixed(2)}</span>`).join('')}</div>` : ''}`;
  view.querySelectorAll('[data-nav]').forEach((b) => (b.onclick = () => showSource(message, Number(b.dataset.nav))));
  try {
    const chunk = await api(`/api/chunks/${s.chunk_id}`);
    if (state.source?.n !== n) return;
    // small-to-big: show the whole parent section and highlight the child chunk(s) that matched
    let html = esc(chunk.parent_text || chunk.text)
      .replace(/^#{1,6}\s+(.+)$/gm, '<strong>$1</strong>')
      .replace(/\*\*([^*]+)\*\*/g, '$1');
    const child = esc(chunk.text).replace(/\*\*([^*]+)\*\*/g, '$1');
    const at = html.indexOf(child.slice(0, 80));
    if (at >= 0) {
      const end = Math.min(html.length, at + child.length);
      html = html.slice(0, at) + '<span class="matched">' + html.slice(at, end) + '</span>' + html.slice(end);
    }
    const terms = (s.terms || []).filter((t) => t.length > 2).sort((a, b) => b.length - a.length);
    if (terms.length) {
      const re = new RegExp(`\\b(${terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')})\\b`, 'gi');
      html = html.replace(re, '<mark>$1</mark>');
    }
    view.querySelector('.passage').innerHTML = html;
    view.querySelector('.source-foot span').textContent = `Passage ${chunk.idx + 1} of ${chunk.total} · ${s.cited ? 'cited in this answer' : 'retrieved, not cited'}`;
  } catch {
    view.querySelector('.passage').textContent = s.snippet;
  }
}

/* ======================================================================
   Sending & streaming
   ====================================================================== */
const input = $('#input');
const sendBtn = $('#send');

function autosize() {
  input.style.height = 'auto';
  input.style.height = Math.min(input.scrollHeight, 220) + 'px';
  const len = input.value.length;
  $('#char-count').textContent = len > 3000 ? `${len}/4000` : '';
  if (!state.streaming) sendBtn.disabled = !input.value.trim();
}
input.addEventListener('input', autosize);
input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!state.streaming) send();
  }
});
$('#composer').onsubmit = (e) => {
  e.preventDefault();
  if (state.streaming) stopStreaming();
  else send();
};

function setStreamingUI(on) {
  sendBtn.classList.toggle('stop', on);
  sendBtn.innerHTML = icon(on ? 'stop' : 'send');
  sendBtn.setAttribute('aria-label', on ? 'Stop generating' : 'Send message');
  sendBtn.disabled = on ? false : !input.value.trim();
}

const thread = $('#thread');
thread.addEventListener('scroll', () => {
  state.stick = thread.scrollHeight - thread.scrollTop - thread.clientHeight < 120;
  $('.main').classList.toggle('scrolled', thread.scrollTop > 8);
});
function scrollToBottom(force = false) {
  if (force || state.stick) thread.scrollTop = thread.scrollHeight;
}

async function send(text) {
  const content = (text ?? input.value).trim();
  if (!content || state.streaming) return;
  input.value = '';
  autosize();
  try {
    if (!state.conv) {
      const conv = await api('/api/conversations', { method: 'POST', body: { doc_ids: state.pendingScope, filters: { tags: [], types: [], ...state.pendingFilters } } });
      state.conv = conv;
      state.messages = [];
      history.replaceState(null, '', `#/c/${conv.id}`);
    }
  } catch (e) {
    input.value = content;
    autosize();
    return toast(e.message, 'error');
  }
  showWelcome(false);
  state.messages.push({ role: 'user', content });
  $('#thread-inner').insertAdjacentHTML('beforeend', messageHTML(state.messages.at(-1), state.messages.length - 1));
  scrollToBottom(true);
  await stream(`/api/conversations/${state.conv.id}/messages`, { content, options: state.options });
}

async function regenerate() {
  if (state.streaming || !state.conv) return;
  // drop trailing assistant message locally
  while (state.messages.length && state.messages.at(-1).role === 'assistant') state.messages.pop();
  renderThread();
  await stream(`/api/conversations/${state.conv.id}/regenerate`, { options: state.options });
}

function stopStreaming() {
  if (state.streaming) state.streaming.controller.abort();
}

async function stream(url, body) {
  $$('#thread-inner .msg.last').forEach((m) => m.classList.remove('last'));
  $('#thread-inner').insertAdjacentHTML(
    'beforeend',
    `<div class="msg assistant last" data-live="1"><div class="avatar thinking">${icon('leaf')}</div><div class="answer">
      <div class="live-steps"><div class="live-step pending"><i class="dot"></i><span class="shimmer">Planning the search…</span></div></div><div class="md"></div></div></div>`
  );
  const el = $('#thread-inner .msg[data-live]');
  const controller = new AbortController();
  const s = (state.streaming = { controller, el, text: '', sources: [], final: null, error: null, steps: [] });
  setStreamingUI(true);
  scrollToBottom(true);

  let raf = 0;
  const paint = () => {
    raf = 0;
    el.querySelector('.md').innerHTML = renderMarkdown(s.text, { cite: citeButton('live'), streaming: true }) + '<span class="caret"></span>';
    // place caret inline at the end of the last block
    const md = el.querySelector('.md');
    const caret = md.querySelector('.caret');
    const lastBlock = md.lastElementChild?.previousElementSibling;
    if (lastBlock && /^(P|LI|UL|OL|BLOCKQUOTE|H\d)$/.test(lastBlock.tagName)) {
      let target = lastBlock;
      while (target.lastElementChild && /^(UL|OL|LI|P)$/.test(target.lastElementChild.tagName)) target = target.lastElementChild;
      target.appendChild(caret);
    }
    scrollToBottom();
  };

  try {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'X-Workspace': state.ws, 'Content-Type': 'application/json' },
      body: body ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
    if (!res.ok) {
      let msg = `Request failed (${res.status})`;
      try { msg = (await res.json()).detail || msg; } catch { /* ignore */ }
      throw new Error(msg);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const block = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        let event = 'message';
        let data = '';
        for (const line of block.split('\n')) {
          if (line.startsWith('event:')) event = line.slice(6).trim();
          else if (line.startsWith('data:')) data += line.slice(5).trim();
        }
        if (!data) continue;
        const payload = JSON.parse(data);
        if (event === 'step') {
          s.steps.push(payload);
          const box = el.querySelector('.live-steps');
          box.querySelector('.pending')?.remove();
          box.insertAdjacentHTML('beforeend', `<div class="live-step"><i class="dot"></i><b>${esc(payload.label)}</b><span>${esc(payload.detail)}</span></div>`);
          box.insertAdjacentHTML('beforeend', `<div class="live-step pending"><i class="dot"></i><span class="shimmer">Working…</span></div>`);
          scrollToBottom();
        } else if (event === 'sources') {
          s.sources = payload.sources;
          const box = el.querySelector('.live-steps');
          box.querySelector('.pending')?.remove();
          const docs = new Set(payload.sources.map((x) => x.doc_id)).size;
          box.insertAdjacentHTML('beforeend', `<div class="live-step pending"><i class="dot"></i><span class="shimmer">${payload.sources.length
            ? `Writing from ${payload.sources.length} passage${payload.sources.length > 1 ? 's' : ''} in ${docs} document${docs > 1 ? 's' : ''}…`
            : 'Writing…'}</span></div>`);
        } else if (event === 'eval') {
          s.eval = payload;
        } else if (event === 'token') {
          if (!s.text) el.querySelector('.live-steps .pending')?.remove(); // keep the finished steps visible while writing
          s.text += payload.t;
          if (!raf) raf = requestAnimationFrame(paint);
        } else if (event === 'error') {
          s.error = payload.message;
        } else if (event === 'done') {
          s.final = payload;
        }
      }
    }
  } catch (err) {
    if (err.name !== 'AbortError') s.error = err.message;
  } finally {
    cancelAnimationFrame(raf);
    state.streaming = null;
    setStreamingUI(false);
    await finishStream(s);
  }
}

async function finishStream(s) {
  if (s.final) {
    state.messages.push(s.final.message);
    state.conv = { ...state.conv, ...s.final.conversation };
    $('#chat-title').textContent = state.conv.title;
  } else {
    // aborted or failed before the server confirmed — reload the authoritative copy
    if (state.conv) {
      await new Promise((r) => setTimeout(r, 250));
      try {
        const data = await api(`/api/conversations/${state.conv.id}`);
        state.messages = data.messages;
      } catch { /* ignore */ }
    }
    if (s.error) toast(s.error, 'error');
  }
  renderThread();
  if (s.error && s.final === null && state.messages.at(-1)?.role === 'user') {
    $('#thread-inner').insertAdjacentHTML('beforeend', `<div class="msg assistant"><div class="avatar">${icon('leaf')}</div><div class="answer"><div class="error-note">${esc(s.error)}</div></div></div>`);
  }
  scrollToBottom();
  loadConvs();
}

/* ======================================================================
   Keyboard shortcuts
   ====================================================================== */
document.addEventListener('keydown', (e) => {
  const mod = e.ctrlKey || e.metaKey;
  if (mod && e.key.toLowerCase() === 'k') { e.preventDefault(); newChat(); }
  else if (mod && e.key === '/') { e.preventDefault(); input.focus(); }
  else if (e.key === 'Escape') {
    if (state.streaming) stopStreaming();
    else if (app.classList.contains('drawer-open')) closeDrawer();
    else app.classList.remove('sidebar-open');
  }
});

/* ======================================================================
   Falling leaves (welcome screen)
   ====================================================================== */
const leaves = (() => {
  const canvas = $('#leaves');
  const ctx = canvas.getContext('2d');
  const colors = ['#ff6b4a', '#f59e0b', '#4f46e5', '#0ea5e9', '#ec4899', '#10b981', '#8b5cf6'];
  let items = [];
  let running = false;
  let w = 0, h = 0, dpr = 1;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  function resize() {
    dpr = Math.min(2, devicePixelRatio || 1);
    w = canvas.clientWidth; h = canvas.clientHeight;
    canvas.width = w * dpr; canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  function spawn(initial) {
    return { x: Math.random() * w, y: initial ? Math.random() * h : -20, s: 7 + Math.random() * 9, r: Math.random() * 6.28, vr: (Math.random() - 0.5) * 0.03,
      vy: 0.25 + Math.random() * 0.45, sway: Math.random() * 6.28, c: colors[Math.floor(Math.random() * colors.length)], a: 0.25 + Math.random() * 0.35 };
  }
  function leaf(p) {
    ctx.save();
    ctx.translate(p.x, p.y); ctx.rotate(p.r); ctx.globalAlpha = p.a; ctx.fillStyle = p.c;
    ctx.beginPath(); ctx.moveTo(0, -p.s);
    ctx.quadraticCurveTo(p.s * 0.9, -p.s * 0.2, 0, p.s);
    ctx.quadraticCurveTo(-p.s * 0.9, -p.s * 0.2, 0, -p.s);
    ctx.fill();
    ctx.globalAlpha = p.a * 0.6; ctx.strokeStyle = '#fff'; ctx.lineWidth = 0.8;
    ctx.beginPath(); ctx.moveTo(0, -p.s * 0.8); ctx.lineTo(0, p.s * 0.9); ctx.stroke();
    ctx.restore();
  }
  function frame() {
    if (!running) return;
    ctx.clearRect(0, 0, w, h);
    for (const p of items) {
      p.sway += 0.012; p.y += p.vy; p.x += Math.sin(p.sway) * 0.5; p.r += p.vr;
      if (p.y > h + 20) Object.assign(p, spawn(false));
      leaf(p);
    }
    requestAnimationFrame(frame);
  }
  addEventListener('resize', () => running && resize());
  return {
    start() {
      if (running) return;
      resize();
      items = Array.from({ length: Math.round(Math.min(26, w / 45)) }, () => spawn(true));
      if (reduced) { items.forEach(leaf); return; }
      running = true;
      frame();
    },
    stop() { running = false; },
  };
})();

/* ======================================================================
   Techniques popover (per-request pipeline options)
   ====================================================================== */
const GROUP_COLORS = { 'Ingestion & indexing': '#0ea5e9', 'Query understanding': '#8b5cf6', 'Evidence selection': '#f59e0b', 'Advanced reasoning': '#ec4899', 'Quality assurance': '#10b981' };

function effectiveOptions() {
  return { ...(state.pipeline?.defaults || {}), ...state.options };
}

function renderTechniques() {
  if (!state.pipeline) return;
  const opts = effectiveOptions();
  const groups = {};
  state.pipeline.techniques.forEach((t) => (groups[t.group] ||= []).push(t));
  $('#tech-groups').innerHTML = Object.entries(groups).map(([g, list]) => `
    <div class="tech-group"><h4><i style="background:${GROUP_COLORS[g] || '#999'}"></i>${esc(g)}</h4>
      ${list.map((t) => `<label class="tech" title="${esc(t.description)}"><span class="num">${t.number}</span>
        <span class="name">${esc(t.name)}<span class="impl">${esc(t.implementation)}</span></span>
        ${t.toggle ? `<span class="toggle"><input type="checkbox" data-opt="${t.toggle}" ${opts[t.toggle] ? 'checked' : ''}><i></i></span>` : '<span class="toggle fixed" title="Always on"><i></i></span>'}
      </label>`).join('')}</div>`).join('');
  const off = Object.entries(opts).filter(([, v]) => !v).length;
  $('#techniques-label').textContent = off ? `Techniques · ${off} off` : 'Techniques';
  $('#techniques-btn').classList.toggle('active', off > 0);
  $('#tech-engine').textContent = state.config ? `${state.config.model} · ${state.config.embedder}` : '';
}
$('#tech-groups').addEventListener('change', (e) => {
  const box = e.target.closest('[data-opt]');
  if (!box) return;
  // keep paired toggles (faithfulness / precision share "evaluate") in sync
  state.options = { ...state.options, [box.dataset.opt]: box.checked };
  store.set('autumn.options', JSON.stringify(state.options));
  renderTechniques();
});
$('#techniques-btn').onclick = (e) => { e.stopPropagation(); $('#techniques').hidden = !$('#techniques').hidden; };
$('#tech-reset').onclick = () => { state.options = {}; store.set('autumn.options', '{}'); renderTechniques(); };
document.addEventListener('click', (e) => {
  if (!$('#techniques').hidden && !e.target.closest('#techniques') && !e.target.closest('#techniques-btn')) $('#techniques').hidden = true;
});

/* ======================================================================
   Entity graph (GraphRAG view)
   ====================================================================== */
async function loadGraph() {
  const svg = $('#graph-svg');
  const sel = scope();
  try {
    const g = await api(`/api/graph${sel.length ? `?doc_ids=${sel.join(',')}` : ''}`);
    drawGraph(svg, g);
    $('#graph-info').textContent = `${g.nodes.length} entities · ${g.edges.length} relationships`;
  } catch (e) { $('#graph-info').textContent = e.message; }
}

function drawGraph(svg, g) {
  const W = 360, H = 420;
  const nodes = g.nodes.map((n, i) => ({ ...n, x: W / 2 + Math.cos(i * 2.4) * (60 + i * 4), y: H / 2 + Math.sin(i * 2.4) * (60 + i * 4), vx: 0, vy: 0 }));
  const byId = Object.fromEntries(nodes.map((n) => [n.id, n]));
  const edges = g.edges.filter((e) => byId[e.source] && byId[e.target]);
  const maxC = Math.max(1, ...nodes.map((n) => n.count));
  // simple force simulation (repulsion + springs + gravity), run synchronously
  for (let it = 0; it < 260; it++) {
    for (const a of nodes) for (const b of nodes) {
      if (a === b) continue;
      const dx = a.x - b.x, dy = a.y - b.y, d2 = dx * dx + dy * dy + 0.01, f = 900 / d2;
      a.vx += dx * f / Math.sqrt(d2); a.vy += dy * f / Math.sqrt(d2);
    }
    for (const e of edges) {
      const a = byId[e.source], b = byId[e.target], dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy) || 1, f = (d - 70) * 0.02;
      a.vx += dx / d * f; a.vy += dy / d * f; b.vx -= dx / d * f; b.vy -= dy / d * f;
    }
    for (const n of nodes) {
      n.vx += (W / 2 - n.x) * 0.004; n.vy += (H / 2 - n.y) * 0.004;
      n.x = Math.max(24, Math.min(W - 24, n.x + n.vx * 0.5)); n.y = Math.max(18, Math.min(H - 18, n.y + n.vy * 0.5));
      n.vx *= 0.6; n.vy *= 0.6;
    }
  }
  const r = (n) => 5 + 9 * Math.sqrt(n.count / maxC);
  const paint = () => {
    svg.innerHTML = edges.map((e) => `<line x1="${byId[e.source].x}" y1="${byId[e.source].y}" x2="${byId[e.target].x}" y2="${byId[e.target].y}" stroke-width="${Math.min(4, 0.8 + e.weight * 0.5)}"><title>${esc(byId[e.source].label)} — ${esc(e.relation)} — ${esc(byId[e.target].label)}</title></line>`).join('')
      + nodes.map((n, i) => `<circle class="${esc(n.type)}" data-i="${i}" cx="${n.x}" cy="${n.y}" r="${r(n)}"><title>${esc(n.label)} · ${n.count} mention${n.count > 1 ? 's' : ''}</title></circle><text x="${n.x}" y="${n.y - r(n) - 3}" text-anchor="middle">${esc(n.label.length > 22 ? n.label.slice(0, 21) + '…' : n.label)}</text>`).join('');
  };
  paint();
  if (!nodes.length) svg.innerHTML = '<text x="180" y="210" text-anchor="middle">No entities yet — upload a document</text>';
  // drag to rearrange
  let drag = null;
  svg.onpointerdown = (e) => { const c = e.target.closest('circle'); if (c) { drag = nodes[Number(c.dataset.i)]; svg.setPointerCapture(e.pointerId); } };
  svg.onpointermove = (e) => {
    if (!drag) return;
    const pt = svg.getBoundingClientRect();
    drag.x = ((e.clientX - pt.left) / pt.width) * W; drag.y = ((e.clientY - pt.top) / pt.height) * H;
    paint();
  };
  svg.onpointerup = () => (drag = null);
}

/* ======================================================================
   Boot
   ====================================================================== */
async function boot() {
  try {
    state.config = await api('/api/config');
    const badge = $('#engine-badge');
    badge.classList.toggle('demo', state.config.demo_mode);
    badge.querySelector('span').textContent = state.config.demo_mode ? 'Demo mode · no API key' : state.config.model;
    badge.title = state.config.demo_mode ? 'Running without an API key: answers are extracted from your documents.' : `Answers by ${state.config.model}`;
    $('#dropzone-hint').textContent = `PDF, DOCX, Markdown, TXT, HTML · up to ${state.config.max_upload_mb} MB`;
    $('#file-input').accept = state.config.extensions.join(',');
  } catch { /* server unreachable: UI still renders */ }
  await Promise.allSettled([loadDocs(), loadConvs(), api('/api/pipeline').then((p) => { state.pipeline = p; renderTechniques(); })]);
  const m = location.hash.match(/^#\/c\/([a-f0-9]+)/);
  if (m) await openConversation(m[1]);
  else newChat();
}
boot();
