let currentSessionId = null;   // active session UUID
let history = [];              // local copy for rendering new batches only
let isLoading = false;
let SHARED_TOKEN = null;       // set when the page was opened from a share link (read-only)

const API_URL = () => document.getElementById('api-url').value.replace(/\/$/, '');

// When served by the API (http://host:8000/) talk to that same server by default
if (location.protocol.startsWith('http')) {
  document.getElementById('api-url').value = location.origin;
}


// health check
async function checkHealth() {
  const dot = document.getElementById('status-dot');
  const lbl = document.getElementById('status-label');
  try {
    const r = await fetch(API_URL() + '/health', { signal: AbortSignal.timeout(3000) });
    if (r.ok) {
      dot.className = 'status-dot ok';
      lbl.textContent = 'connected';
      lbl.style.color = '#1D9E75';
    } else {
      throw new Error('not ok');
    }
  } catch {
    dot.className = 'status-dot err';
    lbl.textContent = 'not reachable';
    lbl.style.color = '#E24B4A';
  }
}

document.getElementById('api-url').addEventListener('change', checkHealth);
checkHealth();
setInterval(checkHealth, 15000);

function autoResize(el) {
  el.style.height = 'auto';
  el.style.height = Math.min(el.scrollHeight, 120) + 'px';
}

function handleKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
}

function sendPreset(text) {
  document.getElementById('user-input').value = text;
  sendMessage();
}

function addMessage(role, content, isTable) {
  const msgs = document.getElementById('messages');
  const wrap = document.createElement('div');
  wrap.className = 'msg' + (role === 'user' ? ' user' : '');

  const avatar = document.createElement('div');
  avatar.className = 'avatar ' + (role === 'user' ? 'user' : 'ai');
  avatar.textContent = role === 'user' ? 'You' : 'AI';

  const bubble = document.createElement('div');
  bubble.className = 'bubble';

  if (isTable && Array.isArray(isTable)) {
    bubble.appendChild(renderTable(isTable));
  } else {
    bubble.innerHTML = formatText(content);
  }

  wrap.appendChild(avatar);
  wrap.appendChild(bubble);
  msgs.appendChild(wrap);
  msgs.scrollTop = msgs.scrollHeight;
  return bubble;
}

function formatText(text) {
  // convert markdown-like formatting
  return text
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    .replace(/\*(.*?)\*/g, '<em>$1</em>')
    .replace(/`(.*?)`/g, '<code style="background:#f0ede8;padding:1px 4px;border-radius:4px;font-size:12px">$1</code>')
    .replace(/\n/g, '<br>');
}

// ---- CSV helpers (same column layout as the server's session CSV but minus "batch") ----
function csvCell(v) {
  const s = String(v === undefined || v === null ? '' : v);
  return /[",\r\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
}

function conditionCells(params) {
  const p = params || {};
  const flags = p.elix_flags || {};
  return [
    p.age === undefined ? '' : p.age,
    p.gender_male === undefined ? '' : (p.gender_male ? 'M' : 'F'),
    p.careunit || '', p.los_bucket || '', p.ccs_group || '',
    Object.keys(flags).filter(k => flags[k]).sort().join(';'),
  ];
}

function patientsToCsv(patients, params) {
  const labs = Object.keys(patients[0]);
  const rows = [['patient', 'age', 'gender', 'careunit', 'los_bucket', 'ccs_group', 'comorbidities', ...labs, 'synthetic']];
  patients.forEach((p, i) => rows.push([i + 1, ...conditionCells(params), ...labs.map(l => p[l]), 'true']));
  return rows.map(r => r.map(csvCell).join(',')).join('\r\n') + '\r\n';
}

function downloadBlob(blob, filename) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

let _toastTimer = null;
function showToast(msg, isErr) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.className = 'toast show' + (isErr ? ' err' : '');
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => { t.className = 'toast'; }, 4000);
}


function renderTable(patients, params) {
  if (!patients.length) return document.createTextNode('No data.');
  const labs = Object.keys(patients[0]);

  const wrap = document.createElement('div');
  wrap.className = 'data-table-wrap';

  // per-table CSV download
  const bar = document.createElement('div');
  bar.className = 'table-bar';
  const csvBtn = document.createElement('button');
  csvBtn.type = 'button';
  csvBtn.className = 'csv-btn';
  csvBtn.textContent = 'Download CSV';
  csvBtn.onclick = () => {
    downloadBlob(new Blob([patientsToCsv(patients, params)], { type: 'text/csv' }), 'synthetic_patients.csv');
    showToast('CSV downloaded.');
  };
  bar.appendChild(csvBtn);
  wrap.appendChild(bar);


  const tbl = document.createElement('table');
  tbl.className = 'lab-table';

  const thead = document.createElement('thead');
  const hr = document.createElement('tr');
  ['Patient', ...labs].forEach(h => {
    const th = document.createElement('th');
    th.textContent = h;
    hr.appendChild(th);
  });
  thead.appendChild(hr);
  tbl.appendChild(thead);

  const tbody = document.createElement('tbody');
  patients.forEach((p, i) => {
    const tr = document.createElement('tr');
    const idx = document.createElement('td');
    idx.textContent = `#${i + 1}`;
    idx.style.fontWeight = '500';
    idx.style.color = '#0f6e56';
    tr.appendChild(idx);
    labs.forEach(lab => {
      const td = document.createElement('td');
      td.textContent = typeof p[lab] === 'number' ? p[lab].toFixed(3) : p[lab];
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  tbl.appendChild(tbody);
  wrap.appendChild(tbl);
  return wrap;
}

function addTyping() {
  const msgs = document.getElementById('messages');
  const wrap = document.createElement('div');
  wrap.className = 'msg'; wrap.id = 'typing-indicator';
  const avatar = document.createElement('div');
  avatar.className = 'avatar ai'; avatar.textContent = 'AI';
  const bubble = document.createElement('div');
  bubble.className = 'bubble';
  bubble.innerHTML = '<div class="typing"><span></span><span></span><span></span></div>';
  wrap.appendChild(avatar); wrap.appendChild(bubble);
  msgs.appendChild(wrap);
  msgs.scrollTop = msgs.scrollHeight;
}

function removeTyping() {
  const t = document.getElementById('typing-indicator');
  if (t) t.remove();
}

async function sendMessage() {
  if (isLoading || SHARED_TOKEN) return;
  const input = document.getElementById('user-input');
  const text = input.value.trim();
  if (!text) return;

  input.value = ''; input.style.height = 'auto';
  isLoading = true;
  document.getElementById('send-btn').disabled = true;

  addMessage('user', text);
  addTyping();

  try {
    // send only the new message and session_id
    // server owns history
    const prevLen = history.length;
    const res = await fetch(API_URL() + '/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: text, session_id: currentSessionId }),
    });

    removeTyping();

    if (!res.ok) {
      let detail = await res.text();
      try { 
        const d = JSON.parse(detail).detail; 
        detail = typeof d === 'string' ? d : JSON.stringify(d); 
      } catch {}
      addMessage('assistant', `Error ${res.status}: ${detail}`);
    } else {
      const data = await res.json();
      currentSessionId = data.session_id;

      // Update session badge
      const badge = document.getElementById('session-badge');
      badge.style.display = 'block';
      badge.textContent = 'Active: #' + data.session_id;

      // fetch full updated history from server to find new tool results
      const sessionRes = await fetch(API_URL() + '/sessions/' + currentSessionId);
      const sessionData = await sessionRes.json();
      history = sessionData.messages;
      // new messages is everything after the user msg we already rendered
      const newMessages = history.slice(prevLen + 1);

      // collect every generate_synthetic_patients tool call result from this turn
      const batches = extractAllPatientBatches(newMessages);
      const totalPatients = batches.reduce((sum, b) => sum + b.patients.length, 0);

      if (batches.length > 0) {
        const bubble = addMessage('assistant', '', null);

        // summary indicator
        const ind = document.createElement('div');
        ind.className = 'tool-indicator';
        ind.style.animation = 'none';
        ind.textContent = batches.length === 1
          ? `Generated ${totalPatients} synthetic patient records`
          : `Generated ${totalPatients} synthetic patient records across ${batches.length} calls`;
        bubble.appendChild(ind);

        // one table per tool call, each with its own label
        batches.forEach((batch, i) => {
          if (batches.length > 1) {
            const label = document.createElement('p');
            label.style.cssText = 'font-size:12px;font-weight:500;color:#555;margin:10px 0 4px';
            label.textContent = `Call ${i + 1} - ${batch.patients.length} patient${batch.patients.length > 1 ? 's' : ''}` +
              (batch.label ? `: ${batch.label}` : '');
            bubble.appendChild(label);
          }
          bubble.appendChild(renderTable(batch.patients, batch.params));
        });

        // claude's text response below the tables
        if (data.response) {
          const p = document.createElement('p');
          p.innerHTML = formatText(data.response);
          p.style.marginTop = '10px';
          bubble.appendChild(p);
        }
      } else {
        addMessage('assistant', data.response || 'No response.');
      }
    }
  } catch (e) {
    removeTyping();
    addMessage('assistant', `Connection error: ${e.message}. Is the API server running at ${API_URL()}?`);
  }

  isLoading = false;
  document.getElementById('send-btn').disabled = false;
}

// collect every successful generate_synthetic_patients result from a set of
// messages (typically just the new messages from this turn).
// Returns an array of { patients, label } objects - one per tool call.
function extractAllPatientBatches(messages) {
  const batches = [];

  // build a map of tool_use id to input so we can label each batch
  const toolInputs = {};
  for (const msg of messages) {
    if (msg.role === 'assistant' && Array.isArray(msg.content)) {
      for (const block of msg.content) {
        if (block.type === 'tool_use' && block.name === 'generate_synthetic_patients') {
          // build a short human-readable label from the call's inputs
          const inp = block.input || {};
          const parts = [];
          if (inp.n_samples) parts.push(`n=${inp.n_samples}`);
          if (inp.careunit)  parts.push(inp.careunit);
          if (inp.ccs_group) parts.push(inp.ccs_group);
          if (inp.age)       parts.push(`age ${inp.age}`);
          toolInputs[block.id] = { label: parts.join(', '), params: inp };
        }
      }
    }
  }

  // collect each tool_result that has patient data
  for (const msg of messages) {
    if (msg.role === 'user' && Array.isArray(msg.content)) {
      for (const block of msg.content) {
        if (block.type === 'tool_result' && block.content) {
          try {
            const parsed = JSON.parse(block.content);
            if (parsed.status === 'success' && parsed.patients && parsed.patients.length > 0) {
              batches.push({
                patients: parsed.patients,
                label: (toolInputs[block.tool_use_id] || {}).label || '',
                params: (toolInputs[block.tool_use_id] || {}).params || null,
              });
            }
          } catch {}
        }
      }
    }
  }

  return batches;
}

function newSession() {
  currentSessionId = null;
  history = [];
  document.getElementById('messages').innerHTML = '';
  document.getElementById('session-badge').style.display = 'none';
  document.getElementById('session-list').innerHTML = '';
  showShareBox(null);
  addMessage('assistant', 'Started a new session. What patient profile would you like to generate?');
}

async function loadSessions() {
  const container = document.getElementById('session-list');
  container.innerHTML = '<div style="font-size:11px;color:#aaa;padding:4px 0">Loading...</div>';
  try {
    const res = await fetch(API_URL() + '/sessions');
    const data = await res.json();
    if (!data.sessions.length) {
      container.innerHTML = '<div style="font-size:11px;color:#aaa;padding:4px 0">No saved sessions yet.</div>';
      return;
    }
    container.innerHTML = '';
    data.sessions
      .sort((a, b) => b.updated_at.localeCompare(a.updated_at))
      .forEach(s => {
        // built with textContent, not innerHTML now
        //  labels are user-typed text
        const btn = document.createElement('button');
        btn.className = 'preset-btn';
        const top = document.createElement('div');
        const sid = document.createElement('strong');
        sid.style.cssText = 'font-size:11px;color:#185fa5';
        sid.textContent = '#' + s.short_id;
        const meta = document.createElement('span');
        meta.style.cssText = 'float:right;color:#aaa';
        meta.textContent = s.turns + ' turns' + (s.shared ? ' - shared' : '');
        top.append(sid, meta);
        const lab = document.createElement('span');
        lab.style.cssText = 'display:block;font-size:11px;margin-top:2px';
        lab.textContent = s.label;
        const when = document.createElement('span');
        when.style.cssText = 'font-size:10px;color:#aaa';
        when.textContent = s.updated_at;
        btn.append(top, lab, when);
        btn.onclick = () => resumeSession(s.session_id);
        container.appendChild(btn);
      });
  } catch(e) {
    container.innerHTML = '<div style="font-size:11px;color:#e24b4a">Could not reach API.</div>';
  }
}

async function resumeSessionFromInput() {
  const input = document.getElementById('session-id-input');
  const val = input.value.trim();
  if (!val) return;
  input.value = '';
  await resumeSession(val);
}

// render a stored message history
// used by Resume and by shared links
function renderHistory(messages) {
  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i];
    if (msg.role === 'user' && typeof msg.content === 'string') {
      addMessage('user', msg.content);
    } else if (msg.role === 'assistant') {
      // Tool results live in the NEXT message; pass both so batches get their params.
      const nextMsg = messages[i + 1];
      const batches = extractAllPatientBatches(nextMsg ? [msg, nextMsg] : [msg]);
      const text = Array.isArray(msg.content)
        ? msg.content.filter(b => b.type === 'text').map(b => b.text).join('')
        : (msg.content || '');
      if (batches.length || text) {
        const bubble = addMessage('assistant', '', null);
        if (batches.length) {
          const ind = document.createElement('div');
          ind.className = 'tool-indicator';
          ind.style.animation = 'none';
          ind.textContent = `${batches.reduce((n, b) => n + b.patients.length, 0)} synthetic patient records`;
          bubble.appendChild(ind);
          batches.forEach(b => bubble.appendChild(renderTable(b.patients, b.params)));
        }
        if (text) {
          const p = document.createElement('p');
          p.innerHTML = formatText(text);
          p.style.marginTop = '8px';
          bubble.appendChild(p);
        }
      }
    }
  }
}


async function resumeSession(session_id) {
  document.getElementById('session-list').innerHTML = '';
  try {
    const res = await fetch(API_URL() + '/sessions/' + encodeURIComponent(session_id));
    if (!res.ok) { addMessage('assistant', 'Session not found.'); return; }
    const data = await res.json();
    currentSessionId = data.session_id;
    history = data.messages;

    document.getElementById('messages').innerHTML = '';
    addMessage('assistant', `Resumed session #${data.short_id}: "${data.label || '(no label)'}" (${data.turns} turns, last active ${data.updated_at})`);
    renderHistory(data.messages);

    showShareBox(data.share_token);
  } catch (e) {
    addMessage('assistant', 'Failed to load session: ' + e.message);
  }
}


// ---------------------------------------------------------------------------
// CSV export (whole session from the server)
// ---------------------------------------------------------------------------
async function downloadSessionCsv() {
  let path, name;
  if (SHARED_TOKEN) {
    path = '/shared/' + encodeURIComponent(SHARED_TOKEN) + '/export.csv';
    name = 'cvae_shared_' + SHARED_TOKEN.slice(0, 6) + '.csv';
  } else if (currentSessionId) {
    path = '/sessions/' + encodeURIComponent(currentSessionId) + '/export.csv';
    name = 'cvae_session_' + currentSessionId.slice(-8).toUpperCase() + '.csv';
  } else {
    showToast('Nothing to export yet. Generate some patients first.', true);
    return;
  }
  try {
    const res = await fetch(API_URL() + path);
    if (!res.ok) {
      let msg = 'Export failed (' + res.status + ')';
      try { msg = (await res.json()).detail || msg; } catch {}
      showToast(msg, true);
      return;
    }
    downloadBlob(await res.blob(), name);
    showToast('CSV downloaded.');
  } catch (e) {
    showToast('Export failed: ' + e.message, true);
  }
}

// ---------------------------------------------------------------------------
// Sharing (owner side)
// ---------------------------------------------------------------------------
function shareLinkFor(token) { return API_URL() + '/#share=' + token; }

function showShareBox(token) {
  const box = document.getElementById('share-box');
  if (token) {
    document.getElementById('share-link').value = shareLinkFor(token);
    box.style.display = 'block';
  } else {
    box.style.display = 'none';
  }
}

async function shareSession() {
  if (!currentSessionId) { showToast('Send a message first. There is nothing to share yet.', true); return; }
  try {
    const res = await fetch(API_URL() + '/sessions/' + encodeURIComponent(currentSessionId) + '/share', { method: 'POST' });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const data = await res.json();
    showShareBox(data.share_token);
    if (/localhost|127\.0\.0\.1/.test(API_URL())) {
      showToast('Link created, but "localhost" only works on this machine. Run the server on a reachable address to share it.', true);
    } else {
      showToast('Read-only link created.');
    }
  } catch (e) {
    showToast('Could not create link: ' + e.message, true);
  }
}

async function stopSharing() {
  if (!currentSessionId) return;
  try {
    const res = await fetch(API_URL() + '/sessions/' + encodeURIComponent(currentSessionId) + '/share', { method: 'DELETE' });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    showShareBox(null);
    showToast('Link revoked. The old link no longer works.');
  } catch (e) {
    showToast('Could not revoke link: ' + e.message, true);
  }
}

async function copyShareLink() {
  const input = document.getElementById('share-link');
  try {
    await navigator.clipboard.writeText(input.value);
    showToast('Link copied.');
  } catch {
    input.select();
    const ok = document.execCommand && document.execCommand('copy');
    showToast(ok ? 'Link copied.' : 'Press Ctrl+C to copy the selected link.', !ok);
  }
}

// ---------------------------------------------------------------------------
// Sharing (viewer side)
// page opened from  http://host:8000/#share=TOKEN
// ---------------------------------------------------------------------------
async function openSharedView(token) {
  SHARED_TOKEN = token;
  document.body.classList.add('readonly');
  const banner = document.getElementById('shared-banner');
  const bannerText = document.getElementById('shared-banner-text');
  banner.style.display = 'flex';
  bannerText.textContent = 'Loading shared session...';
  document.getElementById('messages').innerHTML = '';
  try {
    const res = await fetch(API_URL() + '/shared/' + encodeURIComponent(token));
    if (!res.ok) {
      bannerText.textContent = 'This share link is invalid or has been revoked.';
      return;
    }
    const data = await res.json();
    history = data.messages;
    bannerText.textContent = `Read-only shared session: "${data.label || '(no label)'}" - ${data.turns} turns - last updated ${data.updated_at}`;
    renderHistory(data.messages);
  } catch (e) {
    bannerText.textContent = 'Could not load the shared session: ' + e.message;
  }
}

function startOwnSession() {
  location.hash = '';
  location.reload();
}

// opened from a share link? switch to read-only mode
const _shareMatch = location.hash.match(/share=([A-Za-z0-9_-]+)/);
if (_shareMatch) openSharedView(_shareMatch[1]);