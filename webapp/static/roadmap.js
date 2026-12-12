(() => {
  const G = JSON.parse(document.getElementById('rm-data').textContent);
  const byId = Object.fromEntries(G.nodes.map(n => [n.id, n]));
  const board = document.getElementById('rm-board');
  const svg = document.getElementById('rm-edges');
  const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
  const safeUrl = u => /^https?:\/\//i.test(u || '') ? u : null;
  let selected = null;

  function card(id) { return board.querySelector(`.rm-node[data-id="${CSS.escape(id)}"]`); }

  function drawEdges() {
    const box = board.getBoundingClientRect();
    svg.setAttribute('width', board.scrollWidth); svg.setAttribute('height', board.scrollHeight);
    const edges = selected ? G.edges.filter(e => e.source === selected || e.target === selected)
                           : G.edges.filter(e => byId[e.source].kind === 'phase' && byId[e.target].kind === 'phase');
    svg.innerHTML = '<defs><marker id="rm-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0L10,5L0,10z" fill="currentColor"/></marker></defs>' +
      edges.map(e => {
        const a = card(e.source), b = card(e.target); if (!a || !b) return '';
        const ra = a.getBoundingClientRect(), rb = b.getBoundingClientRect();
        const x1 = ra.right - box.left + board.scrollLeft, y1 = ra.top + ra.height / 2 - box.top;
        const x2 = rb.left - box.left + board.scrollLeft, y2 = rb.top + rb.height / 2 - box.top;
        const back = x2 < x1;
        const sx = back ? ra.left - box.left + board.scrollLeft : x1, ex = back ? rb.right - box.left + board.scrollLeft : x2;
        const mx = (sx + ex) / 2;
        const lbl = e.label || (e.type !== 'depends_on' ? e.type.replace('_', ' ') : '');
        return `<g class="rm-edge t-${e.type}"><path d="M${sx},${y1} C${mx},${y1} ${mx},${y2} ${ex},${y2}" marker-end="url(#rm-arrow)"/>` +
               (lbl ? `<text x="${mx}" y="${(y1 + y2) / 2 - 4}">${esc(lbl)}</text>` : '') + '</g>';
      }).join('');
  }

  function evidenceHtml(ev) {
    if (!ev.length) return '<p class="muted">No evidence attached yet.</p>';
    return '<ul>' + ev.map(e => {
      const u = safeUrl(e.url);
      return `<li><span class="rm-label">${esc(e.label)}</span> ${u ? `<a href="${esc(u)}" target="_blank" rel="noopener">${esc(e.text)}</a>` : esc(e.text)}</li>`;
    }).join('') + '</ul>';
  }
  const links = ids => ids.length ? ids.map(i => `<a href="#" data-goto="${esc(i)}">${esc(byId[i]?.title || i)}</a>`).join(', ') : '—';

  function select(id) {
    const n = byId[id]; if (!n) return;
    selected = id;
    board.querySelectorAll('.rm-node').forEach(el => el.classList.toggle('sel', el.dataset.id === id));
    const d = document.getElementById('rm-detail'); d.hidden = false;
    document.getElementById('rm-d-title').textContent = n.title;
    const cu = safeUrl(n.clickup_url);
    document.getElementById('rm-d-body').innerHTML = `
      <p class="muted">${esc(n.kind)} · ${esc(n.status)}${n.scaffold_pct != null ? ` · built ${n.scaffold_pct}%` : ''}${n.exit_status ? ` · exit ${esc(n.exit_status)}` : ''}${n.owner ? ` · owner ${esc(n.owner)}` : ''}
      ${cu ? ` · <a href="${esc(cu)}" target="_blank" rel="noopener">ClickUp task</a>` : ''}</p>
      ${n.methodology ? `<p><b>Methodology:</b> ${esc(n.methodology)}</p>` : ''}
      ${n.cost ? `<p><b>Cost:</b> ${esc(n.cost.text)} <span class="rm-label">${esc(n.cost.label)}</span></p>` : ''}
      <p><b>Depends on:</b> ${links(n.depends_on)}</p><p><b>Enables:</b> ${links(n.enables)}</p>
      <h3>Evidence</h3>${evidenceHtml(n.evidence)}`;
    drawEdges();
  }

  document.addEventListener('click', ev => {
    const nodeEl = ev.target.closest('.rm-node');
    const go = ev.target.closest('[data-goto]');
    if (go) { ev.preventDefault(); select(go.dataset.goto); card(go.dataset.goto)?.scrollIntoView({block: 'nearest', inline: 'center', behavior: 'smooth'}); }
    else if (nodeEl) select(nodeEl.dataset.id);
  });
  window.addEventListener('resize', drawEdges);
  board.addEventListener('scroll', drawEdges);
  drawEdges();

  // ---- activity
  const list = document.getElementById('rm-activity');
  if (!list) return;
  const strip = document.getElementById('rm-strip');
  const q = document.getElementById('rm-q');
  let items = [];
  function render() {
    const f = (q.value || '').toLowerCase();
    const shown = items.filter(a => !f || [a.text, a.node, a.type, a.actor].some(v => String(v).toLowerCase().includes(f)));
    list.innerHTML = shown.map(a => {
      const det = Object.keys(a.details || {}).length ? `<details><summary>details</summary><pre>${esc(JSON.stringify(a.details, null, 2))}</pre></details>` : '';
      const link = safeUrl(a.details?.link);
      return `<li><span class="rm-chip t-${esc(a.type)}">${esc(a.type)}</span> <b>${esc(a.text)}</b>
        ${a.node ? `· <a href="#" data-goto="${esc(a.node)}">${esc(a.node)}</a>` : ''}
        ${link ? `· <a href="${esc(link)}" target="_blank" rel="noopener">evidence</a>` : ''}
        <span class="muted">${esc(a.actor)} · ${esc(a.ts)} · ${esc(a.persistence)}</span>${det}</li>`;
    }).join('') || '<li class="muted">No activity yet.</li>';
    const byDay = {};
    shown.forEach(a => { const d = a.ts.slice(0, 10); byDay[d] = (byDay[d] || 0) + 1; });
    strip.innerHTML = Object.entries(byDay).sort().slice(-30).map(([d, c]) =>
      `<span class="rm-day" title="${esc(d)}: ${c} event(s)" style="--h:${Math.min(100, 20 + c * 20)}%"></span>`).join('');
  }
  async function load() {
    const r = await fetch('/api/roadmap/activity?limit=200');
    if (r.ok) { items = await r.json(); render(); }
  }
  q.addEventListener('input', render);
  const form = document.getElementById('rm-form');
  if (form) form.addEventListener('submit', async ev => {
    ev.preventDefault();
    const fd = new FormData(form), msg = document.getElementById('rm-form-msg');
    const body = {type: fd.get('type'), node: fd.get('node'), text: fd.get('text')};
    if (fd.get('link')) body.details = {link: fd.get('link')};
    const r = await fetch('/api/roadmap/activity', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
    const out = await r.json().catch(() => ({}));
    if (r.ok) { items.unshift(out); render(); form.reset(); msg.textContent = 'Logged.'; }
    else msg.textContent = out.detail || `Error ${r.status}`;
  });
  load();
})();
