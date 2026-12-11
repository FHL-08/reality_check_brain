// RoboView: Inputs, Regex Pipeline, Dynamic Planner Graph, and A* Tree Visualizer

function esc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function buildHighlightedPromptHTML(raw, tokens) {
  if (!raw) return '<span class="muted">—</span>';
  const sorted = [...(tokens || [])].sort((a, b) => a.start - b.start || b.end - a.end);
  let out = '';
  let cursor = 0;
  for (const tok of sorted) {
    if (tok.start < cursor || tok.start >= raw.length) continue;
    if (tok.start > cursor) {
      out += esc(raw.slice(cursor, tok.start));
    }
    const seg = raw.slice(tok.start, Math.min(tok.end, raw.length));
    out += `<span class="rx-tok rx-${esc(tok.kind)}" data-kind="${esc(tok.kind)}">${esc(seg)}</span>`;
    cursor = Math.min(tok.end, raw.length);
  }
  if (cursor < raw.length) {
    out += esc(raw.slice(cursor));
  }
  return out;
}

export function renderInputsAndRegex(analysis, rootEl, { onParseCustom, onZoomImage } = {}) {
  if (!rootEl) return;
  if (!analysis) {
    rootEl.innerHTML = '<div class="empty-state">Select an episode</div>';
    return;
  }
  const rx = analysis.regex_trace || {};
  const imgs = analysis.input_images || {};
  const clauses = rx.clauses || [];
  const goals = rx.goals || [];

  const imgCards = ['wrist', 'left', 'right']
    .map((view) => {
      const url = imgs[view];
      const label = view.charAt(0).toUpperCase() + view.slice(1);
      return `
        <div class="rv-img-card">
          <div class="rv-img-head">
            <span class="cam-dot cam-${view}"></span>
            <span>${label} · t=0</span>
          </div>
          <div class="rv-img-body">
            ${
              url
                ? `<img src="${esc(url)}" alt="${label} input" class="rv-zoomable" data-src="${esc(url)}" data-label="${label} · t=0" />`
                : '<div class="rv-img-missing">No frame</div>'
            }
          </div>
        </div>
      `;
    })
    .join('');

  const clauseRows = clauses.length
    ? clauses
        .map((c, idx) => {
          const refsTxt = (c.refs || [])
            .map((r) => {
              const parts = [r.kind || '?'];
              if (r.explicit_class) parts.push(r.explicit_class);
              if (r.size_selector) parts.push(r.size_selector);
              if (r.spatial_selector) parts.push(`${r.spatial_selector[0]}:${r.spatial_selector[1]}`);
              if (r.quantifier && r.quantifier !== 'one') parts.push(r.quantifier);
              return parts.join(' · ');
            })
            .join(' ; ');
          return `
            <tr>
              <td class="mono">${idx + 1}</td>
              <td><span class="chip chip-role-${esc(c.role)}">${esc(c.role)}</span></td>
              <td class="mono">${esc(c.text)}</td>
              <td class="mono">${esc(c.subject || '—')}</td>
              <td class="mono">${esc(c.destination || '—')}</td>
              <td class="mono">${esc(c.seat || c.on_kind || '—')}${c.standing ? ' (standing)' : ''}</td>
              <td class="mono">${esc(refsTxt || (c.excluded_kinds || []).join(', ') || '—')}</td>
            </tr>
          `;
        })
        .join('')
    : '<tr><td colspan="7" class="muted">No clauses</td></tr>';

  const goalCards = goals.length
    ? goals
        .map((g, idx) => {
          const badges = [];
          if (g.target_class) badges.push(`<span class="chip chip-accent mono">${esc(g.target_class)}</span>`);
          if (g.size_selector) badges.push(`<span class="chip chip-amber mono">${esc(g.size_selector)}</span>`);
          if (g.spatial_selector) {
            badges.push(`<span class="chip chip-cyan mono">${esc(g.spatial_selector.join(':'))}</span>`);
          }
          if (g.quantifier && g.quantifier !== 'one') {
            badges.push(`<span class="chip chip-purple mono">${esc(g.quantifier)}</span>`);
          }
          if (g.on_kind) badges.push(`<span class="chip chip-muted mono">on:${esc(g.on_kind)}</span>`);
          if (g.pose) badges.push(`<span class="chip chip-muted mono">${esc(g.pose)}</span>`);
          return `
            <div class="rv-goal-card">
              <div class="rv-goal-head">
                <span class="chip chip-accent mono">G${idx}</span>
                <span class="mono rv-goal-main">${esc(g.part_kind || g.target_class || '?')} → ${esc(g.seat || '—')}</span>
              </div>
              <div class="rv-goal-badges">${badges.join('') || '<span class="chip chip-muted mono">default</span>'}</div>
            </div>
          `;
        })
        .join('')
    : '<div class="muted">No goals parsed</div>';

  rootEl.innerHTML = `
    <div class="rv-inputs-grid">
      <section class="card rv-panel rv-prompt-panel">
        <div class="card-bar">
          <div class="bar-left">
            <h2>Input Prompt &amp; Regex Tokens</h2>
            <span class="chip ${rx.ordered ? 'chip-amber' : 'chip-muted'} mono">${rx.ordered ? 'ORDERED' : 'UNORDERED'}</span>
          </div>
          <div class="rx-legend">
            <span class="rx-tok rx-shape">shape</span>
            <span class="rx-tok rx-size">size</span>
            <span class="rx-tok rx-selector">selector</span>
            <span class="rx-tok rx-seat">seat</span>
            <span class="rx-tok rx-order">order</span>
          </div>
        </div>
        <div class="rv-prompt-body">
          <div class="rv-prompt-highlighted">${buildHighlightedPromptHTML(rx.raw || analysis.instruction, rx.tokens)}</div>
          <form class="rv-regex-test-form" id="rvRegexTestForm">
            <input type="text" id="rvRegexInput" class="search-input mono" value="${esc(rx.raw || analysis.instruction || '')}" placeholder="Instruction…" />
            <button type="submit" class="run-btn">Parse</button>
          </form>
        </div>
      </section>

      <section class="card rv-panel rv-images-panel">
        <div class="card-bar">
          <div class="bar-left">
            <h2>Input Images</h2>
          </div>
        </div>
        <div class="rv-img-grid">${imgCards}</div>
      </section>

      <section class="card rv-panel rv-clauses-panel">
        <div class="card-bar">
          <div class="bar-left">
            <h2>Regex Clause Pipeline</h2>
            <span class="subtle-badge mono">${clauses.length} clauses · ${goals.length} goals</span>
          </div>
        </div>
        <div class="table-scroll">
          <table class="data-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Role</th>
                <th>Clause</th>
                <th>Subject</th>
                <th>Destination</th>
                <th>Seat</th>
                <th>Extracted Refs</th>
              </tr>
            </thead>
            <tbody>${clauseRows}</tbody>
          </table>
        </div>
      </section>

      <section class="card rv-panel rv-goals-panel">
        <div class="card-bar">
          <div class="bar-left">
            <h2>Parsed Goal Specifications</h2>
          </div>
        </div>
        <div class="rv-goals-list">${goalCards}</div>
      </section>
    </div>
  `;

  const form = rootEl.querySelector('#rvRegexTestForm');
  const inp = rootEl.querySelector('#rvRegexInput');
  if (form && inp && onParseCustom) {
    form.addEventListener('submit', (e) => {
      e.preventDefault();
      onParseCustom(inp.value);
    });
  }
  rootEl.querySelectorAll('.rv-zoomable').forEach((img) => {
    img.addEventListener('click', () => {
      if (onZoomImage) onZoomImage(img.dataset.src, img.dataset.label);
    });
  });
}

// ---- Dynamic Planner Decision Graph + A* Search Tree ----

function buildDecisionGraphSVG(analysis, currentTime) {
  const rx = analysis.regex_trace || {};
  const goals = rx.goals || [];
  const bindings = analysis.bindings || [];
  const actions = analysis.actions || [];
  const driverEvents = (analysis.driver_events || []).filter(
    (e) => e && e.primitive && e.primitive !== 'swept_clearance'
  );

  // Columns: Prompt | Regex Goals | Bindings | Planner Actions | Skill Executions
  const colX = [24, 230, 465, 730, 1020];
  const nodeW = [170, 195, 225, 250, 230];
  const rowGap = 62;
  const topPad = 46;

  const nodes = [];
  const edges = [];

  // Col 0: Prompt
  const promptText = analysis.instruction || analysis.task_id || '—';
  nodes.push({
    id: 'prompt',
    col: 0,
    x: colX[0],
    y: topPad,
    w: nodeW[0],
    h: 52,
    title: 'Input Prompt',
    sub: promptText.length > 26 ? `${promptText.slice(0, 25)}…` : promptText,
    kind: 'prompt',
    active: true,
    t: 0,
  });

  // Col 1: Regex Goals
  goals.forEach((g, i) => {
    const id = `goal_${i}`;
    nodes.push({
      id,
      col: 1,
      x: colX[1],
      y: topPad + i * rowGap,
      w: nodeW[1],
      h: 48,
      title: `G${i}: ${g.part_kind || g.target_class || '?'} → ${g.seat || '?'}`,
      sub: [g.size_selector, g.quantifier !== 'one' ? g.quantifier : '', g.pose].filter(Boolean).join(' · ') || 'regex match',
      kind: 'goal',
      active: true,
      t: 0,
    });
    edges.push({ from: 'prompt', to: id, kind: 'parse' });
  });

  // Col 2: Bindings (deduplicate consecutive identical goal+object+seat)
  const shownBindings = bindings.slice(0, 14);
  const lastBindingForGoal = new Map();
  shownBindings.forEach((b, i) => {
    const id = `bind_${i}`;
    const pCls = typeof b.class_probability === 'number' ? `${Math.round(b.class_probability * 100)}%` : '—';
    const ex = typeof b.existence === 'number' ? `ex ${b.existence.toFixed(2)}` : '';
    const rebound = b.rebound_from ? `rebind←${b.rebound_from}` : '';
    nodes.push({
      id,
      col: 2,
      x: colX[2],
      y: topPad + i * rowGap,
      w: nodeW[2],
      h: 48,
      title: `${b.object_id || '?'} (${b.target_class || '?'})`,
      sub: `${b.seat || '?'} · p=${pCls} ${ex} ${rebound}`.trim(),
      kind: b.rebound_from ? 'rebind' : 'binding',
      active: true,
      t: 0,
    });
    const gId = `goal_${b.goal_index ?? 0}`;
    if (nodes.some((n) => n.id === gId)) {
      edges.push({ from: gId, to: id, kind: b.rebound_from ? 'rebind' : 'bind' });
    }
    lastBindingForGoal.set(b.goal_index ?? 0, id);
  });

  // Col 3: Planner Actions
  const shownActions = actions.slice(0, 16);
  let activeActionIdx = -1;
  for (let i = 0; i < shownActions.length; i++) {
    if (Number(shownActions[i].t ?? 0) <= currentTime + 0.05) {
      activeActionIdx = i;
    }
  }
  shownActions.forEach((a, i) => {
    const id = `act_${i}`;
    const label = String(a.action || '?');
    const shortLabel = label.length > 32 ? `${label.slice(0, 31)}…` : label;
    const isOk = a.result === 'done';
    const isCur = i === activeActionIdx;
    nodes.push({
      id,
      col: 3,
      x: colX[3],
      y: topPad + i * rowGap,
      w: nodeW[3],
      h: 48,
      title: shortLabel,
      sub: `t=${Number(a.t ?? 0).toFixed(1)}s · len=${a.plan_len ?? '—'} · ${a.result || '—'}`,
      kind: isOk ? 'ok' : 'fail',
      active: isCur,
      t: Number(a.t ?? 0),
    });
    // Link from matching binding or previous action
    const mGoal = label.match(/goal\[(\d+)\]/);
    if (mGoal && lastBindingForGoal.has(Number(mGoal[1]))) {
      edges.push({ from: lastBindingForGoal.get(Number(mGoal[1])), to: id, kind: 'plan' });
    } else if (i > 0) {
      edges.push({ from: `act_${i - 1}`, to: id, kind: isOk ? 'plan' : 'replan' });
    } else if (shownBindings.length > 0) {
      edges.push({ from: 'bind_0', to: id, kind: 'plan' });
    }
  });

  // Col 4: Skill Executions
  const shownSkills = driverEvents.slice(0, 16);
  shownSkills.forEach((ev, i) => {
    const id = `sk_${i}`;
    const ok = ev.ok === true || (ev.ok == null && !ev.failure);
    const title = `${ev.primitive || '?'}${ev.part ? `(${ev.part})` : ''}`;
    const shortTitle = title.length > 30 ? `${title.slice(0, 29)}…` : title;
    nodes.push({
      id,
      col: 4,
      x: colX[4],
      y: topPad + i * rowGap,
      w: nodeW[4],
      h: 48,
      title: shortTitle,
      sub: ev.failure ? String(ev.failure).slice(0, 32) : ev.seat ? `seat=${ev.seat} · ok` : ok ? 'ok' : 'fail',
      kind: ok ? 'ok' : 'fail',
      active: false,
      t: null,
    });
    if (shownActions.length > 0) {
      const actIdx = Math.min(shownActions.length - 1, Math.floor((i * shownActions.length) / Math.max(shownSkills.length, 1)));
      edges.push({ from: `act_${actIdx}`, to: id, kind: ok ? 'exec' : 'fail' });
    }
  });

  const maxRows = Math.max(1, goals.length, shownBindings.length, shownActions.length, shownSkills.length);
  const svgW = 1280;
  const svgH = Math.max(260, topPad + maxRows * rowGap + 24);
  const nodeMap = new Map(nodes.map((n) => [n.id, n]));

  const headers = ['Prompt', 'Regex Goals', 'Bindings', 'Planner Actions', 'Skill Executions']
    .map(
      (lbl, idx) =>
        `<text x="${colX[idx] + 4}" y="22" class="dg-col-header">${esc(lbl)}</text>`
    )
    .join('');

  const edgeSVG = edges
    .map((e) => {
      const a = nodeMap.get(e.from);
      const b = nodeMap.get(e.to);
      if (!a || !b) return '';
      const x1 = a.x + a.w;
      const y1 = a.y + a.h / 2;
      const x2 = b.x;
      const y2 = b.y + b.h / 2;
      const dx = Math.max(28, (x2 - x1) * 0.45);
      const d =
        a.col === b.col
          ? `M ${a.x + a.w / 2} ${a.y + a.h} L ${b.x + b.w / 2} ${b.y}`
          : `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
      return `<path d="${d}" class="dg-edge dg-edge-${esc(e.kind)}" />`;
    })
    .join('');

  const nodeSVG = nodes
    .map((n) => {
      const seekAttr = n.t !== null && n.t !== undefined ? `data-seek="${n.t}"` : '';
      return `
        <g class="dg-node dg-kind-${esc(n.kind)} ${n.active ? 'dg-active' : ''}" transform="translate(${n.x},${n.y})" ${seekAttr}>
          <rect width="${n.w}" height="${n.h}" rx="8" />
          <text x="10" y="19" class="dg-title">${esc(n.title)}</text>
          <text x="10" y="36" class="dg-sub">${esc(n.sub)}</text>
        </g>
      `;
    })
    .join('');

  return `<svg class="dg-svg" viewBox="0 0 ${svgW} ${svgH}" width="${svgW}" height="${svgH}">${headers}${edgeSVG}${nodeSVG}</svg>`;
}

function buildAstarTreeSVG(trace) {
  if (!trace || !trace.nodes || !trace.nodes.length) {
    return '<div class="empty-state">No A* expansion nodes</div>';
  }
  const byDepth = new Map();
  for (const n of trace.nodes) {
    const d = Number(n.depth || 0);
    if (!byDepth.has(d)) byDepth.set(d, []);
    byDepth.get(d).push(n);
  }
  const depths = [...byDepth.keys()].sort((a, b) => a - b);
  const colGap = 195;
  const rowGap = 54;
  const nodeW = 148;
  const nodeH = 40;
  const pos = new Map();
  let maxH = 180;
  for (const d of depths) {
    const arr = byDepth.get(d);
    arr.sort((a, b) => Number(b.on_path) - Number(a.on_path) || (a.f ?? 999) - (b.f ?? 999));
    arr.forEach((n, idx) => {
      const x = 20 + d * colGap;
      const y = 24 + idx * rowGap;
      pos.set(n.id, { x, y, n });
      if (y + nodeH + 24 > maxH) maxH = y + nodeH + 24;
    });
  }
  const svgW = Math.max(520, 40 + (depths.length) * colGap);

  const edgeSVG = (trace.edges || [])
    .map((e) => {
      const a = pos.get(e.src);
      const b = pos.get(e.dst);
      if (!a || !b) return '';
      const x1 = a.x + nodeW;
      const y1 = a.y + nodeH / 2;
      const x2 = b.x;
      const y2 = b.y + nodeH / 2;
      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2 - 4;
      const shortAct = e.action.length > 20 ? `${e.action.slice(0, 19)}…` : e.action;
      return `
        <path d="M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}" class="as-edge ${e.on_path ? 'as-edge-path' : ''}" />
        ${e.on_path ? `<text x="${mx}" y="${my}" text-anchor="middle" class="as-edge-lbl">${esc(shortAct)}</text>` : ''}
      `;
    })
    .join('');

  const nodeSVG = trace.nodes
    .map((n) => {
      const p = pos.get(n.id);
      if (!p) return '';
      const cls = n.is_goal ? 'as-goal' : n.on_path ? 'as-path' : 'as-explored';
      const fStr = n.f === null || n.f === undefined ? '∞' : Number(n.f).toFixed(1);
      const gStr = Number(n.g ?? 0).toFixed(1);
      const hStr = n.h === null || n.h === undefined ? '∞' : Number(n.h).toFixed(1);
      return `
        <g class="as-node ${cls}" transform="translate(${p.x},${p.y})" data-node-id="${n.id}">
          <rect width="${nodeW}" height="${nodeH}" rx="7" />
          <text x="8" y="16" class="dg-title">S${n.id}${n.is_goal ? ' · GOAL' : ''}</text>
          <text x="8" y="31" class="dg-sub">g=${gStr} h=${hStr} f=${fStr}</text>
        </g>
      `;
    })
    .join('');

  return `<svg class="dg-svg" viewBox="0 0 ${svgW} ${maxH}" width="${svgW}" height="${maxH}">${edgeSVG}${nodeSVG}</svg>`;
}

export function renderPlannerDynamics(
  analysis,
  currentTime,
  rootEl,
  { selectedCallIdx = 0, onSelectCall, onSeekTime } = {}
) {
  if (!rootEl) return;
  if (!analysis) {
    rootEl.innerHTML = '<div class="empty-state">Select an episode</div>';
    return;
  }
  const traces = analysis.planner_traces || [];
  const safeIdx = Math.min(Math.max(0, selectedCallIdx), Math.max(0, traces.length - 1));
  const curTrace = traces[safeIdx] || null;

  const callOptions = traces
    .map(
      (tr, i) =>
        `<option value="${i}" ${i === safeIdx ? 'selected' : ''}>Call #${i} · t=${Number(tr.t).toFixed(1)}s · exp=${tr.expansions} · ${tr.found ? `len=${(tr.plan || []).length}` : 'no plan'}</option>`
    )
    .join('');

  const planStepsHTML = curTrace && (curTrace.plan || []).length
    ? curTrace.plan
        .map(
          (st, i) =>
            `<span class="chip chip-accent mono">${i + 1}. ${esc(st.action)} (${Number(st.cost).toFixed(2)})</span>`
        )
        .join('')
    : '<span class="muted">—</span>';

  const astarBody = curTrace
    ? `
      <div class="as-meta-bar">
        <span class="chip chip-muted mono">h₀=${curTrace.h0 ?? '∞'}</span>
        <span class="chip chip-muted mono">exp=${curTrace.expansions}</span>
        <span class="chip chip-muted mono">acts=${curTrace.n_actions}</span>
        <span class="chip ${curTrace.found ? 'chip-green' : 'chip-red'} mono">${curTrace.found ? 'SOLVED' : 'UNSOLVED'}</span>
        <div class="as-plan-strip">${planStepsHTML}</div>
      </div>
      <div class="as-split">
        <div class="as-tree-scroll">${buildAstarTreeSVG(curTrace)}</div>
        <div class="as-atoms-box">
          <div class="as-atoms-head">Goal Atoms (${(curTrace.goal_atoms || []).length})</div>
          <div class="as-atoms-list mono">${(curTrace.goal_atoms || []).map((a) => `<div class="atom-pill atom-goal">${esc(a)}</div>`).join('') || '—'}</div>
          <div class="as-atoms-head">Initial Atoms (${(curTrace.state_atoms || []).length})</div>
          <div class="as-atoms-list mono">${(curTrace.state_atoms || []).map((a) => `<div class="atom-pill">${esc(a)}</div>`).join('') || '—'}</div>
        </div>
      </div>
    `
    : '<div class="empty-state">No A* trace</div>';

  rootEl.innerHTML = `
    <div class="rv-planner-grid">
      <section class="card rv-panel rv-dyn-panel">
        <div class="card-bar">
          <div class="bar-left">
            <h2>Action-Decision Dynamics Graph</h2>
            <span class="chip chip-muted mono">t=${Number(currentTime || 0).toFixed(2)}s</span>
          </div>
        </div>
        <div class="dg-scroll">${buildDecisionGraphSVG(analysis, currentTime || 0)}</div>
      </section>

      <section class="card rv-panel rv-astar-panel">
        <div class="card-bar">
          <div class="bar-left">
            <h2>A* Search Tree (FF-Relaxation)</h2>
          </div>
          <div class="inspector-controls">
            ${
              traces.length
                ? `<select id="rvAstarCallSelect" class="select-compact">${callOptions}</select>`
                : ''
            }
          </div>
        </div>
        <div class="as-body">${astarBody}</div>
      </section>
    </div>
  `;

  const sel = rootEl.querySelector('#rvAstarCallSelect');
  if (sel && onSelectCall) {
    sel.addEventListener('change', (e) => onSelectCall(Number(e.target.value)));
  }
  rootEl.querySelectorAll('.dg-node[data-seek]').forEach((el) => {
    el.addEventListener('click', () => {
      const t = Number(el.getAttribute('data-seek'));
      if (Number.isFinite(t) && onSeekTime) onSeekTime(t);
    });
  });
}
