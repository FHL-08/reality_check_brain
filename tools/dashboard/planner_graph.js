// RoboView: Inputs, Regex Pipeline, Dynamic Planner Graph, and A* Tree Visualizer

function esc(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function trunc(str, maxLen) {
  const s = String(str ?? '');
  return s.length > maxLen ? `${s.slice(0, maxLen - 1)}…` : s;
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

export function renderInputsAndRegex(
  analysis,
  rootEl,
  { customRegexTrace = null, parseError = null, onParseCustom, onResetCustom, onZoomImage } = {}
) {
  if (!rootEl) return;
  if (!analysis) {
    rootEl.innerHTML = '<div class="empty-state">Select an episode</div>';
    return;
  }
  const rx = customRegexTrace || analysis.regex_trace || {};
  const isCustom = Boolean(customRegexTrace);
  const imgs = analysis.input_images || {};
  const tLabel = analysis.input_images_t != null ? `t=${Number(analysis.input_images_t).toFixed(2)}s` : 'first frame';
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
            <span>${label} · ${esc(tLabel)}</span>
          </div>
          <div class="rv-img-body">
            ${
              url
                ? `<img src="${esc(url)}" alt="${label} input" class="rv-zoomable" data-src="${esc(url)}" data-label="${esc(`${label} · ${tLabel}`)}" />`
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
              <td class="mono rv-wrap-cell">${esc(c.text)}</td>
              <td class="mono rv-wrap-cell">${esc(c.destination || '—')}</td>
              <td class="mono">${esc(c.seat || c.on_kind || '—')}${c.standing ? ' (standing)' : ''}</td>
              <td class="mono rv-wrap-cell">${esc(refsTxt || (c.excluded_kinds || []).join(', ') || '—')}</td>
            </tr>
          `;
        })
        .join('')
    : '<tr><td colspan="6" class="muted">No clauses</td></tr>';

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
    <div class="rv-inputs-scroll">
      <div class="rv-inputs-grid">
        <section class="card rv-panel rv-prompt-panel">
          <div class="card-bar">
            <div class="bar-left">
              <h2>Input Prompt &amp; Regex</h2>
              <span class="chip ${rx.ordered ? 'chip-amber' : 'chip-muted'} mono">${rx.ordered ? 'ORDERED' : 'UNORDERED'}</span>
              ${isCustom ? '<span class="chip chip-accent mono">CUSTOM</span>' : ''}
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
              ${isCustom ? '<button type="button" id="rvRegexResetBtn" class="folder-btn">Reset</button>' : ''}
            </form>
            ${parseError ? `<div class="run-status error">${esc(parseError)}</div>` : ''}
          </div>
        </section>

        <section class="card rv-panel rv-images-panel">
          <div class="card-bar">
            <div class="bar-left">
              <h2>Initial Camera Frames</h2>
              <span class="subtle-badge mono">${esc(tLabel)}</span>
            </div>
          </div>
          <div class="rv-img-grid">${imgCards}</div>
        </section>

        <section class="card rv-panel rv-clauses-panel">
          <div class="card-bar">
            <div class="bar-left">
              <h2>Clause Pipeline</h2>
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
              <h2>Goal Specifications</h2>
            </div>
          </div>
          <div class="rv-goals-list">${goalCards}</div>
        </section>
      </div>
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
  const resetBtn = rootEl.querySelector('#rvRegexResetBtn');
  if (resetBtn && onResetCustom) {
    resetBtn.addEventListener('click', () => onResetCustom());
  }
  rootEl.querySelectorAll('.rv-zoomable').forEach((img) => {
    img.addEventListener('click', () => {
      if (onZoomImage) onZoomImage(img.dataset.src, img.dataset.label);
    });
  });
}

// ---- Dynamic Planner Decision Graph + A* Search Tree ----

export function getActiveActionIndex(analysis, currentTime) {
  const actions = (analysis && analysis.actions) || [];
  let activeIdx = -1;
  for (let i = 0; i < Math.min(actions.length, 16); i++) {
    const t = Number(actions[i].t ?? 0);
    if (t <= currentTime + 0.05) activeIdx = i;
  }
  return activeIdx;
}

function buildDecisionGraphSVG(analysis, currentTime) {
  const rx = analysis.regex_trace || {};
  const goals = rx.goals || [];
  const bindings = analysis.bindings || [];
  const actions = analysis.actions || [];
  const driverEvents = (analysis.driver_events || []).filter(
    (e) => e && e.primitive && e.primitive !== 'swept_clearance'
  );

  // Responsive 5-column layout scaled cleanly to 1120 viewBox width
  const colX = [16, 206, 412, 648, 892];
  const nodeW = [168, 184, 212, 222, 212];
  const rowGap = 62;
  const topPad = 42;

  const nodes = [];
  const edges = [];

  const promptText = analysis.instruction || analysis.task_id || '—';
  nodes.push({
    id: 'prompt',
    col: 0,
    x: colX[0],
    y: topPad,
    w: nodeW[0],
    h: 50,
    title: 'Prompt',
    sub: trunc(promptText, 22),
    full: promptText,
    kind: 'prompt',
    active: false,
    t: analysis.input_images_t ?? 0,
  });

  goals.forEach((g, i) => {
    const id = `goal_${i}`;
    const fullTitle = `G${i}: ${g.part_kind || g.target_class || '?'} → ${g.seat || '?'}`;
    const subTxt = [g.size_selector, g.quantifier !== 'one' ? g.quantifier : '', g.pose].filter(Boolean).join(' · ') || 'regex match';
    nodes.push({
      id,
      col: 1,
      x: colX[1],
      y: topPad + i * rowGap,
      w: nodeW[1],
      h: 50,
      title: trunc(fullTitle, 23),
      sub: trunc(subTxt, 24),
      full: `${fullTitle} (${subTxt})`,
      kind: 'goal',
      active: false,
      t: null,
    });
    edges.push({ from: 'prompt', to: id, kind: 'parse' });
  });

  const maxBind = 14;
  const shownBindings = bindings.slice(0, maxBind);
  const lastBindingForGoal = new Map();
  shownBindings.forEach((b, i) => {
    const id = `bind_${i}`;
    const pCls = typeof b.class_probability === 'number' ? `${Math.round(b.class_probability * 100)}%` : '—';
    const ex = typeof b.existence === 'number' ? `ex ${b.existence.toFixed(2)}` : '';
    const rebound = b.rebound_from ? `rebind←${b.rebound_from}` : '';
    const fullTitle = `${b.object_id || '?'} (${b.target_class || '?'})`;
    const subTxt = `${b.seat || '?'} · ${pCls} ${ex} ${rebound}`.trim();
    nodes.push({
      id,
      col: 2,
      x: colX[2],
      y: topPad + i * rowGap,
      w: nodeW[2],
      h: 50,
      title: trunc(fullTitle, 25),
      sub: trunc(subTxt, 28),
      full: `${fullTitle} → ${subTxt}`,
      kind: b.rebound_from ? 'rebind' : 'binding',
      active: false,
      t: null,
    });
    const gId = `goal_${b.goal_index ?? 0}`;
    if (nodes.some((n) => n.id === gId)) {
      edges.push({ from: gId, to: id, kind: b.rebound_from ? 'rebind' : 'bind' });
    }
    lastBindingForGoal.set(b.goal_index ?? 0, id);
  });

  const maxAct = 16;
  const shownActions = actions.slice(0, maxAct);
  const activeActionIdx = getActiveActionIndex(analysis, currentTime);
  shownActions.forEach((a, i) => {
    const id = `act_${i}`;
    const label = String(a.action || '?');
    const isOk = a.result === 'done';
    const tVal = typeof a.t === 'number' ? a.t : null;
    const subTxt = `${tVal != null ? `t=${tVal.toFixed(1)}s · ` : ''}${a.result || '—'}`;
    nodes.push({
      id,
      col: 3,
      x: colX[3],
      y: topPad + i * rowGap,
      w: nodeW[3],
      h: 50,
      title: trunc(label, 26),
      sub: trunc(subTxt, 28),
      full: `${label} (${subTxt})`,
      kind: isOk ? 'ok' : 'fail',
      active: i === activeActionIdx,
      actionIdx: i,
      t: tVal,
    });
    const mGoal = label.match(/goal\[(\d+)\]/);
    if (mGoal && lastBindingForGoal.has(Number(mGoal[1]))) {
      edges.push({ from: lastBindingForGoal.get(Number(mGoal[1])), to: id, kind: 'plan' });
    } else if (i > 0) {
      edges.push({ from: `act_${i - 1}`, to: id, kind: isOk ? 'plan' : 'replan' });
    } else if (shownBindings.length > 0) {
      edges.push({ from: 'bind_0', to: id, kind: 'plan' });
    }
  });

  const maxSk = 16;
  const shownSkills = driverEvents.slice(0, maxSk);
  shownSkills.forEach((ev, i) => {
    const id = `sk_${i}`;
    const ok = ev.ok === true || (ev.ok == null && !ev.failure);
    const fullTitle = `${ev.primitive || '?'}${ev.part ? `(${ev.part})` : ''}`;
    const tVal = typeof ev.t === 'number' ? ev.t : null;
    const subTxt = `${tVal != null ? `t=${tVal.toFixed(1)}s · ` : ''}${ev.failure ? String(ev.failure) : ev.seat ? ev.seat : ok ? 'ok' : 'fail'}`;
    nodes.push({
      id,
      col: 4,
      x: colX[4],
      y: topPad + i * rowGap,
      w: nodeW[4],
      h: 50,
      title: trunc(fullTitle, 25),
      sub: trunc(subTxt, 28),
      full: `${fullTitle} · ${subTxt}`,
      kind: ok ? 'ok' : 'fail',
      active: false,
      t: tVal,
    });
    // Link skill to planner action strictly by recorded temporal window (no invented spread)
    if (tVal != null && shownActions.length > 0) {
      let matchedAct = -1;
      for (let ai = 0; ai < shownActions.length; ai++) {
        const at = shownActions[ai].t;
        if (typeof at === 'number' && at <= tVal + 0.05) {
          matchedAct = ai;
        }
      }
      if (matchedAct >= 0) {
        edges.push({ from: `act_${matchedAct}`, to: id, kind: ok ? 'exec' : 'fail' });
      }
    }
  });

  const maxRows = Math.max(1, goals.length, shownBindings.length, shownActions.length, shownSkills.length);
  const svgW = 1120;
  const svgH = Math.max(150, topPad + maxRows * rowGap + 24);
  const nodeMap = new Map(nodes.map((n) => [n.id, n]));

  const colMeta = [
    { lbl: 'Prompt', truncCount: 0 },
    { lbl: 'Regex Goals', truncCount: 0 },
    { lbl: 'Bindings', truncCount: Math.max(0, bindings.length - maxBind) },
    { lbl: 'Planner Actions', truncCount: Math.max(0, actions.length - maxAct) },
    { lbl: 'Skill Executions', truncCount: Math.max(0, driverEvents.length - maxSk) },
  ];

  const headers = colMeta
    .map(
      (c, idx) =>
        `<text x="${colX[idx] + 2}" y="22" class="dg-col-header">${esc(c.lbl)}${c.truncCount > 0 ? ` (+${c.truncCount})` : ''}</text>`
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
      const dx = Math.max(22, (x2 - x1) * 0.45);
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
      const actAttr = n.actionIdx !== undefined ? `data-action-idx="${n.actionIdx}"` : '';
      return `
        <g class="dg-node dg-kind-${esc(n.kind)} ${n.active ? 'dg-active' : ''}" transform="translate(${n.x},${n.y})" ${seekAttr} ${actAttr}>
          <title>${esc(n.full)}</title>
          <rect width="${n.w}" height="${n.h}" rx="7" />
          <text x="10" y="20" class="dg-title">${esc(n.title)}</text>
          <text x="10" y="38" class="dg-sub">${esc(n.sub)}</text>
        </g>
      `;
    })
    .join('');

  return `<svg class="dg-svg dg-svg-fluid" viewBox="0 0 ${svgW} ${svgH}">${headers}${edgeSVG}${nodeSVG}</svg>`;
}

function buildAstarTreeSVG(trace) {
  if (!trace || !trace.nodes || !trace.nodes.length) {
    return '<div class="empty-state">No expansion nodes</div>';
  }
  const byDepth = new Map();
  for (const n of trace.nodes) {
    const d = Number(n.depth || 0);
    if (!byDepth.has(d)) byDepth.set(d, []);
    byDepth.get(d).push(n);
  }
  const depths = [...byDepth.keys()].sort((a, b) => a - b);
  const colGap = 236;
  const rowGap = 68;
  const nodeW = 204;
  const nodeH = 54;
  const pos = new Map();
  let maxH = 160;
  for (const d of depths) {
    const arr = byDepth.get(d);
    arr.sort((a, b) => Number(b.on_path) - Number(a.on_path) || (a.f ?? 999) - (b.f ?? 999));
    arr.forEach((n, idx) => {
      const x = 16 + d * colGap;
      const y = 18 + idx * rowGap;
      pos.set(n.id, { x, y, n });
      if (y + nodeH + 20 > maxH) maxH = y + nodeH + 20;
    });
  }
  const svgW = Math.max(520, 32 + depths.length * colGap);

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
      return `<path d="M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}" class="as-edge ${e.on_path ? 'as-edge-path' : ''}"><title>${esc(e.action)} (cost ${e.cost})</title></path>`;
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
      const actionHdr = n.id === 0 ? 'S0 · Start' : n.via_action ? trunc(n.via_action, 24) : `S${n.id}`;
      const addedTxt = (n.added || []).length ? `+${n.added[0]}` : '';
      const subLine = n.is_goal
        ? `GOAL · g=${gStr} h=${hStr} f=${fStr}`
        : addedTxt
          ? trunc(`${addedTxt} · f=${fStr}`, 26)
          : `g=${gStr} h=${hStr} f=${fStr}`;
      const tip = [
        `S${n.id}${n.is_goal ? ' (GOAL)' : ''}`,
        n.via_action ? `Action: ${n.via_action}` : 'Initial state',
        `g=${gStr}, h=${hStr}, f=${fStr}`,
        (n.added || []).length ? `Added: ${n.added.join(', ')}` : '',
        (n.deleted || []).length ? `Deleted: ${n.deleted.join(', ')}` : '',
      ]
        .filter(Boolean)
        .join('\n');
      return `
        <g class="as-node ${cls}" transform="translate(${p.x},${p.y})" data-node-id="${n.id}">
          <title>${esc(tip)}</title>
          <rect width="${nodeW}" height="${nodeH}" rx="7" />
          <text x="9" y="21" class="dg-title">${esc(actionHdr)}</text>
          <text x="9" y="40" class="dg-sub">${esc(subLine)}</text>
        </g>
      `;
    })
    .join('');

  return `<svg class="dg-svg" viewBox="0 0 ${svgW} ${maxH}" width="${svgW}" height="${maxH}">${edgeSVG}${nodeSVG}</svg>`;
}

export function updatePlannerActiveTime(analysis, currentTime, rootEl) {
  if (!rootEl || !analysis) return;
  const chip = rootEl.querySelector('#rvPlannerTimeChip');
  if (chip) chip.textContent = `t=${Number(currentTime || 0).toFixed(2)}s`;
  const activeIdx = getActiveActionIndex(analysis, currentTime || 0);
  rootEl.querySelectorAll('.dg-node[data-action-idx]').forEach((el) => {
    const idx = Number(el.getAttribute('data-action-idx'));
    el.classList.toggle('dg-active', idx === activeIdx);
  });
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
  const hasTraces = traces.length > 0;
  const safeIdx = Math.min(Math.max(0, selectedCallIdx), Math.max(0, traces.length - 1));
  const curTrace = hasTraces ? traces[safeIdx] : null;

  const callOptions = traces
    .map(
      (tr, i) =>
        `<option value="${i}" ${i === safeIdx ? 'selected' : ''}>Call #${i} · t=${Number(tr.t).toFixed(1)}s · exp=${tr.expansions} · ${tr.found ? `${(tr.plan || []).length} steps` : 'no plan'}</option>`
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

  const astarSection = hasTraces
    ? `
      <section class="card rv-panel rv-astar-panel">
        <div class="card-bar">
          <div class="bar-left">
            <h2>A* Search Tree</h2>
            <span class="chip chip-muted mono">h₀=${curTrace.h0 ?? '∞'}</span>
            <span class="chip chip-muted mono">exp=${curTrace.expansions}</span>
            <span class="chip chip-muted mono">acts=${curTrace.n_actions}</span>
            <span class="chip ${curTrace.found ? 'chip-green' : 'chip-red'} mono">${curTrace.found ? 'SOLVED' : 'UNSOLVED'}</span>
          </div>
          <div class="inspector-controls">
            <select id="rvAstarCallSelect" class="select-compact" aria-label="A* planner call">${callOptions}</select>
          </div>
        </div>
        <div class="as-plan-strip">${planStepsHTML}</div>
        <div class="as-split">
          <div class="as-tree-scroll">${buildAstarTreeSVG(curTrace)}</div>
          <div class="as-atoms-box">
            <div class="as-atoms-head">Goal Atoms (${(curTrace.goal_atoms || []).length})</div>
            <div class="as-atoms-list mono">${(curTrace.goal_atoms || []).map((a) => `<div class="atom-pill atom-goal">${esc(a)}</div>`).join('') || '—'}</div>
            <div class="as-atoms-head">Initial Atoms (${(curTrace.state_atoms || []).length})</div>
            <div class="as-atoms-list mono">${(curTrace.state_atoms || []).map((a) => `<div class="atom-pill">${esc(a)}</div>`).join('') || '—'}</div>
          </div>
        </div>
      </section>
    `
    : `
      <section class="card rv-panel rv-astar-collapsed">
        <div class="card-bar">
          <div class="bar-left">
            <h2>A* Search Tree</h2>
            <span class="chip chip-muted mono">Planner not invoked</span>
          </div>
        </div>
      </section>
    `;

  rootEl.innerHTML = `
    <div class="rv-planner-grid ${hasTraces ? '' : 'rv-planner-no-astar'}">
      <section class="card rv-panel rv-dyn-panel">
        <div class="card-bar">
          <div class="bar-left">
            <h2>Action-Decision Graph</h2>
            <span class="chip chip-muted mono" id="rvPlannerTimeChip">t=${Number(currentTime || 0).toFixed(2)}s</span>
          </div>
        </div>
        <div class="dg-scroll">${buildDecisionGraphSVG(analysis, currentTime || 0)}</div>
      </section>
      ${astarSection}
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
