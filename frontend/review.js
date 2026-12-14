// Thoát ký tự HTML đặc biệt để ngăn chặn lỗ hổng XSS khi dựng DOM động
function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

import { Chess } from 'https://cdn.jsdelivr.net/npm/chess.js@1.0.0-beta.8/+esm';
import { Chessground } from 'https://cdn.jsdelivr.net/npm/chessground@9.2.1/+esm';

const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

const REV_ICONS = {
  play: '<svg class="ui-icon" viewBox="0 0 24 24"><polygon points="6 4 20 12 6 20 6 4"/></svg>',
  pause: '<svg class="ui-icon" viewBox="0 0 24 24"><rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/></svg>',
};

const CLS_TOOLTIPS = {
  Best: 'Tối ưu — nước đi mạnh nhất hoặc gần như hoàn hảo (mất ≤ 15 cp)',
  Good: 'Tốt — nước đi hợp lý, giữ vững thế trận (mất 16–50 cp)',
  Inaccuracy: 'Thiếu chính xác — hơi yếu, mất một phần lợi thế (mất 51–100 cp)',
  Mistake: 'Sai lầm — lỗi rõ rệt làm xoay chuyển thế cờ (mất 101–250 cp)',
  Blunder: 'Sai lầm nghiêm trọng — mất quân hoặc thua thế rõ rệt (mất > 250 cp)',
};

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function formatEval(evalCp, mateIn) {
  if (mateIn !== null && mateIn !== undefined) {
    return `${mateIn > 0 ? '' : '-'}M${Math.abs(mateIn)}`;
  }
  const pawns = (evalCp || 0) / 100;
  return `${pawns >= 0 ? '+' : ''}${pawns.toFixed(1)}`;
}

function evalToWhitePct(evalCp, mateIn) {
  if (mateIn !== null && mateIn !== undefined) {
    return mateIn > 0 ? 97 : 3;
  }
  const clamped = clamp(evalCp || 0, -600, 600);
  return 50 + (clamped / 600) * 45;
}

export function initReviewModule({ showToast, switchView, onGoLobby }) {
  const elLoading = document.getElementById('review-loading');
  const elEmpty = document.getElementById('review-empty');
  const elContent = document.getElementById('review-content');
  const elBoard = document.getElementById('review-board');
  const elEvalWhite = document.getElementById('review-eval-white');
  const elEvalLabel = document.getElementById('review-eval-label');
  const elStepLabel = document.getElementById('rev-step-label');
  const elChart = document.getElementById('review-eval-chart');
  const elWhiteSide = document.getElementById('rev-white-side');
  const elBlackSide = document.getElementById('rev-black-side');
  const elWhiteAcc = document.getElementById('rev-white-acc');
  const elBlackAcc = document.getElementById('rev-black-acc');
  const elAutoPlay = document.getElementById('rev-autoplay');
  const elSpeed = document.getElementById('rev-speed');
  const elWhiteAcpl = document.getElementById('rev-white-acpl');
  const elBlackAcpl = document.getElementById('rev-black-acpl');
  const elWhiteCounts = document.getElementById('rev-white-counts');
  const elBlackCounts = document.getElementById('rev-black-counts');
  const elInspMove = document.getElementById('rev-insp-move');
  const elInspBadge = document.getElementById('rev-insp-badge');
  const elInspBody = document.getElementById('rev-insp-body');
  const elMovesTbody = document.getElementById('review-moves-tbody');

  let cg = null;
  let report = null;
  let currentPly = 0;
  let orientation = 'white';
  let currentHeaders = {};
  let autoPlayTimer = null;
  if (elAutoPlay) elAutoPlay.innerHTML = `${REV_ICONS.play}<span>Play</span>`;

  function stopAutoPlay() {
    if (autoPlayTimer) {
      clearInterval(autoPlayTimer);
      autoPlayTimer = null;
    }
    if (elAutoPlay) {
      elAutoPlay.innerHTML = `${REV_ICONS.play}<span>Play</span>`;
      elAutoPlay.classList.remove('btn-hint-on');
    }
  }

  function startAutoPlay() {
    if (!report || !report.plies?.length) return;
    stopAutoPlay();
    if (currentPly >= report.plies.length) goToPly(0);
    const delayMs = Number(elSpeed?.value) || 2500;
    elAutoPlay.innerHTML = `${REV_ICONS.pause}<span>Pause</span>`;
    elAutoPlay.classList.add('btn-hint-on');
    autoPlayTimer = setInterval(() => {
      const revVisible = document.getElementById('view-review')?.classList.contains('active');
      if (!revVisible || !report || currentPly >= report.plies.length) {
        stopAutoPlay();
        return;
      }
      goToPly(currentPly + 1);
      if (currentPly >= report.plies.length) stopAutoPlay();
    }, delayMs);
  }

  function formatSideTitle(baseLabel, name) {
    const clean = (name || '').trim();
    if (!clean || clean === '?' || clean === baseLabel) return baseLabel;
    return `${baseLabel} · ${clean}`;
  }

  function renderReviewCoords() {
    const rEl = document.getElementById('review-coord-ranks');
    const fEl = document.getElementById('review-coord-files');
    if (!rEl || !fEl) return;
    const ranks = orientation === 'black' ? ['1','2','3','4','5','6','7','8'] : ['8','7','6','5','4','3','2','1'];
    const files = orientation === 'black' ? ['h','g','f','e','d','c','b','a'] : ['a','b','c','d','e','f','g','h'];
    rEl.innerHTML = ranks.map((r) => `<span>${r}</span>`).join('');
    fEl.innerHTML = files.map((f) => `<span>${f}</span>`).join('');
  }

  function ensureBoard() {
    if (!cg) {
      cg = Chessground(elBoard, {
        fen: START_FEN,
        orientation,
        viewOnly: true,
        coordinates: false,
        animation: { enabled: true, duration: 150 },
        drawable: { enabled: false, visible: true },
      });
    }
  }

  function renderCounts(container, counts) {
    container.innerHTML = '';
    const order = ['Best', 'Good', 'Inaccuracy', 'Mistake', 'Blunder'];
    for (const key of order) {
      const n = counts?.[key] ?? 0;
      const chip = document.createElement('span');
      chip.className = `cnt-chip cls-${key}`;
      chip.textContent = `${key}: ${n}`;
      chip.title = CLS_TOOLTIPS[key] || '';
      chip.style.cursor = 'help';
      container.appendChild(chip);
    }
  }

  function renderEvalChart() {
    if (!report) return;
    const plies = report.plies || [];
    const W = 440;
    const H = 108;
    const padL = 28;
    const padR = 6;
    const padT = 8;
    const padB = 18;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const midY = padT + plotH / 2;
    const n = Math.max(plies.length, 1);

    const points = [{ x: padL, y: midY }];
    plies.forEach((p, idx) => {
      const x = padL + ((idx + 1) / n) * plotW;
      const pct = evalToWhitePct(p.eval_cp, p.mate_in);
      const y = padT + plotH - (pct / 100) * plotH;
      points.push({ x, y });
    });

    const lineD = points.map((pt, i) => `${i === 0 ? 'M' : 'L'}${pt.x.toFixed(1)},${pt.y.toFixed(1)}`).join(' ');
    const areaD = `${lineD} L${(padL + plotW).toFixed(1)},${(padT + plotH).toFixed(1)} L${padL},${(padT + plotH).toFixed(1)} Z`;
    const curPt = points[clamp(currentPly, 0, points.length - 1)];

    const totalMoves = Math.max(1, Math.ceil(plies.length / 2));
    const tickCount = Math.min(5, totalMoves);
    let ticksSvg = '';
    for (let t = 0; t <= tickCount; t++) {
      const ratio = tickCount === 0 ? 0 : t / tickCount;
      const tx = padL + ratio * plotW;
      const moveNum = Math.max(1, Math.round(ratio * totalMoves));
      const anchor = t === 0 ? 'start' : t === tickCount ? 'end' : 'middle';
      ticksSvg += `<text x="${tx.toFixed(1)}" y="${H - 4}" fill="#8e877e" font-size="9" font-family="JetBrains Mono, monospace" text-anchor="${anchor}">${moveNum}</text>`;
    }

    elChart.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" id="eval-svg">
        <rect x="0" y="0" width="${W}" height="${H}" fill="#1a1815" />
        <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="#1f1d19" />
        <path d="${areaD}" fill="rgba(240, 236, 228, 0.22)" />
        <line x1="${padL}" y1="${midY.toFixed(1)}" x2="${padL + plotW}" y2="${midY.toFixed(1)}" stroke="#665f55" stroke-dasharray="3,3" stroke-width="1" />
        <path d="${lineD}" fill="none" stroke="#f0ece4" stroke-width="1.8" />
        <line x1="${curPt.x.toFixed(1)}" y1="${padT}" x2="${curPt.x.toFixed(1)}" y2="${padT + plotH}" stroke="#81b64c" stroke-width="1.6" />
        <circle cx="${curPt.x.toFixed(1)}" cy="${curPt.y.toFixed(1)}" r="3.6" fill="#81b64c" stroke="#fff" stroke-width="1.1" />
        <text x="${padL - 4}" y="${padT + 8}" fill="#d8d2c8" font-size="8.5" font-family="Inter, sans-serif" font-weight="600" text-anchor="end">W</text>
        <text x="${padL - 4}" y="${midY + 3}" fill="#8e877e" font-size="8.5" font-family="JetBrains Mono, monospace" text-anchor="end">0</text>
        <text x="${padL - 4}" y="${padT + plotH - 1}" fill="#8e877e" font-size="8.5" font-family="Inter, sans-serif" font-weight="600" text-anchor="end">B</text>
        ${ticksSvg}
      </svg>
    `;

    const svg = elChart.querySelector('#eval-svg');
    if (svg) {
      svg.addEventListener('click', (ev) => {
        const rect = svg.getBoundingClientRect();
        const relX = ((ev.clientX - rect.left) / Math.max(rect.width, 1)) * W;
        const ratio = clamp((relX - padL) / Math.max(plotW, 1), 0, 1);
        stopAutoPlay(); goToPly(Math.round(ratio * plies.length));
      });
    }
  }

  function renderMovesTable() {
    elMovesTbody.innerHTML = '';
    const plies = report?.plies || [];
    for (let i = 0; i < plies.length; i += 2) {
      const moveNum = Math.floor(i / 2) + 1;
      const wPly = plies[i];
      const bPly = plies[i + 1] || null;
      const tr = document.createElement('tr');

      const tdNum = document.createElement('td');
      tdNum.className = 'move-num';
      tdNum.textContent = `${moveNum}.`;
      tr.appendChild(tdNum);

      const makeCell = (plyObj, plyIdx) => {
        const td = document.createElement('td');
        if (plyObj) {
          const btn = document.createElement('button');
          btn.className = 'move-cell-btn';
          btn.dataset.ply = String(plyIdx);
          btn.innerHTML = `<span>${escapeHtml(plyObj.san)}</span><span class="rev-dot dot-${escapeHtml(plyObj.classification)}" title="${escapeHtml(plyObj.classification)}"></span>`;
          btn.addEventListener('click', () => { stopAutoPlay(); goToPly(plyIdx); });
          td.appendChild(btn);
        }
        return td;
      };

      tr.appendChild(makeCell(wPly, i + 1));
      tr.appendChild(makeCell(bPly, i + 2));
      elMovesTbody.appendChild(tr);
    }
  }

  function goToPly(plyIdx) {
    if (!report) return;
    const plies = report.plies || [];
    currentPly = clamp(plyIdx, 0, plies.length);
    ensureBoard();
    renderReviewCoords();

    elStepLabel.textContent = `${currentPly} / ${plies.length}`;

    elMovesTbody.querySelectorAll('.move-cell-btn').forEach((btn) => {
      const active = Number(btn.dataset.ply) === currentPly;
      btn.classList.toggle('viewing', active);
      if (active) btn.scrollIntoView({ block: 'nearest' });
    });

    if (currentPly === 0) {
      cg.set({
        fen: START_FEN,
        orientation,
        lastMove: undefined,
        drawable: { autoShapes: [] },
      });
      elEvalWhite.style.height = '50%';
      elEvalLabel.textContent = '0.0';
      elEvalLabel.classList.remove('eval-top');
      const inspCard0 = document.getElementById('rev-inspector');
      if (inspCard0) inspCard0.className = 'panel-card inspector-card';
      elInspMove.textContent = 'Thế cờ ban đầu';
      elInspBadge.className = 'cls-badge hidden';
      elInspBody.textContent = 'Nhấn nút ▶ hoặc phím mũi tên phải (→) để duyệt từng nước.';
      renderEvalChart();
      return;
    }

    const p = plies[currentPly - 1];
    const fromSq = p.uci.slice(0, 2);
    const toSq = p.uci.slice(2, 4);

    const shapes = [];
    if (p.best_uci && p.best_uci.length >= 4) {
      shapes.push({ orig: p.best_uci.slice(0, 2), dest: p.best_uci.slice(2, 4), brush: 'green' });
    }
    if (p.best_uci && p.best_uci !== p.uci && ['Inaccuracy', 'Mistake', 'Blunder'].includes(p.classification)) {
      shapes.push({ orig: fromSq, dest: toSq, brush: p.classification === 'Blunder' ? 'red' : 'yellow' });
    }

    cg.set({
      fen: p.fen_after,
      orientation,
      lastMove: [fromSq, toSq],
      drawable: { autoShapes: shapes },
    });

    const pct = evalToWhitePct(p.eval_cp, p.mate_in);
    elEvalWhite.style.height = `${pct.toFixed(1)}%`;
    elEvalLabel.textContent = formatEval(p.eval_cp, p.mate_in);
    const blackAdv = pct < 50;
    elEvalLabel.classList.toggle('eval-top', blackAdv);

    const baseSide = p.side === 'white' ? 'Trắng' : 'Đen';
    const rawName = (p.side === 'white' ? currentHeaders.White : currentHeaders.Black) || '';
    const sideTag = rawName && rawName !== '?' && rawName !== baseSide ? rawName : baseSide;
    const moveLabel = p.side === 'white' ? `${p.move_number}. ${p.san}` : `${p.move_number}... ${p.san}`;
    elInspMove.textContent = `${moveLabel} · ${sideTag}`;
    elInspBadge.className = `cls-badge cls-${p.classification}`;
    elInspBadge.textContent = p.classification;
    elInspBadge.title = CLS_TOOLTIPS[p.classification] || '';
    elInspBadge.style.cursor = 'help';
    const inspCard = document.getElementById('rev-inspector');
    if (inspCard) inspCard.className = `panel-card inspector-card accent-${p.classification}`;

    const evalStr = formatEval(p.eval_cp, p.mate_in);
    const hasBetterMove = Boolean(p.best_san && p.best_uci && p.best_uci !== p.uci);
    const bestLine = hasBetterMove
      ? `<div class="review-best-line">Nước đi tối ưu: <strong class="mono">${escapeHtml(p.best_san)}</strong></div>`
      : '';
    elInspBody.innerHTML = `<div>Đánh giá: <strong class="mono">${escapeHtml(evalStr)}</strong> · Mất điểm: <strong class="mono">${escapeHtml(p.cpl)} cp</strong> · Chính xác: <strong class="mono">${escapeHtml(p.accuracy)}%</strong></div>${bestLine}`;

    renderEvalChart();
  }

  // Xuất biên bản PGN bằng hộp thoại chọn thư mục (File System Access API) hoặc tải mặc định của trình duyệt
  async function exportPgn() {
    if (!report || !report.plies?.length) {
      showToast('Không có dữ liệu nước đi để xuất PGN.');
      return;
    }
    const chess = new Chess();
    for (const p of report.plies) {
      try {
        chess.move({
          from: p.uci.slice(0, 2),
          to: p.uci.slice(2, 4),
          promotion: p.uci.length > 4 ? p.uci[4] : undefined,
        });
      } catch {
        break;
      }
    }
    chess.header(
      'Event', currentHeaders.Event || 'ChessLLM Arena',
      'White', currentHeaders.White || 'Trắng',
      'Black', currentHeaders.Black || 'Đen',
      'Result', currentHeaders.Result || '*'
    );
    const pgnContent = chess.pgn();
    const suggestedName = `chessllm_game_${Date.now()}.pgn`;

    if (typeof window.showSaveFilePicker === 'function') {
      try {
        const handle = await window.showSaveFilePicker({
          suggestedName,
          types: [{ description: 'Portable Game Notation (.pgn)', accept: { 'application/x-chess-pgn': ['.pgn'] } }],
        });
        const writable = await handle.createWritable();
        await writable.write(pgnContent);
        await writable.close();
        showToast('Đã lưu file .pgn thành công!');
        return;
      } catch (err) {
        if (err && err.name === 'AbortError') return;
      }
    }

    const blob = new Blob([pgnContent], { type: 'application/x-chess-pgn;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = suggestedName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast('Đã tải xuống file .pgn!');
  }

  async function analyzePayload({ moves = null, pgn = null, gameId = null, headers = {}, orientation: prefOrientation = 'white' }) {
    orientation = prefOrientation === 'black' ? 'black' : 'white';
    stopAutoPlay();
    switchView('review');
    currentHeaders = headers || {};
    elEmpty.classList.add('hidden');
    elContent.classList.add('hidden');
    elLoading.classList.remove('hidden');

    try {
      const body = { depth: 12, time_per_move: 0.05, with_llm: false };
      if (gameId) body.game_id = gameId;
      if (pgn) body.pgn = pgn;
      else if (moves) body.moves = moves;

      const resp = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || 'Phân tích thất bại.');

      report = data;
      if (data.headers) currentHeaders = { ...currentHeaders, ...data.headers };

      elLoading.classList.add('hidden');
      elContent.classList.remove('hidden');

      const escSide = (s) => escapeHtml(s);
      if (elWhiteSide) elWhiteSide.innerHTML = `<svg class="piece-ico piece-ico-w" viewBox="2.5 4 19 18.5" aria-hidden="true"><path d="M5 17h14l1.5-8.5-4.3 3L12 5.5 7.8 11.5l-4.3-3L5 17z"/><rect x="5" y="18.8" width="14" height="2.4" rx="1"/></svg><span>${escSide(formatSideTitle('Trắng', currentHeaders.White))}</span>`;
      if (elBlackSide) elBlackSide.innerHTML = `<svg class="piece-ico piece-ico-b" viewBox="2.5 4 19 18.5" aria-hidden="true"><path d="M5 17h14l1.5-8.5-4.3 3L12 5.5 7.8 11.5l-4.3-3L5 17z"/><rect x="5" y="18.8" width="14" height="2.4" rx="1"/></svg><span>${escSide(formatSideTitle('Đen', currentHeaders.Black))}</span>`;
      const ws = data.summary?.white || {};
      const bs = data.summary?.black || {};
      elWhiteAcc.textContent = `${ws.accuracy ?? '--'}%`;
      elBlackAcc.textContent = `${bs.accuracy ?? '--'}%`;
      elWhiteAcpl.textContent = `ACPL: ${ws.acpl ?? '--'}`;
      elBlackAcpl.textContent = `ACPL: ${bs.acpl ?? '--'}`;
      renderCounts(elWhiteCounts, ws.counts);
      renderCounts(elBlackCounts, bs.counts);

      renderMovesTable();
      goToPly(0);
    } catch (err) {
      elLoading.classList.add('hidden');
      elEmpty.classList.remove('hidden');
      showToast(`Lỗi phân tích: ${err.message}`);
    }
  }

  document.getElementById('rev-first').addEventListener('click', () => { stopAutoPlay(); goToPly(0); });
  document.getElementById('rev-prev').addEventListener('click', () => { stopAutoPlay(); goToPly(currentPly - 1); });
  document.getElementById('rev-next').addEventListener('click', () => { stopAutoPlay(); goToPly(currentPly + 1); });
  document.getElementById('rev-last').addEventListener('click', () => { stopAutoPlay(); goToPly(report?.plies?.length || 0); });
  elAutoPlay.addEventListener('click', () => {
    if (autoPlayTimer) stopAutoPlay();
    else startAutoPlay();
  });
  elSpeed.addEventListener('change', () => {
    if (autoPlayTimer) startAutoPlay();
  });
  document.getElementById('rev-export-pgn').addEventListener('click', exportPgn);
  document.getElementById('btn-review-to-lobby').addEventListener('click', () => {
    if (onGoLobby) onGoLobby();
    else switchView('lobby');
  });

  window.addEventListener('keydown', (ev) => {
    const revView = document.getElementById('view-review');
    if (!revView.classList.contains('active') || !report) return;
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;

    if (ev.key === 'ArrowLeft') { ev.preventDefault(); goToPly(currentPly - 1); }
    else if (ev.key === 'ArrowRight') { ev.preventDefault(); goToPly(currentPly + 1); }
    else if (ev.key === 'Home') { ev.preventDefault(); goToPly(0); }
    else if (ev.key === 'End') { ev.preventDefault(); goToPly(report.plies?.length || 0); }
  });

  return { analyzePayload, hasReport: () => Boolean(report), stopAutoPlay };
}
