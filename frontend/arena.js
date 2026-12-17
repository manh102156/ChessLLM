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
import { initReviewModule } from '/static/review.js';

const ICONS = {
  pause: '<svg class="ui-icon" viewBox="0 0 24 24"><rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/></svg>',
  play: '<svg class="ui-icon" viewBox="0 0 24 24"><polygon points="6 4 20 12 6 20 6 4"/></svg>',
  close: '<svg class="ui-icon" viewBox="0 0 24 24"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>',
};

const PIECE_VAL = { p: 1, n: 3, b: 3, r: 5, q: 9 };
const START_COUNTS = { p: 8, n: 2, b: 2, r: 2, q: 1 };
const PIECE_ROLE = { q: 'queen', r: 'rook', b: 'bishop', n: 'knight', p: 'pawn' };

const HINT_DELAY_BY_TC = {
  blitz: 3,
  rapid: 6,
  standard: 10,
};

function getHintDelaySec() {
  return HINT_DELAY_BY_TC[app.timeControlId] ?? 5;
}

const TERMINATION_VI = {
  checkmate: 'Chiếu hết',
  stalemate: 'Hòa Pat (Stalemate)',
  threefold_repetition: 'Hòa lặp lại thế cờ 3 lần',
  insufficient_material: 'Hòa không đủ lực chiếu hết',
  fifty_moves: 'Hòa luật 50 nước',
  fifty_move_rule: 'Hòa luật 50 nước',
  timeout: 'Hết thời gian',
  resign: 'Đầu hàng',
  draw_agreement: 'Thỏa thuận hòa',
  abandonment: 'Đối thủ rời phòng quá 30 giây',
};

function formatClock(sec) {
  const s = Math.max(0, Math.ceil(sec));
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${String(m).padStart(2, '0')}:${String(r).padStart(2, '0')}`;
}

function showToast(msg, ms = 3000) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add('hidden'), ms);
}

function computeCaptured(chess) {
  const curW = { p: 0, n: 0, b: 0, r: 0, q: 0 };
  const curB = { p: 0, n: 0, b: 0, r: 0, q: 0 };
  let matW = 0;
  let matB = 0;

  for (const row of chess.board()) {
    for (const sq of row) {
      if (!sq || sq.type === 'k') continue;
      if (sq.color === 'w') { curW[sq.type] += 1; matW += PIECE_VAL[sq.type]; }
      else { curB[sq.type] += 1; matB += PIECE_VAL[sq.type]; }
    }
  }

  const capByWhite = [];
  const capByBlack = [];
  for (const t of ['q', 'r', 'b', 'n', 'p']) {
    const lostB = Math.max(0, START_COUNTS[t] - curB[t]);
    const lostW = Math.max(0, START_COUNTS[t] - curW[t]);
    for (let i = 0; i < lostB; i++) capByWhite.push(PIECE_ROLE[t]);
    for (let i = 0; i < lostW; i++) capByBlack.push(PIECE_ROLE[t]);
  }
  return { capByWhite, capByBlack, diffWhite: matW - matB, diffBlack: matB - matW };
}

function getLegalDests(chess) {
  const dests = new Map();
  for (const m of chess.moves({ verbose: true })) {
    if (!dests.has(m.from)) dests.set(m.from, []);
    dests.get(m.from).push(m.to);
  }
  return dests;
}

function isPromotionMove(chess, orig, dest) {
  const piece = chess.get(orig);
  if (!piece || piece.type !== 'p') return false;
  return (piece.color === 'w' && dest[1] === '8') || (piece.color === 'b' && dest[1] === '1');
}

// TRẠNG THÁI ỨNG DỤNG
const app = {
  meta: { difficulties: [], time_controls: [], ai_time_controls: [] },
  lobby: {
    aiDifficulty: 'club',
    aiTimeControl: 'blitz',
    aiColor: 'white',
    aiHintsEnabled: true,
    pvpTimeControl: 'blitz',
    pvpColor: 'white',
  },
  scores: {
    ai: [0, 0],
    pvp: [0, 0],
    sf_vs_llm: [0, 0],
  },
  mode: null,
  chess: new Chess(),
  cg: null,
  orientation: 'white',
  playerColor: 'white',
  movesUci: [],
  movesSan: [],
  viewedPly: null,
  currentHints: [],
  selectedHintIdx: null,
  hintsActive: false,
  hintCountdown: 0,
  hintTimer: null,
  hintFetching: false,
  hintRunId: 0,
  clocks: { white: 180, black: 180 },
  initialSec: 180,
  incrementSec: 2,
  isUnlimited: false,
  timeControlId: 'blitz',
  timeControlLabel: 'Blitz 3+2',
  aiDifficulty: 'club',
  aiDifficultyLabel: 'Club',
  aiHintsEnabled: true,
  aiThinking: false,
  gameStatus: 'idle',
  lastTickTs: null,
  clockTimer: null,
  pendingPromo: null,
  lastSavedGameId: null,
  authToken: localStorage.getItem('chessllm_auth_token') || null,
  authUser: null,
  authMode: 'login',
  historyMineOnly: false,
  lastEloDelta: null,
  lastResult: null,
  lastTermination: null,
  ws: null,
  roomId: null,
  playerToken: null,
  pvpPlayers: {
    white: { name: 'Trắng', connected: true },
    black: { name: 'Đen', connected: true },
  },
  lab: {
    llmDifficulty: 'gm',
    llmLabel: 'GM',
    llmColor: 'white',
    sfElo: 1800,
    delayMs: 650,
    timer: null,
    runId: 0,
  },
  puzzle: {
    knightSelected: false,
    sniperRevealed: false,
    animating: false,
  },
};

function getCurrentView() {
  if (document.getElementById('view-review')?.classList.contains('active')) return 'review';
  if (document.getElementById('view-analyzer')?.classList.contains('active')) return 'analyzer';
  if (document.getElementById('view-arena')?.classList.contains('active')) return 'arena';
  return 'lobby';
}

function hideAllSetupModals() {
  document.getElementById('ai-setup-modal')?.classList.add('hidden');
  document.getElementById('pvp-setup-modal')?.classList.add('hidden');
  document.getElementById('lab-modal')?.classList.add('hidden');
}

function updateTopbarNavigation(activeView) {
  const backBtn = document.getElementById('btn-back-lobby');
  const viewName = activeView || getCurrentView();
  document.body.classList.toggle('is-lobby', viewName === 'lobby');
  if (!backBtn) return;
  const canReturnFromArena =
    app.gameStatus === 'finished' ||
    app.gameStatus === 'waiting' ||
    app.gameStatus === 'ready_check' ||
    app.gameStatus === 'idle';
  const showBack =
    viewName === 'review' ||
    viewName === 'analyzer' ||
    (viewName === 'arena' && canReturnFromArena);
  backBtn.classList.toggle('hidden', !showBack);
}

function resetPuzzleLobbyState() {
  app.puzzle.knightSelected = false;
  app.puzzle.sniperRevealed = false;
  app.puzzle.animating = false;
  document.getElementById('puzzle-board')?.classList.remove('knight-selected');
  document.getElementById('pz-knight-sq')?.classList.remove('is-selected', 'sniper-target', 'drag-over');
  document.getElementById('pz-knight-piece')?.classList.remove('pz-piece-hidden');
  document.querySelectorAll('.pz-target').forEach((el) => el.classList.remove('drag-over'));
  document.querySelectorAll('.pz-target > piece.pz-piece').forEach((p) => p.classList.remove('pz-piece-hidden'));
  const sniperSlot = document.getElementById('pz-sniper-slot');
  if (sniperSlot) sniperSlot.classList.remove('revealed');
  document.getElementById('pz-sniper-piece')?.classList.remove('pz-piece-hidden');
  const animLayer = document.getElementById('pz-anim-layer');
  if (animLayer) animLayer.innerHTML = '';
}

function goHomeToLobby(opts = {}) {
  hideAllSetupModals();
  document.getElementById('resign-confirm-modal')?.classList.add('hidden');
  document.getElementById('pvp-ready-modal')?.classList.add('hidden');
  document.getElementById('gameover-modal')?.classList.add('hidden');
  document.getElementById('pvp-modal-invite')?.classList.add('hidden');
  if (typeof reviewModule !== 'undefined' && reviewModule.stopAutoPlay) reviewModule.stopAutoPlay();
  closeWebSocket();
  stopLabLoop();
  stopLocalClockLoop();
  stopHintCountdown();
  app.gameStatus = 'idle';
  app.roomId = null;
  resetPuzzleLobbyState();
  switchView('lobby', { skipHistory: Boolean(opts.fromPopstate) });
  if (location.pathname.startsWith('/room/') || location.hash) {
    history.replaceState({ view: 'lobby' }, '', '/');
  }
}

function switchView(name, opts = {}) {
  document.querySelectorAll('.view').forEach((v) => v.classList.remove('active'));
  document.getElementById(`view-${name}`).classList.add('active');
  updateTopbarNavigation(name);

  if (opts.skipHistory) return;
  const targetHash = opts.hash || (name === 'lobby' ? '' : `#${name}`);
  if (name === 'lobby') {
    if (location.pathname.startsWith('/room/') || location.hash) {
      history.replaceState({ view: 'lobby' }, '', '/');
    }
  } else if (name === 'arena' && location.pathname.startsWith('/room/')) {
    history.replaceState({ view: 'arena', roomId: app.roomId }, '', location.pathname);
  } else if (location.hash !== targetHash) {
    history.pushState({ view: name, hash: targetHash }, '', targetHash || '/');
  }
}

function prepareArenaBackdrop(modeTitle, tcLabel, modeKey) {
  closeWebSocket();
  stopLabLoop();
  stopLocalClockLoop();
  clearHintsUI(true);
  hideAlertBanner();
  hideAllSetupModals();
  document.getElementById('pvp-invite-banner')?.classList.add('hidden');
  document.getElementById('pvp-modal-invite')?.classList.add('hidden');
  document.getElementById('gameover-modal')?.classList.add('hidden');
  document.getElementById('pvp-ready-modal')?.classList.add('hidden');

  app.mode = modeKey;
  app.chess = new Chess();
  app.movesUci = [];
  app.movesSan = [];
  app.viewedPly = null;
  app.orientation = 'white';
  app.playerColor = modeKey === 'sf_vs_llm' ? 'spectator' : 'white';
  app.gameStatus = 'idle';
  app.aiThinking = false;
  app.isUnlimited = false;
  app.clocks = { white: 180, black: 180 };
  app.timeControlLabel = tcLabel;

  document.getElementById('arena-tc-badge').textContent = tcLabel;
}

function openAISetupScreen(opts = {}) {
  prepareArenaBackdrop('Người vs ChessLLM', 'Blitz 3+2', 'ai');
  switchView('arena', { hash: '#arena', skipHistory: Boolean(opts.skipHistory) });
  syncBoardAndHUD();
  syncAIHintToggleForTimeControl();
  document.getElementById('ai-setup-modal').classList.remove('hidden');
}

function openPvPSetupScreen(opts = {}) {
  prepareArenaBackdrop('PvP · Tạo phòng', 'Blitz 3+2', 'pvp');
  switchView('arena', { hash: '#pvp', skipHistory: Boolean(opts.skipHistory) });
  syncBoardAndHUD();
  document.getElementById('pvp-setup-modal').classList.remove('hidden');
}

function openAnalyzerScreen(opts = {}) {
  hideAllSetupModals();
  switchView('analyzer', { hash: '#analyzer', skipHistory: Boolean(opts.skipHistory) });
  loadRecentGames();
}

function openLabSetupScreen(opts = {}) {
  prepareArenaBackdrop('ChessLLM vs Stockfish', 'Máy vs Máy', 'sf_vs_llm');
  switchView('arena', { hash: '#lab', skipHistory: Boolean(opts.skipHistory) });
  syncBoardAndHUD();
  document.getElementById('lab-modal').classList.remove('hidden');
}

window.addEventListener('popstate', () => {
  const curView = getCurrentView();
  if (curView === 'arena' && (app.gameStatus === 'active' || app.gameStatus === 'paused')) {
    const keepUrl = app.mode === 'pvp' && app.roomId ? `/room/${app.roomId}` : '#arena';
    history.pushState({ view: 'arena', roomId: app.roomId }, '', keepUrl);
    showToast('Đang trong trận — hãy hoàn thành hoặc Đầu hàng trước khi rời phòng.');
    return;
  }

  const roomMatch = location.pathname.match(/^\/room\/([A-Za-z0-9]+)/);
  if (roomMatch) {
    if (curView !== 'arena' || app.roomId !== roomMatch[1].toUpperCase()) {
      connectPvPRoom(roomMatch[1]);
    }
    return;
  }

  if (location.hash === '#review') {
    if (reviewModule.hasReport()) {
      switchView('review', { skipHistory: true });
    } else {
      history.replaceState({ view: 'analyzer' }, '', '#analyzer');
      openAnalyzerScreen({ skipHistory: true });
    }
    return;
  }

  if (location.hash === '#analyzer') {
    if (typeof reviewModule !== 'undefined' && reviewModule.stopAutoPlay) reviewModule.stopAutoPlay();
    openAnalyzerScreen({ skipHistory: true });
    return;
  }

  if (location.hash === '#arena') {
    if (curView === 'arena' && app.gameStatus === 'finished') return;
    openAISetupScreen({ skipHistory: true });
    return;
  }

  if (location.hash === '#pvp') {
    if (curView === 'arena' && app.gameStatus === 'finished') return;
    openPvPSetupScreen({ skipHistory: true });
    return;
  }

  if (location.hash === '#lab') {
    if (curView === 'arena' && app.gameStatus === 'finished') return;
    openLabSetupScreen({ skipHistory: true });
    return;
  }

  if (curView !== 'lobby') {
    goHomeToLobby({ fromPopstate: true });
  }
});

const reviewModule = initReviewModule({ showToast, switchView, onGoLobby: () => goHomeToLobby() });

// Điều khiển tương tác kéo thả và chọn chế độ trên sảnh Puzzle 4x3
function getCenteredPiecePos(sqEl, stageRect) {
  const rect = sqEl.getBoundingClientRect();
  const pieceSize = rect.width * 0.72;
  const x = rect.left - stageRect.left + (rect.width - pieceSize) / 2;
  const y = rect.top - stageRect.top + (rect.height - pieceSize) / 2;
  return { x, y, pieceSize };
}

function animatePuzzleCapture(fromEl, toEl, pieceClasses, onDone, customStartXY = null) {
  const stage = document.getElementById('puzzle-stage');
  const animLayer = document.getElementById('pz-anim-layer');
  if (!stage || !animLayer || !fromEl || !toEl) {
    onDone();
    return;
  }

  app.puzzle.animating = true;
  const stageRect = stage.getBoundingClientRect();
  const startPos = customStartXY || getCenteredPiecePos(fromEl, stageRect);
  const endPos = getCenteredPiecePos(toEl, stageRect);

  const fromPiece = fromEl.querySelector('piece.pz-piece');
  const toPiece = toEl.querySelector('piece.pz-piece');
  if (fromPiece) fromPiece.classList.add('pz-piece-hidden');

  const flyer = document.createElement('piece');
  flyer.className = `pz-piece ${pieceClasses}`;
  flyer.style.transform = `translate3d(${startPos.x}px, ${startPos.y}px, 0)`;
  animLayer.innerHTML = '';
  animLayer.appendChild(flyer);

  void flyer.offsetWidth;
  flyer.classList.add('is-animating');
  flyer.style.transform = `translate3d(${endPos.x}px, ${endPos.y}px, 0)`;

  setTimeout(() => {
    if (toPiece) toPiece.classList.add('pz-piece-hidden');
  }, 150);

  setTimeout(() => {
    app.puzzle.animating = false;
    onDone();
  }, 270);
}

function hitTestSquare(clientX, clientY, candidates) {
  for (const el of candidates) {
    const r = el.getBoundingClientRect();
    if (clientX >= r.left && clientX <= r.right && clientY >= r.top && clientY <= r.bottom) {
      return el;
    }
  }
  return null;
}

function initPuzzleLobby() {
  const stage = document.getElementById('puzzle-stage');
  const animLayer = document.getElementById('pz-anim-layer');
  const boardEl = document.getElementById('puzzle-board');
  const knightSq = document.getElementById('pz-knight-sq');
  const sniperSlot = document.getElementById('pz-sniper-slot');
  const targetEls = Array.from(document.querySelectorAll('.pz-target'));
  if (!stage || !animLayer || !boardEl || !knightSq || !sniperSlot) return;

  const openMode = (mode) => {
    if (mode === 'ai') openAISetupScreen();
    else if (mode === 'pvp') openPvPSetupScreen();
    else if (mode === 'analyzer') openAnalyzerScreen();
  };

  const setKnightSelected = (on) => {
    app.puzzle.knightSelected = on;
    knightSq.classList.toggle('is-selected', on);
    boardEl.classList.toggle('knight-selected', on);
  };

  const setSniperRevealed = (on) => {
    app.puzzle.sniperRevealed = on;
    sniperSlot.classList.toggle('revealed', on);
    knightSq.classList.toggle('sniper-target', on);
    if (on) setKnightSelected(false);
  };

  const attachDraggablePiece = ({ sourceEl, pieceClasses, dropTargets, canDrag, onClick, onCapture }) => {
    sourceEl.addEventListener('pointerdown', (ev) => {
      if (ev.button !== 0 || app.puzzle.animating) return;
      ev.preventDefault();

      const startX = ev.clientX;
      const startY = ev.clientY;
      let dragging = false;
      let flyer = null;
      let hoveredTarget = null;
      const stageRect = stage.getBoundingClientRect();
      const sqRect = sourceEl.getBoundingClientRect();
      const pieceSize = sqRect.width * 0.72;
      const srcPiece = sourceEl.querySelector('piece.pz-piece');

      const startDragVisual = () => {
        dragging = true;
        if (srcPiece) srcPiece.classList.add('pz-piece-hidden');
        if (sourceEl === knightSq) setKnightSelected(true);
        flyer = document.createElement('piece');
        flyer.className = `pz-piece ${pieceClasses}`;
        animLayer.innerHTML = '';
        animLayer.appendChild(flyer);
      };

      const onMove = (moveEv) => {
        const dx = moveEv.clientX - startX;
        const dy = moveEv.clientY - startY;
        if (!dragging) {
          if (!canDrag() || Math.hypot(dx, dy) < 6) return;
          startDragVisual();
        }
        const curX = moveEv.clientX - stageRect.left - pieceSize / 2;
        const curY = moveEv.clientY - stageRect.top - pieceSize / 2;
        flyer.style.transform = `translate3d(${curX}px, ${curY}px, 0) scale(1.08)`;

        const hit = hitTestSquare(moveEv.clientX, moveEv.clientY, dropTargets());
        if (hoveredTarget && hoveredTarget !== hit) hoveredTarget.classList.remove('drag-over');
        hoveredTarget = hit;
        if (hoveredTarget) hoveredTarget.classList.add('drag-over');
      };

      const cleanup = () => {
        window.removeEventListener('pointermove', onMove);
        window.removeEventListener('pointerup', onUp);
        window.removeEventListener('pointercancel', onUp);
        if (hoveredTarget) hoveredTarget.classList.remove('drag-over');
      };

      const onUp = (upEv) => {
        cleanup();
        if (!dragging) {
          onClick();
          return;
        }
        const hit = hitTestSquare(upEv.clientX, upEv.clientY, dropTargets());
        if (hit) {
          const dropX = upEv.clientX - stageRect.left - pieceSize / 2;
          const dropY = upEv.clientY - stageRect.top - pieceSize / 2;
          animLayer.innerHTML = '';
          onCapture(hit, { x: dropX, y: dropY });
        } else {
          const home = getCenteredPiecePos(sourceEl, stageRect);
          flyer.classList.add('is-animating');
          flyer.style.transform = `translate3d(${home.x}px, ${home.y}px, 0)`;
          setTimeout(() => {
            animLayer.innerHTML = '';
            if (srcPiece) srcPiece.classList.remove('pz-piece-hidden');
          }, 220);
        }
      };

      window.addEventListener('pointermove', onMove);
      window.addEventListener('pointerup', onUp);
      window.addEventListener('pointercancel', onUp);
    });
  };

  attachDraggablePiece({
    sourceEl: knightSq,
    pieceClasses: 'white knight',
    dropTargets: () => targetEls,
    canDrag: () => !app.puzzle.sniperRevealed,
    onClick: () => {
      if (app.puzzle.sniperRevealed) {
        animatePuzzleCapture(sniperSlot, knightSq, 'black bishop', () => openLabSetupScreen());
        return;
      }
      setKnightSelected(!app.puzzle.knightSelected);
    },
    onCapture: (targetEl, dropXY) => {
      animatePuzzleCapture(knightSq, targetEl, 'white knight', () => openMode(targetEl.dataset.mode), dropXY);
    },
  });

  targetEls.forEach((sqEl) => {
    sqEl.addEventListener('click', () => {
      if (app.puzzle.animating) return;
      animatePuzzleCapture(knightSq, sqEl, 'white knight', () => openMode(sqEl.dataset.mode));
    });
  });

  attachDraggablePiece({
    sourceEl: sniperSlot,
    pieceClasses: 'black bishop',
    dropTargets: () => (app.puzzle.sniperRevealed ? [knightSq] : []),
    canDrag: () => app.puzzle.sniperRevealed,
    onClick: () => {
      setSniperRevealed(!app.puzzle.sniperRevealed);
    },
    onCapture: (targetEl, dropXY) => {
      animatePuzzleCapture(sniperSlot, targetEl, 'black bishop', () => openLabSetupScreen(), dropXY);
    },
  });
}

// NẠP CẤU HÌNH TỪ BACKEND
async function loadMeta() {
  try {
    const resp = await fetch('/api/meta');
    app.meta = await resp.json();
    if (!app.meta.ai_time_controls || !app.meta.ai_time_controls.length) {
      app.meta.ai_time_controls = [
        ...(app.meta.time_controls || []),
        { id: 'unlimited', label: 'Unlimited', initial_sec: 0, increment_sec: 0, unlimited: true },
      ];
    }
    renderSetupOptions();
    populateLabTierSelect();
  } catch {
    showToast('Không kết nối được tới Backend.');
  }
}

function syncAIHintToggleForTimeControl() {
  const cb = document.getElementById('ai-hint-enabled');
  const row = document.getElementById('ai-hint-toggle-row');
  const textEl = document.getElementById('ai-hint-toggle-text');
  if (!cb || !row) return;
  const isUnlimited = app.lobby.aiTimeControl === 'unlimited';
  if (isUnlimited) {
    cb.checked = false;
    cb.disabled = true;
    row.classList.add('is-disabled');
    row.title = 'Không khả dụng ở thể thức Unlimited';
    if (textEl) textEl.textContent = 'Không dùng Gợi ý ở Unlimited';
  } else {
    cb.disabled = false;
    cb.checked = Boolean(app.lobby.aiHintsEnabled);
    row.classList.remove('is-disabled');
    row.title = '';
    if (textEl) textEl.textContent = 'Cho phép dùng Gợi ý trong trận';
  }
}

function renderSetupOptions() {
  const tierGrid = document.getElementById('ai-tier-grid');
  tierGrid.innerHTML = '';
  for (const d of app.meta.difficulties) {
    const btn = document.createElement('button');
    btn.className = `tier-btn ${d.id === app.lobby.aiDifficulty ? 'active' : ''}`;
    btn.dataset.value = d.id;
    const eloNum = d.elo_target ?? d.elo ?? '';
    btn.title = `Elo tương đối so với Stockfish (cùng ngân sách thời gian): ~${eloNum} Elo SF`;
    btn.innerHTML = `<div class="tier-name">${escapeHtml(d.label)}</div><div class="tier-elo">~${escapeHtml(eloNum)} Elo SF</div>`;
    btn.addEventListener('click', () => {
      app.lobby.aiDifficulty = d.id;
      tierGrid.querySelectorAll('.tier-btn').forEach((b) => b.classList.toggle('active', b.dataset.value === d.id));
    });
    tierGrid.appendChild(btn);
  }

  const buildTcGroup = (containerId, key, list, onChange) => {
    const el = document.getElementById(containerId);
    el.innerHTML = '';
    for (const tc of list) {
      const btn = document.createElement('button');
      btn.className = `seg-btn ${tc.id === app.lobby[key] ? 'active' : ''}`;
      btn.dataset.value = tc.id;
      btn.textContent = tc.label;
      btn.addEventListener('click', () => {
        app.lobby[key] = tc.id;
        el.querySelectorAll('.seg-btn').forEach((b) => b.classList.toggle('active', b.dataset.value === tc.id));
        if (onChange) onChange(tc.id);
      });
      el.appendChild(btn);
    }
  };

  buildTcGroup('ai-tc-group', 'aiTimeControl', app.meta.ai_time_controls, () => {
    syncAIHintToggleForTimeControl();
  });
  buildTcGroup('pvp-tc-group', 'pvpTimeControl', app.meta.time_controls);
  syncAIHintToggleForTimeControl();
}

function populateLabTierSelect() {
  const sel = document.getElementById('lab-llm-tier');
  sel.innerHTML = '';
  for (const d of app.meta.difficulties) {
    const opt = document.createElement('option');
    opt.value = d.id;
    opt.textContent = `${d.label} (~${d.elo_target ?? ''} Elo SF)`;
    if (d.id === 'gm') opt.selected = true;
    sel.appendChild(opt);
  }
}

async function loadRecentGames() {
  const listEl = document.getElementById('recent-games-list');
  if (!listEl) return;
  try {
    const mineParam = app.historyMineOnly && app.authToken ? '&mine=true' : '';
    const resp = await fetch(`/api/games?limit=25${mineParam}`, {
      headers: getAuthHeaders(),
    });
    const games = await resp.json();
    if (!games.length) {
      const emptyMsg = app.historyMineOnly
        ? 'Bạn chưa có ván đấu nào được lưu.'
        : 'Chưa có ván đấu nào được lưu.';
      listEl.innerHTML = `<div class="empty-state">${emptyMsg}</div>`;
      return;
    }
    listEl.innerHTML = '';
    const allTcs = app.meta.ai_time_controls?.length ? app.meta.ai_time_controls : app.meta.time_controls;
    for (const g of games) {
      const row = document.createElement('div');
      row.className = 'game-item';
      const tcMeta = allTcs.find((t) => t.id === g.time_control);
      const tcText = tcMeta ? tcMeta.label : g.time_control;
      const modeTag = g.mode === 'sf_vs_llm' ? 'Lab' : g.mode === 'pvp' ? 'PvP' : 'PvE';
      row.innerHTML = `
        <div>
          <div class="game-item-title">${escapeHtml(g.white_name)} vs ${escapeHtml(g.black_name)} <span class="result-pill mono">${escapeHtml(g.result)}</span>${formatGameEloTag(g)}</div>
          <div class="game-item-meta">${escapeHtml(modeTag)} · ${escapeHtml(tcText)} · ${escapeHtml(g.plies)} nước · ${escapeHtml(TERMINATION_VI[g.termination] || g.termination)}</div>
        </div>
        <div class="game-item-actions">
          <button class="btn btn-sm btn-secondary btn-analyze-item">Phân tích</button>
          <button class="btn-icon-del" title="Xóa ván đấu khỏi kho">${ICONS.close}</button>
        </div>
      `;
      row.querySelector('.btn-analyze-item').addEventListener('click', async () => {
        const dResp = await fetch(`/api/games/${g.id}`);
        const detail = await dResp.json();
        reviewModule.analyzePayload({
          moves: detail.moves_uci,
          gameId: detail.id,
          headers: { White: detail.white_name, Black: detail.black_name, Result: detail.result },
        });
      });
      row.querySelector('.btn-icon-del').addEventListener('click', async () => {
        try {
          const resp = await fetch(`/api/games/${g.id}`, { method: 'DELETE' });
          if (!resp.ok) throw new Error('Không xóa được ván đấu.');
          row.remove();
          showToast('Đã xóa ván đấu khỏi kho.');
          if (!listEl.children.length) {
            listEl.innerHTML = '<div class="empty-state">Chưa có ván đấu nào được lưu.</div>';
          }
        } catch (err) {
          showToast(err.message);
        }
      });
      listEl.appendChild(row);
    }
  } catch {
    listEl.innerHTML = '<div class="empty-state">Không tải được danh sách ván đấu.</div>';
  }
}

// BÀN CỜ ARENA & XEM LẠI LỊCH SỬ
function ensureArenaBoard() {
  if (!app.cg) {
    app.cg = Chessground(document.getElementById('arena-board'), {
      orientation: app.orientation,
      coordinates: false,
      movable: {
        free: false,
        color: 'white',
        dests: new Map(),
        events: { after: onUserBoardMove },
      },
      draggable: { showGhost: true },
      animation: { enabled: true, duration: 160 },
      drawable: { enabled: true, visible: true },
    });

    document.getElementById('arena-board').addEventListener('mousedown', () => {
      if (app.viewedPly !== null) {
        app.viewedPly = null;
        syncBoardAndHUD();
      }
    });
  }
}

function getDisplayBoard() {
  const total = app.movesUci.length;
  if (app.viewedPly === null || app.viewedPly >= total) {
    app.viewedPly = null;
    return { board: app.chess, isHistory: false, lastUci: total ? app.movesUci[total - 1] : null };
  }
  const replay = new Chess();
  for (let i = 0; i < app.viewedPly; i++) {
    const u = app.movesUci[i];
    replay.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u.length > 4 ? u[4] : undefined });
  }
  return {
    board: replay,
    isHistory: true,
    lastUci: app.viewedPly > 0 ? app.movesUci[app.viewedPly - 1] : null,
  };
}

function stopHintCountdown() {
  app.hintRunId += 1;
  if (app.hintTimer) { clearInterval(app.hintTimer); app.hintTimer = null; }
  app.hintFetching = false;
}

function isPlayerTurnAI() {
  if (app.mode !== 'ai' || app.gameStatus !== 'active' || app.aiThinking) return false;
  const turnColor = app.chess.turn() === 'w' ? 'white' : 'black';
  return turnColor === app.playerColor;
}

function updateHintCountdownBadge() {
  const badge = document.getElementById('hint-countdown');
  if (!badge) return;
  badge.classList.remove('ready');
  if (app.gameStatus === 'finished') badge.textContent = 'Kết thúc';
  else if (app.gameStatus === 'paused') badge.textContent = 'Tạm dừng';
  else if (app.viewedPly !== null) badge.textContent = 'Đang xem lại';
  else if (!isPlayerTurnAI()) badge.textContent = 'Lượt máy';
  else if (app.hintFetching) badge.textContent = 'Đang tính...';
  else if (app.currentHints.length > 0) { badge.textContent = 'Sẵn sàng'; badge.classList.add('ready'); }
  else badge.textContent = `${Math.max(0, app.hintCountdown)}s`;
}

function renderHintArrowsAndCards() {
  const card = document.getElementById('hint-results-card');
  const listEl = document.getElementById('hint-list');
  const showPanel = app.mode === 'ai' && app.aiHintsEnabled && app.hintsActive;

  if (!showPanel) {
    card.classList.add('hidden');
    if (app.cg) app.cg.set({ drawable: { autoShapes: [] } });
    return;
  }

  card.classList.remove('hidden');
  updateHintCountdownBadge();

  if (!app.currentHints.length || app.viewedPly !== null || !isPlayerTurnAI()) {
    if (app.cg) app.cg.set({ drawable: { autoShapes: [] } });
    listEl.innerHTML = '';
    return;
  }

  const brushes = ['green', 'blue', 'yellow'];
  const swatchColors = ['#81b64c', '#5c9ce6', '#e2a83c'];
  const shapes = [];

  app.currentHints.forEach((h, i) => {
    if (app.selectedHintIdx !== null && app.selectedHintIdx !== i) return;
    shapes.push({ orig: h.uci.slice(0, 2), dest: h.uci.slice(2, 4), brush: brushes[i] || 'yellow' });
  });

  if (app.cg) app.cg.set({ drawable: { autoShapes: shapes } });

  listEl.innerHTML = '';
  app.currentHints.forEach((h, i) => {
    const color = swatchColors[i] || '#e2a83c';
    const pct = Math.max(0, Math.min(100, Number(h.prob) || 0));
    const row = document.createElement('div');
    row.className = `hint-row ${app.selectedHintIdx === i ? 'selected' : ''}`;
    row.innerHTML = `
      <div class="hint-row-top">
        <span><span class="hint-rank mono" style="color:${color}">#${i + 1}</span><strong class="mono">${escapeHtml(h.san)}</strong> <span class="muted mono">${escapeHtml(h.uci)}</span></span>
        <span class="mono" style="color:${color}">${pct.toFixed(1)}%</span>
      </div>
      <div class="hint-bar-track"><div class="hint-bar-fill" style="width:${Math.max(pct, 2)}%;background:${color}"></div></div>
    `;
    row.addEventListener('click', () => {
      app.viewedPly = null;
      app.selectedHintIdx = app.selectedHintIdx === i ? null : i;
      renderHintArrowsAndCards();
    });
    listEl.appendChild(row);
  });
}

function clearHintsUI(turnOffToggle = false) {
  stopHintCountdown();
  app.currentHints = [];
  app.selectedHintIdx = null;
  app.hintCountdown = 0;
  if (turnOffToggle) app.hintsActive = false;
  if (app.cg) app.cg.set({ drawable: { autoShapes: [] } });
  renderHintArrowsAndCards();
}

function scheduleHintCountdown() {
  stopHintCountdown();
  app.currentHints = [];
  app.selectedHintIdx = null;
  if (app.cg) app.cg.set({ drawable: { autoShapes: [] } });

  if (!(app.mode === 'ai' && app.aiHintsEnabled && app.hintsActive) || !isPlayerTurnAI()) {
    renderHintArrowsAndCards();
    return;
  }

  const runId = app.hintRunId;
  app.hintCountdown = getHintDelaySec();
  renderHintArrowsAndCards();

  app.hintTimer = setInterval(() => {
    if (runId !== app.hintRunId || !app.hintsActive || app.mode !== 'ai') { stopHintCountdown(); return; }
    if (app.gameStatus !== 'active' || app.viewedPly !== null || !isPlayerTurnAI()) { updateHintCountdownBadge(); return; }
    app.hintCountdown = Math.max(0, app.hintCountdown - 1);
    if (app.hintCountdown <= 0) {
      clearInterval(app.hintTimer);
      app.hintTimer = null;
      fetchHintsNow(runId);
    } else {
      renderHintArrowsAndCards();
    }
  }, 1000);
}

function toggleHintsMode() {
  if (app.mode !== 'ai' || !app.aiHintsEnabled) return;
  app.hintsActive = !app.hintsActive;
  if (app.hintsActive) scheduleHintCountdown();
  else clearHintsUI(true);
  syncBoardAndHUD();
}

function getSideNames() {
  if (app.mode === 'ai') {
    const llmName = `ChessLLM (${app.aiDifficultyLabel})`;
    const myName = app.authUser ? app.authUser.username : 'Bạn';
    return app.playerColor === 'white'
      ? { white: myName, black: llmName }
      : { white: llmName, black: myName };
  }
  if (app.mode === 'sf_vs_llm') {
    const llmName = `ChessLLM (${app.lab.llmLabel})`;
    const sfName = `Stockfish ${app.lab.sfElo}`;
    return app.lab.llmColor === 'white'
      ? { white: llmName, black: sfName }
      : { white: sfName, black: llmName };
  }
  return {
    white: app.pvpPlayers.white?.name || 'Trắng',
    black: app.pvpPlayers.black?.name || 'Đen',
  };
}

function renderOuterCoords(ranksId, filesId, orientation) {
  const rEl = document.getElementById(ranksId);
  const fEl = document.getElementById(filesId);
  if (!rEl || !fEl) return;
  const ranks = orientation === 'black' ? ['1','2','3','4','5','6','7','8'] : ['8','7','6','5','4','3','2','1'];
  const files = orientation === 'black' ? ['h','g','f','e','d','c','b','a'] : ['a','b','c','d','e','f','g','h'];
  rEl.innerHTML = ranks.map((r) => `<span>${r}</span>`).join('');
  fEl.innerHTML = files.map((f) => `<span>${f}</span>`).join('');
}

function applyExactBoardSizes() {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const arenaAvail = vw < 1024 ? Math.min(vw - 48, 480) : Math.min(vh - 224, 656);
  const reviewAvail = vw < 1024 ? Math.min(vw - 64, 464) : Math.min(vh - 156, 640);
  const arenaPx = Math.max(320, Math.floor(arenaAvail / 8) * 8);
  const reviewPx = Math.max(320, Math.floor(reviewAvail / 8) * 8);
  document.documentElement.style.setProperty('--arena-board', `${arenaPx}px`);
  document.documentElement.style.setProperty('--review-board', `${reviewPx}px`);
  if (typeof app !== 'undefined' && app.cg && typeof app.cg.redrawAll === 'function') {
    requestAnimationFrame(() => app.cg?.redrawAll?.());
  }
}
applyExactBoardSizes();
window.addEventListener('resize', applyExactBoardSizes);

function syncBoardAndHUD() {
  ensureArenaBoard();
  renderOuterCoords('arena-coord-ranks', 'arena-coord-files', app.orientation);
  const { board, isHistory, lastUci } = getDisplayBoard();
  const turnColor = board.turn() === 'w' ? 'white' : 'black';
  const canMove =
    !isHistory &&
    app.mode !== 'sf_vs_llm' &&
    app.gameStatus === 'active' &&
    !app.aiThinking &&
    app.playerColor !== 'spectator' &&
    turnColor === app.playerColor;

  const lastMove = lastUci ? [lastUci.slice(0, 2), lastUci.slice(2, 4)] : undefined;

  app.cg.set({
    fen: board.fen(),
    orientation: app.orientation,
    turnColor,
    check: board.inCheck(),
    lastMove,
    movable: {
      free: false,
      color: canMove ? app.playerColor : undefined,
      dests: canMove ? getLegalDests(board) : new Map(),
    },
  });

  const names = getSideNames();
  const topColor = app.orientation === 'white' ? 'black' : 'white';
  const bottomColor = app.orientation;
  const connOf = (c) => (app.mode === 'pvp' ? Boolean(app.pvpPlayers[c]?.connected) : true);

  document.getElementById('top-player-name').textContent = names[topColor];
  document.getElementById('bottom-player-name').textContent = names[bottomColor];
  document.getElementById('top-conn-dot').className = `conn-dot ${connOf(topColor) ? 'online' : 'offline'}`;
  document.getElementById('bottom-conn-dot').className = `conn-dot ${connOf(bottomColor) ? 'online' : 'offline'}`;

  const cap = computeCaptured(board);
  const renderCapSprites = (el, roles, capturedColor) => {
    el.innerHTML = roles.map((role) => `<piece class="cap-piece ${capturedColor} ${role}" aria-hidden="true"></piece>`).join('');
  };
  renderCapSprites(
    document.getElementById('top-captured'),
    topColor === 'white' ? cap.capByWhite : cap.capByBlack,
    topColor === 'white' ? 'black' : 'white',
  );
  renderCapSprites(
    document.getElementById('bottom-captured'),
    bottomColor === 'white' ? cap.capByWhite : cap.capByBlack,
    bottomColor === 'white' ? 'black' : 'white',
  );
  document.getElementById('top-mat-diff').textContent = '';
  document.getElementById('bottom-mat-diff').textContent = '';

  document.getElementById('player-bar-top').classList.toggle('active-turn', !isHistory && app.gameStatus === 'active' && turnColor === topColor);
  document.getElementById('player-bar-bottom').classList.toggle('active-turn', !isHistory && app.gameStatus === 'active' && turnColor === bottomColor);

  const sc = app.scores[app.mode || 'ai'] || [0, 0];
  const leftColor = app.mode === 'sf_vs_llm'
    ? (app.lab.llmColor || 'white')
    : (app.playerColor || 'white');
  const rightColor = leftColor === 'white' ? 'black' : 'white';
  const leftScore = sc[0];
  const rightScore = sc[1];
  document.getElementById('arena-left-name').textContent = names[leftColor];
  document.getElementById('arena-left-color').textContent = leftColor === 'white' ? '(Trắng)' : '(Đen)';
  document.getElementById('arena-right-name').textContent = names[rightColor];
  document.getElementById('arena-right-color').textContent = rightColor === 'white' ? '(Trắng)' : '(Đen)';
  document.getElementById('arena-score-line').textContent = `${leftScore} – ${rightScore}`;

  const dot = document.getElementById('arena-status-dot');
  dot.className = `status-dot ${app.gameStatus === 'paused' ? 'paused' : app.gameStatus === 'finished' ? 'finished' : ''}`;

  const turnText = document.getElementById('arena-turn-text');
  if (app.gameStatus === 'idle') turnText.textContent = 'Đang thiết lập';
  else if (app.gameStatus === 'waiting') turnText.textContent = 'Đang chờ đối thủ';
  else if (app.gameStatus === 'ready_check') turnText.textContent = 'Chờ xác nhận sẵn sàng';
  else if (app.gameStatus === 'paused') turnText.textContent = 'Tạm dừng';
  else if (app.gameStatus === 'finished') turnText.textContent = `Kết thúc (${app.lastResult || '*'})`;
  else turnText.textContent = turnColor === 'white' ? 'Lượt Trắng' : 'Lượt Đen';

  const isLab = app.mode === 'sf_vs_llm';
  document.getElementById('arena-tc-sep').classList.toggle('hidden', isLab);
  document.getElementById('arena-tc-badge').classList.toggle('hidden', isLab);
  document.getElementById('arena-thinking-badge').classList.toggle('active', Boolean(app.aiThinking));

  const pauseBtn = document.getElementById('btn-pause');
  pauseBtn.classList.toggle('hidden', app.mode === 'pvp');
  pauseBtn.innerHTML = app.gameStatus === 'paused'
    ? `${ICONS.play}<span>Tiếp tục</span>`
    : `${ICONS.pause}<span>Tạm dừng</span>`;
  pauseBtn.disabled = app.gameStatus !== 'active' && app.gameStatus !== 'paused';
  pauseBtn.classList.toggle('btn-paused-on', app.gameStatus === 'paused');

  const isFinished = app.gameStatus === 'finished';
  const hintBtn = document.getElementById('btn-hint');
  hintBtn.classList.toggle('hidden', app.mode !== 'ai' || !app.aiHintsEnabled || isFinished);
  hintBtn.textContent = app.hintsActive ? 'Gợi ý: Bật' : 'Gợi ý: Tắt';
  hintBtn.classList.toggle('btn-hint-on', app.hintsActive);

  const undoBtn = document.getElementById('btn-undo');
  undoBtn.classList.toggle('hidden', app.mode !== 'ai' || isFinished);
  undoBtn.disabled = app.movesUci.length === 0 || app.aiThinking || (app.gameStatus !== 'active' && app.gameStatus !== 'paused');
  document.getElementById('btn-offer-draw').classList.toggle('hidden', app.mode !== 'pvp' || isFinished);
  document.getElementById('btn-arena-analyze').classList.toggle('hidden', !isFinished || app.movesUci.length === 0);
  document.getElementById('btn-resign').classList.toggle('hidden', isFinished);
  document.getElementById('btn-resign').disabled = (app.gameStatus !== 'active' && app.gameStatus !== 'paused') || (app.playerColor === 'spectator' && app.mode === 'pvp');
  document.getElementById('btn-resign').textContent = app.mode === 'sf_vs_llm' ? 'Hủy trận' : 'Đầu hàng';
  document.getElementById('btn-offer-draw').disabled = app.gameStatus !== 'active' || app.playerColor === 'spectator';

  updateTopbarNavigation();
  renderMovesTable();
  renderClocks();
  renderHintArrowsAndCards();
}

function renderMovesTable() {
  const tbody = document.getElementById('arena-moves-body');
  tbody.innerHTML = '';
  const total = app.movesSan.length;

  if (total === 0) {
    const tr = document.createElement('tr');
    tr.innerHTML = '<td colspan="3" class="moves-empty-cell">Chưa có nước đi nào</td>';
    tbody.appendChild(tr);
  }
  for (let i = 0; i < total; i += 2) {
    const tr = document.createElement('tr');
    const moveNum = Math.floor(i / 2) + 1;
    const tdNum = document.createElement('td');
    tdNum.className = 'move-num';
    tdNum.textContent = `${moveNum}.`;
    tr.appendChild(tdNum);

    const makeCell = (san, plyNum) => {
      const td = document.createElement('td');
      if (san) {
        const btn = document.createElement('button');
        btn.className = 'move-cell-btn';
        if (app.viewedPly === plyNum) btn.classList.add('viewing');
        else if (app.viewedPly === null && plyNum === total) btn.classList.add('latest');
        btn.textContent = san;
        btn.addEventListener('click', () => {
          app.viewedPly = (plyNum >= total || app.viewedPly === plyNum) ? null : plyNum;
          syncBoardAndHUD();
        });
        td.appendChild(btn);
      }
      return td;
    };

    tr.appendChild(makeCell(app.movesSan[i], i + 1));
    tr.appendChild(makeCell(app.movesSan[i + 1], i + 2));
    tbody.appendChild(tr);
  }

  const plyBadge = document.getElementById('arena-ply-count');
  if (app.viewedPly !== null) {
    plyBadge.textContent = `Xem nước ${app.viewedPly}/${total}`;
    plyBadge.style.color = 'var(--amber)';
  } else {
    plyBadge.textContent = `${total} nước`;
    plyBadge.style.color = '';
  }

  if (app.viewedPly === null) {
    const wrap = document.getElementById('arena-moves-wrap');
    wrap.scrollTop = wrap.scrollHeight;
  }
}

function renderClocks() {
  const topColor = app.orientation === 'white' ? 'black' : 'white';
  const bottomColor = app.orientation;
  const turnColor = app.chess.turn() === 'w' ? 'white' : 'black';
  const running =
    app.gameStatus === 'active' &&
    !app.isUnlimited &&
    (app.mode === 'pvp' || app.movesUci.length >= 1) &&
    app.mode !== 'sf_vs_llm';

  const setClockEl = (id, color) => {
    const el = document.getElementById(id);
    if (app.mode === 'sf_vs_llm') { el.textContent = 'LAB'; el.className = 'clock-box is-lab'; return; }
    if (app.isUnlimited) {
      el.textContent = '∞';
      el.className = 'clock-box';
      el.classList.toggle('running', app.gameStatus === 'active' && turnColor === color);
      return;
    }
    const val = app.clocks[color];
    el.textContent = formatClock(val);
    el.classList.toggle('running', running && turnColor === color);
    el.classList.toggle('low-time', val <= 20 && val > 0);
  };
  setClockEl('top-clock', topColor);
  setClockEl('bottom-clock', bottomColor);
}

function startLocalClockLoop() {
  stopLocalClockLoop();
  if (app.isUnlimited) return;
  app.lastTickTs = performance.now();
  app.clockTimer = setInterval(() => {
    if (app.gameStatus !== 'active' || app.isUnlimited || (app.mode !== 'pvp' && app.movesUci.length < 1) || app.mode === 'sf_vs_llm') {
      app.lastTickTs = performance.now();
      return;
    }
    const now = performance.now();
    const dt = (now - app.lastTickTs) / 1000;
    app.lastTickTs = now;
    const turnColor = app.chess.turn() === 'w' ? 'white' : 'black';
    app.clocks[turnColor] = Math.max(0, app.clocks[turnColor] - dt);
    renderClocks();

    if (app.mode === 'ai' && app.clocks[turnColor] <= 0) {
      finishLocalMatch(turnColor === 'white' ? '0-1' : '1-0', 'timeout');
    }
  }, 200);
}

function stopLocalClockLoop() {
  if (app.clockTimer) { clearInterval(app.clockTimer); app.clockTimer = null; }
}

function stopLabLoop() {
  app.lab.runId += 1;
  if (app.lab.timer) { clearTimeout(app.lab.timer); app.lab.timer = null; }
}

function closeWebSocket() {
  if (app.ws) { try { app.ws.close(); } catch {} app.ws = null; }
}

function recordSessionScore(modeKey, result) {
  if (!app.scores[modeKey]) app.scores[modeKey] = [0, 0];
  const leftColor = modeKey === 'sf_vs_llm' ? (app.lab.llmColor || 'white') : (app.playerColor || 'white');
  if (result === '1/2-1/2') {
    app.scores[modeKey][0] += 0.5;
    app.scores[modeKey][1] += 0.5;
  } else if ((result === '1-0' && leftColor === 'white') || (result === '0-1' && leftColor === 'black')) {
    app.scores[modeKey][0] += 1;
  } else if (result === '1-0' || result === '0-1') {
    app.scores[modeKey][1] += 1;
  }
}

// XỬ LÝ NƯỚC ĐI & PHONG CẤP
function onUserBoardMove(orig, dest) {
  if (isPromotionMove(app.chess, orig, dest)) {
    app.pendingPromo = { orig, dest };
    document.getElementById('promo-overlay').classList.remove('hidden');
    return;
  }
  executePlayerMove(orig, dest, null);
}

document.querySelectorAll('.promo-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const piece = btn.dataset.piece;
    document.getElementById('promo-overlay').classList.add('hidden');
    if (app.pendingPromo) {
      const { orig, dest } = app.pendingPromo;
      app.pendingPromo = null;
      executePlayerMove(orig, dest, piece);
    }
  });
});

function executePlayerMove(orig, dest, promotion) {
  clearHintsUI();
  app.viewedPly = null;
  const uci = `${orig}${dest}${promotion || ''}`;

  if (app.mode === 'pvp') {
    if (app.ws && app.ws.readyState === WebSocket.OPEN) {
      app.ws.send(JSON.stringify({ type: 'move', uci }));
    }
    return;
  }

  const mv = app.chess.move({ from: orig, to: dest, promotion: promotion || undefined });
  if (!mv) { syncBoardAndHUD(); return; }
  app.movesUci.push(uci);
  app.movesSan.push(mv.san);
  if (!app.isUnlimited) {
    app.clocks[app.playerColor] += app.incrementSec;
    app.lastTickTs = performance.now();
  }

  syncBoardAndHUD();

  const over = checkLocalGameOver();
  if (over) { finishLocalMatch(over.result, over.termination); return; }

  requestAIMove();
}

function checkLocalGameOver() {
  if (app.chess.isCheckmate()) return { result: app.chess.turn() === 'w' ? '0-1' : '1-0', termination: 'checkmate' };
  if (app.chess.isStalemate()) return { result: '1/2-1/2', termination: 'stalemate' };
  if (app.chess.isThreefoldRepetition()) return { result: '1/2-1/2', termination: 'threefold_repetition' };
  if (app.chess.isInsufficientMaterial()) return { result: '1/2-1/2', termination: 'insufficient_material' };
  if (app.chess.isDraw() || app.chess.isGameOver()) return { result: '1/2-1/2', termination: 'fifty_moves' };
  return null;
}

// CHẾ ĐỘ 1: ĐẤU VỚI CHESSLLM
function startAIGame() {
  closeWebSocket();
  stopLabLoop();
  stopLocalClockLoop();
  clearHintsUI(true);
  hideAlertBanner();
  hideAllSetupModals();
  document.getElementById('pvp-invite-banner').classList.add('hidden');
  document.getElementById('gameover-modal').classList.add('hidden');

  const diffObj = app.meta.difficulties.find((d) => d.id === app.lobby.aiDifficulty) || { id: 'club', label: 'Club' };
  const tcList = app.meta.ai_time_controls?.length ? app.meta.ai_time_controls : app.meta.time_controls;
  const tcObj = tcList.find((t) => t.id === app.lobby.aiTimeControl) || { id: 'blitz', label: 'Blitz 3+2', initial_sec: 180, increment_sec: 2, unlimited: false };
  const isUnlimited = Boolean(tcObj.unlimited || tcObj.id === 'unlimited');

  let pColor = app.lobby.aiColor;
  if (pColor === 'random') pColor = Math.random() < 0.5 ? 'white' : 'black';

  app.mode = 'ai';
  app.chess = new Chess();
  app.movesUci = [];
  app.movesSan = [];
  app.viewedPly = null;
  app.playerColor = pColor;
  app.orientation = pColor;
  app.aiDifficulty = diffObj.id;
  app.aiDifficultyLabel = diffObj.label;
  app.isUnlimited = isUnlimited;
  app.aiHintsEnabled = isUnlimited ? false : document.getElementById('ai-hint-enabled').checked;
  app.timeControlId = tcObj.id;
  app.timeControlLabel = tcObj.label;
  app.initialSec = tcObj.initial_sec || 0;
  app.incrementSec = tcObj.increment_sec || 0;
  app.clocks = { white: app.initialSec, black: app.initialSec };
  app.aiThinking = false;
  app.gameStatus = 'active';
  app.lastSavedGameId = null;

  document.getElementById('arena-tc-badge').textContent = tcObj.label;

  switchView('arena', { hash: '#arena' });
  syncBoardAndHUD();
  if (!isUnlimited) startLocalClockLoop();

  if (app.playerColor === 'black') requestAIMove();
}

async function requestAIMove() {
  if (app.gameStatus !== 'active' || app.mode !== 'ai') return;
  app.aiThinking = true;
  syncBoardAndHUD();

  try {
    const resp = await fetch('/api/ai-move', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ moves: app.movesUci, difficulty: app.aiDifficulty }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'AI không phản hồi.');
    if (app.gameStatus !== 'active' || app.mode !== 'ai') return;

    const uci = data.uci || '';
    if (uci.length >= 4) {
      const mv = app.chess.move({
        from: uci.slice(0, 2),
        to: uci.slice(2, 4),
        promotion: uci.length > 4 ? uci[4] : undefined,
      });
      if (mv) {
        const aiColor = app.playerColor === 'white' ? 'black' : 'white';
        app.movesUci.push(uci);
        app.movesSan.push(mv.san);
        app.viewedPly = null;
        if (!app.isUnlimited) {
          app.clocks[aiColor] += app.incrementSec;
          app.lastTickTs = performance.now();
        }
      }
    }

    app.aiThinking = false;
    syncBoardAndHUD();

    if (data.game_over) {
      finishLocalMatch(data.result || '1/2-1/2', data.termination || 'threefold_repetition');
      return;
    }
    const over = checkLocalGameOver();
    if (over) {
      finishLocalMatch(over.result, over.termination);
      return;
    }

    if (app.hintsActive) scheduleHintCountdown();
  } catch (err) {
    app.aiThinking = false;
    syncBoardAndHUD();
    showToast(`Lỗi AI: ${err.message}`);
  }
}

async function finishLocalMatch(result, termination) {
  if (app.gameStatus === 'finished') return;
  app.gameStatus = 'finished';
  app.aiThinking = false;
  app.lastResult = result;
  app.lastTermination = termination;
  stopLocalClockLoop();
  stopLabLoop();
  stopHintCountdown();
  recordSessionScore(app.mode, result);
  syncBoardAndHUD();

  document.getElementById('resign-confirm-modal')?.classList.add('hidden');
  const names = getSideNames();
  if (app.movesUci.length > 0) {
    try {
      const resp = await fetch('/api/games', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...getAuthHeaders() },
        body: JSON.stringify({
          mode: app.mode,
          white_name: names.white,
          black_name: names.black,
          difficulty: app.mode === 'sf_vs_llm' ? app.lab.llmDifficulty : app.aiDifficulty,
          time_control: app.timeControlId,
          result,
          termination,
          moves: app.movesUci,
          player_color: app.mode === 'ai' ? app.playerColor : null,
        }),
      });
      const saved = await resp.json();
      if (resp.ok && saved.id) app.lastSavedGameId = saved.id;
      if (resp.ok && saved.user) {
        app.authUser = saved.user;
        syncAuthUI();
      }
      app.lastEloDelta = typeof saved.elo_delta === 'number' ? saved.elo_delta : null;
    } catch {
      // ignore
    }
  }

  openGameOverModal(result, termination);
}

async function fetchHintsNow(runId) {
  if (!isPlayerTurnAI() || !app.hintsActive) return;
  app.hintFetching = true;
  renderHintArrowsAndCards();
  try {
    const resp = await fetch('/api/hint', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ moves: app.movesUci, difficulty: app.aiDifficulty, top_k: 3 }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Không lấy được gợi ý.');
    if (runId !== app.hintRunId || !app.hintsActive || !isPlayerTurnAI()) return;
    app.hintFetching = false;
    app.currentHints = data.hints || [];
    app.selectedHintIdx = null;
    renderHintArrowsAndCards();
  } catch (err) {
    app.hintFetching = false;
    renderHintArrowsAndCards();
    showToast(`Lỗi gợi ý: ${err.message}`);
  }
}

// CHẾ ĐỘ ẨN: LAB CHESSLLM VS STOCKFISH
function startLabMatch() {
  closeWebSocket();
  stopLocalClockLoop();
  stopLabLoop();
  clearHintsUI(true);
  hideAlertBanner();
  hideAllSetupModals();
  document.getElementById('pvp-invite-banner').classList.add('hidden');
  document.getElementById('gameover-modal').classList.add('hidden');

  const llmDiff = document.getElementById('lab-llm-tier').value || 'gm';
  const diffObj = app.meta.difficulties.find((d) => d.id === llmDiff) || { id: 'gm', label: 'GM' };
  const sfElo = Number(document.getElementById('lab-sf-elo').value) || 1800;
  let llmColor = document.getElementById('lab-llm-color').value || 'white';
  if (llmColor === 'random') llmColor = Math.random() < 0.5 ? 'white' : 'black';
  const delayMs = Number(document.getElementById('lab-delay-ms').value) || 650;

  app.mode = 'sf_vs_llm';
  app.lab = {
    llmDifficulty: diffObj.id,
    llmLabel: diffObj.label,
    llmColor,
    sfElo,
    delayMs,
    timer: null,
    runId: app.lab.runId + 1,
  };
  app.chess = new Chess();
  app.movesUci = [];
  app.movesSan = [];
  app.viewedPly = null;
  app.playerColor = 'spectator';
  app.orientation = llmColor;
  app.isUnlimited = false;
  app.timeControlId = 'blitz';
  app.timeControlLabel = `SF ${sfElo}`;
  app.aiThinking = false;
  app.gameStatus = 'active';
  app.lastSavedGameId = null;

  document.getElementById('arena-tc-badge').textContent = 'Máy vs Máy';

  switchView('arena', { hash: '#lab' });
  syncBoardAndHUD();
  stepLabMatch(app.lab.runId);
}

async function stepLabMatch(runId) {
  if (runId !== app.lab.runId || app.mode !== 'sf_vs_llm' || app.gameStatus !== 'active') return;
  const turnColor = app.chess.turn() === 'w' ? 'white' : 'black';
  const isLlmTurn = turnColor === app.lab.llmColor;

  app.aiThinking = true;
  syncBoardAndHUD();

  try {
    const endpoint = isLlmTurn ? '/api/ai-move' : '/api/stockfish-move';
    const payload = isLlmTurn
      ? { moves: app.movesUci, difficulty: app.lab.llmDifficulty }
      : { moves: app.movesUci, elo: app.lab.sfElo, time_limit: 0.05 };

    const resp = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Engine lỗi.');
    if (runId !== app.lab.runId || app.gameStatus !== 'active') return;

    const uci = data.uci || '';
    if (uci.length >= 4) {
      const mv = app.chess.move({
        from: uci.slice(0, 2),
        to: uci.slice(2, 4),
        promotion: uci.length > 4 ? uci[4] : undefined,
      });
      if (mv) {
        app.movesUci.push(uci);
        app.movesSan.push(mv.san);
      }
    }

    app.aiThinking = false;
    syncBoardAndHUD();

    if (data.game_over) {
      finishLocalMatch(data.result || '1/2-1/2', data.termination || 'threefold_repetition');
      return;
    }
    const over = checkLocalGameOver();
    if (over) {
      finishLocalMatch(over.result, over.termination);
      return;
    }

    app.lab.timer = setTimeout(() => stepLabMatch(runId), app.lab.delayMs);
  } catch (err) {
    app.aiThinking = false;
    app.gameStatus = 'paused';
    syncBoardAndHUD();
    showToast(`Lab tạm dừng: ${err.message}`);
  }
}

// CHẾ ĐỘ 2: PHÒNG PVP WEBSOCKET
async function createPvPRoom() {
  const creatorName = (document.getElementById('pvp-player-name').value.trim() || 'Người chơi 1').slice(0, 18);
  try {
    const resp = await fetch('/api/rooms', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        time_control: app.lobby.pvpTimeControl,
        creator_color: app.lobby.pvpColor,
        creator_name: creatorName,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Tạo phòng thất bại.');

    sessionStorage.setItem(`chessllm_token_${data.room_id}`, data.player_token);
    history.replaceState({ view: 'arena', roomId: data.room_id }, '', `/room/${data.room_id}`);
    connectPvPRoom(data.room_id, data.player_token, creatorName, { keepSetupModalOpen: true });
  } catch (err) {
    showToast(`Lỗi tạo phòng: ${err.message}`);
  }
}

function connectPvPRoom(roomId, token = null, name = '', opts = {}) {
  closeWebSocket();
  stopLabLoop();
  stopLocalClockLoop();
  clearHintsUI(true);
  hideAlertBanner();
  document.getElementById('gameover-modal').classList.add('hidden');
  document.getElementById('ai-setup-modal').classList.add('hidden');
  document.getElementById('lab-modal').classList.add('hidden');

  const code = roomId.trim().toUpperCase();
  const savedToken = token || sessionStorage.getItem(`chessllm_token_${code}`) || '';
  const displayName = (name || document.getElementById('pvp-player-name').value.trim() || 'Người chơi').slice(0, 18);

  app.mode = 'pvp';
  app.roomId = code;
  app.chess = new Chess();
  app.movesUci = [];
  app.movesSan = [];
  app.viewedPly = null;
  app.isUnlimited = false;
  app.gameStatus = 'waiting';
  app.lastSavedGameId = null;

  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const qs = new URLSearchParams();
  if (savedToken) qs.set('token', savedToken);
  const finalName = displayName || (app.authUser ? app.authUser.username : '');
  if (finalName) qs.set('name', finalName);
  if (app.authToken) qs.set('auth_token', app.authToken);
  const wsUrl = `${proto}//${location.host}/ws/room/${code}?${qs.toString()}`;

  switchView('arena');

  const inviteUrl = `${location.origin}/room/${code}`;
  document.getElementById('invite-room-code').textContent = code;
  document.getElementById('invite-room-url').textContent = inviteUrl;
  document.getElementById('pvp-modal-room-code').textContent = code;
  document.getElementById('pvp-modal-room-url').textContent = inviteUrl;

  if (opts.keepSetupModalOpen) {
    document.getElementById('pvp-setup-modal').classList.remove('hidden');
    document.getElementById('pvp-modal-invite').classList.remove('hidden');
    document.getElementById('pvp-invite-banner').classList.add('hidden');
  } else {
    document.getElementById('pvp-setup-modal').classList.add('hidden');
    document.getElementById('pvp-modal-invite').classList.add('hidden');
    document.getElementById('pvp-invite-banner').classList.remove('hidden');
  }

  const ws = new WebSocket(wsUrl);
  app.ws = ws;

  ws.onmessage = (ev) => handlePvPMessage(JSON.parse(ev.data));
  ws.onclose = (ev) => {
    if (ev.code === 4004) { showToast(`Không tìm thấy phòng ${code}.`); goHomeToLobby(); }
  };
  ws.onerror = () => showToast('Mất kết nối WebSocket tới phòng đấu.');
}

function applyRoomSnapshot(st) {
  app.gameStatus = st.status;
  app.timeControlId = st.time_control;
  app.timeControlLabel = st.time_control_label || st.time_control;
  document.getElementById('arena-tc-badge').textContent = app.timeControlLabel;

  app.chess = new Chess();
  for (const uci of st.moves_uci || []) {
    app.chess.move({
      from: uci.slice(0, 2),
      to: uci.slice(2, 4),
      promotion: uci.length > 4 ? uci[4] : undefined,
    });
  }
  app.movesUci = st.moves_uci || [];
  app.movesSan = st.moves_san || [];
  app.clocks = { white: st.clocks?.white ?? 180, black: st.clocks?.black ?? 180 };
  app.pvpPlayers = st.players || app.pvpPlayers;
  app.lastTickTs = performance.now();

  const setupOpen = !document.getElementById('pvp-setup-modal').classList.contains('hidden');
  if (st.status !== 'waiting') {
    document.getElementById('pvp-setup-modal').classList.add('hidden');
    document.getElementById('pvp-modal-invite').classList.add('hidden');
    document.getElementById('pvp-invite-banner').classList.add('hidden');
  } else {
    document.getElementById('pvp-invite-banner').classList.toggle('hidden', setupOpen);
  }

  if (st.status === 'active') startLocalClockLoop();
  else stopLocalClockLoop();

  updatePvPReadyModal();
  syncBoardAndHUD();
}

function updatePvPReadyModal() {
  const modal = document.getElementById('pvp-ready-modal');
  if (!modal) return;
  if (app.mode !== 'pvp' || app.gameStatus !== 'ready_check') {
    modal.classList.add('hidden');
    return;
  }
  const w = app.pvpPlayers.white || {};
  const b = app.pvpPlayers.black || {};
  document.getElementById('pvp-ready-subtitle').textContent = `Phòng #${app.roomId || '------'} · ${app.timeControlLabel || ''}`;
  document.getElementById('pvp-ready-white-name').textContent = w.name || 'Người chơi 1';
  document.getElementById('pvp-ready-black-name').textContent = b.name || 'Người chơi 2';

  const wPill = document.getElementById('pvp-ready-white-status');
  const bPill = document.getElementById('pvp-ready-black-status');
  wPill.textContent = w.ready ? 'Đã sẵn sàng' : (w.connected ? 'Chờ xác nhận' : 'Mất kết nối');
  bPill.textContent = b.ready ? 'Đã sẵn sàng' : (b.connected ? 'Chờ xác nhận' : 'Mất kết nối');
  wPill.classList.toggle('is-ready', Boolean(w.ready));
  bPill.classList.toggle('is-ready', Boolean(b.ready));
  document.getElementById('pvp-ready-white-box').classList.toggle('is-ready', Boolean(w.ready));
  document.getElementById('pvp-ready-black-box').classList.toggle('is-ready', Boolean(b.ready));

  const readyBtn = document.getElementById('btn-pvp-ready');
  const actionsWrap = document.getElementById('pvp-ready-actions');
  const hintEl = document.getElementById('pvp-ready-hint');

  if (app.playerColor === 'spectator') {
    actionsWrap.classList.add('hidden');
    hintEl.textContent = 'Đang chờ hai người chơi xác nhận Sẵn sàng để bắt đầu ván đấu.';
  } else {
    actionsWrap.classList.remove('hidden');
    const myReady = Boolean(app.pvpPlayers[app.playerColor]?.ready);
    readyBtn.disabled = myReady;
    readyBtn.textContent = myReady ? 'Đã sẵn sàng · Chờ đối thủ...' : 'Sẵn sàng';
    hintEl.textContent = 'Đồng hồ sẽ bắt đầu tính giờ ngay khi cả hai bấm Sẵn sàng.';
  }

  modal.classList.remove('hidden');
}

function handlePvPMessage(msg) {
  if (msg.type === 'joined') {
    app.playerColor = msg.role;
    app.orientation = msg.role === 'black' ? 'black' : 'white';
    if (msg.player_token) {
      app.playerToken = msg.player_token;
      sessionStorage.setItem(`chessllm_token_${app.roomId}`, msg.player_token);
    }
    if (msg.state) applyRoomSnapshot(msg.state);
    if (msg.state?.status === 'waiting') {
      showToast(`Đã tạo phòng #${app.roomId} — gửi link cho bạn bè!`);
    } else {
      showToast(msg.role === 'spectator' ? 'Đang xem với tư cách khán giả.' : `Vào phòng với quân ${msg.role === 'white' ? 'Trắng' : 'Đen'}!`);
    }
  } else if (msg.type === 'state') {
    applyRoomSnapshot(msg);
  } else if (msg.type === 'clock') {
    if (msg.clocks) {
      app.clocks = {
        white: msg.clocks.white ?? app.clocks.white,
        black: msg.clocks.black ?? app.clocks.black,
      };
      app.lastTickTs = performance.now();
      renderClocks();
    }
  } else if (msg.type === 'match_started') {
    if (msg.state) applyRoomSnapshot(msg.state);
    showToast('Cả hai đã sẵn sàng — Ván đấu bắt đầu!');
  } else if (msg.type === 'ready_cancelled') {
    if (msg.state) applyRoomSnapshot(msg.state);
    showToast('Đối thủ đã rời phòng. Đang chờ người chơi mới.');
  } else if (msg.type === 'move_applied') {
    app.viewedPly = null;
    if (msg.state) applyRoomSnapshot(msg.state);
    hideAlertBanner();
  } else if (msg.type === 'draw_offered') {
    if (msg.from !== app.playerColor && app.playerColor !== 'spectator') {
      showAlertBanner('Đối thủ đề nghị hòa.', true);
    } else {
      showToast('Đã gửi lời cầu hòa.');
    }
  } else if (msg.type === 'draw_declined') {
    hideAlertBanner();
    showToast('Lời cầu hòa bị từ chối.');
  } else if (msg.type === 'opponent_disconnected') {
    if (app.pvpPlayers[msg.color]) app.pvpPlayers[msg.color].connected = false;
    syncBoardAndHUD();
    showAlertBanner(`Đối thủ mất kết nối (xử thua sau ${msg.grace_sec || 30}s).`, false);
  } else if (msg.type === 'opponent_reconnected') {
    if (app.pvpPlayers[msg.color]) app.pvpPlayers[msg.color].connected = true;
    syncBoardAndHUD();
    hideAlertBanner();
    showToast('Đối thủ đã kết nối lại!');
  } else if (msg.type === 'game_over') {
    document.getElementById('resign-confirm-modal')?.classList.add('hidden');
    if (msg.state) applyRoomSnapshot(msg.state);
    app.lastResult = msg.result;
    app.lastTermination = msg.termination;
    app.lastSavedGameId = msg.saved_game_id || null;
    recordSessionScore('pvp', msg.result);
    syncBoardAndHUD();
    hideAlertBanner();
    openGameOverModal(msg.result, msg.termination);
  } else if (msg.type === 'error') {
    showToast(msg.message || 'Thao tác không hợp lệ.');
    syncBoardAndHUD();
  }
}

// ALERT, MODAL & TẠM DỪNG
function showAlertBanner(text, withDrawButtons) {
  document.getElementById('arena-alert-text').textContent = text;
  document.getElementById('draw-offer-actions').classList.toggle('hidden', !withDrawButtons);
  document.getElementById('arena-alert-banner').classList.remove('hidden');
}

function hideAlertBanner() {
  document.getElementById('arena-alert-banner').classList.add('hidden');
}

function openGameOverModal(result, termination) {
  document.getElementById('modal-result-score').textContent = result.replace('-', ' - ');
  document.getElementById('modal-result-title').textContent = TERMINATION_VI[termination] || 'Kết thúc ván đấu';
  let desc = 'Ván đấu khép lại với tỷ số hòa.';
  if (result === '1-0') desc = 'Quân Trắng giành chiến thắng.';
  else if (result === '0-1') desc = 'Quân Đen giành chiến thắng.';
  document.getElementById('modal-result-desc').textContent = desc;
  const eloBadge = document.getElementById('modal-elo-badge');
  if (eloBadge) {
    if (app.authUser && typeof app.lastEloDelta === 'number') {
      const sign = app.lastEloDelta > 0 ? '+' : '';
      const cls = app.lastEloDelta > 0 ? 'pos' : app.lastEloDelta < 0 ? 'neg' : 'neu';
      eloBadge.className = `elo-delta-badge mono ${cls}`;
      eloBadge.textContent = `Elo: ${app.authUser.elo} (${sign}${app.lastEloDelta})`;
    } else {
      eloBadge.className = 'elo-delta-badge mono hidden';
    }
  }
  document.getElementById('btn-modal-rematch').classList.toggle('hidden', app.mode === 'pvp');
  document.getElementById('gameover-modal').classList.remove('hidden');
}

function togglePause() {
  if (app.mode === 'pvp') return;
  if (app.gameStatus === 'active') {
    app.gameStatus = 'paused';
    if (app.mode === 'sf_vs_llm') stopLabLoop();
    syncBoardAndHUD();
  } else if (app.gameStatus === 'paused') {
    app.gameStatus = 'active';
    app.lastTickTs = performance.now();
    syncBoardAndHUD();
    if (app.mode === 'sf_vs_llm') {
      app.lab.runId += 1;
      stepLabMatch(app.lab.runId);
    } else if (app.mode === 'ai') {
      const turnColor = app.chess.turn() === 'w' ? 'white' : 'black';
      if (turnColor !== app.playerColor) requestAIMove();
    }
  }
}

function doUndo() {
  if (app.mode !== 'ai' || app.aiThinking || (app.gameStatus !== 'active' && app.gameStatus !== 'paused')) return;
  if (app.movesUci.length === 0) { showToast('Chưa có nước để hoàn tác.'); return; }
  const steps = app.movesUci.length >= 2 ? 2 : 1;
  for (let i = 0; i < steps; i++) app.chess.undo();
  app.movesUci.splice(-steps, steps);
  app.movesSan.splice(-steps, steps);
  app.viewedPly = null;
  clearHintsUI(false);
  syncBoardAndHUD();
  if (app.hintsActive) scheduleHintCountdown();
}

let labAutoPausedForConfirm = false;

function closeResignConfirmModal(resumeIfAutoPaused = true) {
  const modal = document.getElementById('resign-confirm-modal');
  if (modal) modal.classList.add('hidden');
  if (resumeIfAutoPaused && labAutoPausedForConfirm) {
    labAutoPausedForConfirm = false;
    if (app.mode === 'sf_vs_llm' && app.gameStatus === 'paused') {
      app.gameStatus = 'active';
      syncBoardAndHUD();
      app.lab.runId += 1;
      stepLabMatch(app.lab.runId);
    }
  } else if (!resumeIfAutoPaused) {
    labAutoPausedForConfirm = false;
  }
}

function requestResignOrStop() {
  if (app.gameStatus !== 'active' && app.gameStatus !== 'paused') return;
  if (app.mode === 'pvp' && app.playerColor === 'spectator') return;
  const isLab = app.mode === 'sf_vs_llm';
  if (isLab && app.gameStatus === 'active') {
    labAutoPausedForConfirm = true;
    app.gameStatus = 'paused';
    stopLabLoop();
    syncBoardAndHUD();
  } else {
    labAutoPausedForConfirm = false;
  }
  document.getElementById('resign-confirm-title').textContent = isLab ? 'Hủy trận đấu máy?' : 'Xác nhận đầu hàng?';
  document.getElementById('resign-confirm-desc').textContent = isLab
    ? 'Trận đấu giữa ChessLLM và Stockfish sẽ kết thúc ngay.'
    : 'Bạn sẽ chịu thua ván đấu này ngay lập tức.';
  document.getElementById('btn-cancel-resign').textContent = isLab ? 'Tiếp tục' : 'Hủy';
  document.getElementById('btn-confirm-resign').textContent = isLab ? 'Hủy trận' : 'Đầu hàng';
  document.getElementById('resign-confirm-modal').classList.remove('hidden');
}

function executeResignOrStop() {
  closeResignConfirmModal(false);
  if (app.gameStatus !== 'active' && app.gameStatus !== 'paused') return;
  if (app.mode === 'sf_vs_llm') {
    stopLabLoop();
    finishLocalMatch('1/2-1/2', 'resign');
  } else if (app.mode === 'ai') {
    finishLocalMatch(app.playerColor === 'white' ? '0-1' : '1-0', 'resign');
  } else if (app.ws && app.ws.readyState === WebSocket.OPEN) {
    app.ws.send(JSON.stringify({ type: 'resign' }));
  }
}

// GẮN SỰ KIỆN GIAO DIỆN & PHÍM TẮT
document.getElementById('btn-back-lobby').addEventListener('click', () => goHomeToLobby());

document.getElementById('btn-arena-analyze').addEventListener('click', () => {
  const names = getSideNames();
  reviewModule.analyzePayload({
    moves: app.movesUci,
    gameId: app.lastSavedGameId,
    orientation: app.orientation,
    headers: { White: names.white, Black: names.black, Result: app.lastResult || '*' },
  });
});

document.getElementById('brand-home').addEventListener('click', () => {
  const inArenaActive = getCurrentView() === 'arena' && (app.gameStatus === 'active' || app.gameStatus === 'paused');
  if (inArenaActive) return;
  if (getCurrentView() !== 'lobby') goHomeToLobby();
});

const toggleHelpModal = () => document.getElementById('help-modal').classList.toggle('hidden');
document.getElementById('btn-help-toggle').addEventListener('click', toggleHelpModal);
document.getElementById('btn-lobby-help').addEventListener('click', toggleHelpModal);
document.getElementById('btn-close-help').addEventListener('click', () => {
  document.getElementById('help-modal').classList.add('hidden');
});

document.getElementById('btn-close-ai-setup').addEventListener('click', () => {
  document.getElementById('ai-setup-modal').classList.add('hidden');
  if (app.gameStatus === 'idle') goHomeToLobby();
});
document.getElementById('btn-close-pvp-setup').addEventListener('click', () => {
  document.getElementById('pvp-setup-modal').classList.add('hidden');
  if (app.gameStatus === 'idle' || app.gameStatus === 'waiting') goHomeToLobby();
});
document.getElementById('btn-close-lab').addEventListener('click', () => {
  document.getElementById('lab-modal').classList.add('hidden');
  if (app.gameStatus === 'idle') goHomeToLobby();
});
document.getElementById('btn-start-lab').addEventListener('click', startLabMatch);

document.getElementById('ai-hint-enabled').addEventListener('change', (ev) => {
  if (app.lobby.aiTimeControl !== 'unlimited') {
    app.lobby.aiHintsEnabled = Boolean(ev.target.checked);
  }
});

const bindSegGroup = (id, key) => {
  const el = document.getElementById(id);
  el.querySelectorAll('.seg-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      app.lobby[key] = btn.dataset.value;
      el.querySelectorAll('.seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
    });
  });
};
bindSegGroup('ai-color-group', 'aiColor');
bindSegGroup('pvp-color-group', 'pvpColor');

document.getElementById('btn-start-ai').addEventListener('click', startAIGame);
document.getElementById('btn-create-room').addEventListener('click', createPvPRoom);

document.getElementById('btn-copy-modal-invite').addEventListener('click', async () => {
  const url = document.getElementById('pvp-modal-room-url').textContent;
  try { await navigator.clipboard.writeText(url); showToast('Đã copy link mời!'); }
  catch { showToast(`Link: ${url}`); }
});
document.getElementById('btn-cancel-modal-room').addEventListener('click', () => {
  closeWebSocket();
  if (app.roomId) sessionStorage.removeItem(`chessllm_token_${app.roomId}`);
  app.roomId = null;
  app.gameStatus = 'idle';
  document.getElementById('pvp-modal-invite').classList.add('hidden');
  history.replaceState({ view: 'arena', hash: '#pvp' }, '', '#pvp');
  showToast('Đã hủy phòng chờ.');
});

document.getElementById('btn-join-room').addEventListener('click', () => {
  const code = document.getElementById('join-room-code').value.trim().toUpperCase();
  if (code.length < 4) { showToast('Nhập mã phòng hợp lệ (6 ký tự).'); return; }
  history.pushState({ view: 'arena', roomId: code }, '', `/room/${code}`);
  connectPvPRoom(code);
});

const pgnFileInput = document.getElementById('free-pgn-file');
document.getElementById('btn-upload-pgn').addEventListener('click', () => {
  pgnFileInput.value = '';
  pgnFileInput.click();
});
pgnFileInput.addEventListener('change', async (ev) => {
  const file = ev.target.files?.[0];
  if (!file) return;
  try {
    const text = await file.text();
    const ta = document.getElementById('free-analyze-input');
    ta.value = text.replace(/^\uFEFF/, '').trim();
    ta.readOnly = true;
    ta.classList.add('is-locked');
    const chip = document.getElementById('free-pgn-chip');
    const nameEl = document.getElementById('free-pgn-filename');
    if (nameEl) nameEl.textContent = file.name;
    if (chip) chip.classList.remove('hidden');
    showToast(`Đã nạp file "${file.name}".`);
  } catch {
    showToast('Không đọc được file biên bản.');
  }
});

document.getElementById('btn-clear-pgn-file').addEventListener('click', () => {
  const ta = document.getElementById('free-analyze-input');
  ta.value = '';
  ta.readOnly = false;
  ta.classList.remove('is-locked');
  pgnFileInput.value = '';
  const nameEl = document.getElementById('free-pgn-filename');
  if (nameEl) nameEl.textContent = '';
  document.getElementById('free-pgn-chip').classList.add('hidden');
});

document.getElementById('btn-free-analyze').addEventListener('click', () => {
  const raw = document.getElementById('free-analyze-input').value.trim();
  if (!raw) { showToast('Dán biên bản .pgn hoặc tải file lên để phân tích.'); return; }
  const tokens = raw.split(/\s+/);
  const looksLikeUci = tokens.every((t) => /^[a-h][1-8][a-h][1-8][qrbn]?$/i.test(t));
  if (looksLikeUci) reviewModule.analyzePayload({ moves: tokens.map((t) => t.toLowerCase()) });
  else reviewModule.analyzePayload({ pgn: raw });
});

document.getElementById('btn-refresh-games').addEventListener('click', loadRecentGames);

document.getElementById('btn-copy-invite').addEventListener('click', async () => {
  const url = document.getElementById('invite-room-url').textContent;
  try { await navigator.clipboard.writeText(url); showToast('Đã copy link mời!'); }
  catch { showToast(`Link: ${url}`); }
});

document.getElementById('btn-pause').addEventListener('click', togglePause);
document.getElementById('btn-hint').addEventListener('click', toggleHintsMode);
document.getElementById('btn-undo').addEventListener('click', doUndo);
document.getElementById('btn-offer-draw').addEventListener('click', () => {
  if (app.ws && app.ws.readyState === WebSocket.OPEN) app.ws.send(JSON.stringify({ type: 'offer_draw' }));
});
document.getElementById('btn-accept-draw').addEventListener('click', () => {
  if (app.ws && app.ws.readyState === WebSocket.OPEN) app.ws.send(JSON.stringify({ type: 'accept_draw' }));
});
document.getElementById('btn-decline-draw').addEventListener('click', () => {
  if (app.ws && app.ws.readyState === WebSocket.OPEN) app.ws.send(JSON.stringify({ type: 'decline_draw' }));
  hideAlertBanner();
});
document.getElementById('btn-resign').addEventListener('click', requestResignOrStop);
document.getElementById('btn-cancel-resign').addEventListener('click', () => closeResignConfirmModal(true));
document.getElementById('btn-confirm-resign').addEventListener('click', executeResignOrStop);

document.getElementById('btn-pvp-ready').addEventListener('click', () => {
  if (app.ws && app.ws.readyState === WebSocket.OPEN) {
    app.ws.send(JSON.stringify({ type: 'ready' }));
  }
});
document.getElementById('btn-pvp-leave-ready').addEventListener('click', () => {
  if (app.ws && app.ws.readyState === WebSocket.OPEN) {
    try { app.ws.send(JSON.stringify({ type: 'cancel_ready' })); } catch {}
  }
  if (app.roomId) sessionStorage.removeItem(`chessllm_token_${app.roomId}`);
  goHomeToLobby();
});

document.getElementById('btn-new-match').addEventListener('click', () => {
  if (app.mode === 'ai') {
    syncAIHintToggleForTimeControl();
    document.getElementById('ai-setup-modal').classList.remove('hidden');
  } else if (app.mode === 'sf_vs_llm') {
    document.getElementById('lab-modal').classList.remove('hidden');
  } else {
    openPvPSetupScreen();
  }
});

document.getElementById('btn-modal-analyze').addEventListener('click', () => {
  document.getElementById('gameover-modal').classList.add('hidden');
  const names = getSideNames();
  reviewModule.analyzePayload({
    moves: app.movesUci,
    gameId: app.lastSavedGameId,
    orientation: app.orientation,
    headers: { White: names.white, Black: names.black, Result: app.lastResult || '*' },
  });
});
document.getElementById('btn-modal-rematch').addEventListener('click', () => {
  document.getElementById('gameover-modal').classList.add('hidden');
  if (app.mode === 'sf_vs_llm') startLabMatch();
  else startAIGame();
});
document.getElementById('btn-modal-lobby').addEventListener('click', () => goHomeToLobby());

window.addEventListener('keydown', (ev) => {
  if (ev.ctrlKey && ev.shiftKey && ev.key.toLowerCase() === 's') {
    ev.preventDefault();
    const inArenaActive = getCurrentView() === 'arena' && (app.gameStatus === 'active' || app.gameStatus === 'paused');
    if (inArenaActive) {
      showToast('Hãy kết thúc ván hiện tại trước khi mở Lab.');
      return;
    }
    openLabSetupScreen();
    return;
  }
  if (ev.key === 'Escape') {
    document.getElementById('help-modal').classList.add('hidden');
    closeResignConfirmModal(true);
    if (!document.getElementById('ai-setup-modal').classList.contains('hidden')) {
      document.getElementById('ai-setup-modal').classList.add('hidden');
      if (app.gameStatus === 'idle') goHomeToLobby();
    } else if (!document.getElementById('pvp-setup-modal').classList.contains('hidden')) {
      document.getElementById('pvp-setup-modal').classList.add('hidden');
      if (app.gameStatus === 'idle' || app.gameStatus === 'waiting') goHomeToLobby();
    } else if (!document.getElementById('lab-modal').classList.contains('hidden')) {
      document.getElementById('lab-modal').classList.add('hidden');
      if (app.gameStatus === 'idle') goHomeToLobby();
    }
    return;
  }
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) return;

  if (getCurrentView() !== 'arena' || app.gameStatus === 'idle') return;

  const k = ev.key.toLowerCase();
  if (ev.code === 'Space') { ev.preventDefault(); togglePause(); }
  else if (k === 'f') { toggleHintsMode(); }
  else if (k === 'z') { doUndo(); }
  else if (k === 'g') { requestResignOrStop(); }
  else if (k === 'r' && app.mode === 'ai') { startAIGame(); }
  else if (ev.key === 'ArrowLeft' && app.movesUci.length > 0) {
    ev.preventDefault();
    const cur = app.viewedPly === null ? app.movesUci.length : app.viewedPly;
    app.viewedPly = Math.max(0, cur - 1);
    syncBoardAndHUD();
  } else if (ev.key === 'ArrowRight' && app.viewedPly !== null) {
    ev.preventDefault();
    const next = app.viewedPly + 1;
    app.viewedPly = next >= app.movesUci.length ? null : next;
    syncBoardAndHUD();
  }
});


// Quản lý tài khoản, hồ sơ Elo và lọc lịch sử cá nhân
function getAuthHeaders() {
  return app.authToken ? { Authorization: `Bearer ${app.authToken}` } : {};
}

function formatGameEloTag(g) {
  const delta = g.white_elo_delta ?? g.black_elo_delta;
  if (typeof delta !== 'number') return '';
  const sign = delta > 0 ? '+' : '';
  const cls = delta >= 0 ? 'pos' : 'neg';
  return `<span class="elo-mini-tag mono ${cls}">${sign}${delta}</span>`;
}

function syncAuthUI() {
  const topBtn = document.getElementById('btn-auth-topbar');
  const lobBtn = document.getElementById('btn-auth-lobby');
  const topLbl = document.getElementById('auth-topbar-label');
  const lobLbl = document.getElementById('auth-lobby-label');
  const filterTabs = document.getElementById('history-filter-tabs');
  const pvpNameInput = document.getElementById('pvp-creator-name');

  if (app.authUser) {
    const label = `${app.authUser.username} · ${app.authUser.elo}`;
    if (topLbl) topLbl.textContent = label;
    if (lobLbl) lobLbl.textContent = label;
    topBtn?.classList.add('is-logged-in');
    lobBtn?.classList.add('is-logged-in');
    filterTabs?.classList.remove('hidden');
    if (pvpNameInput && (!pvpNameInput.value || pvpNameInput.value === 'Người chơi 1')) {
      pvpNameInput.value = app.authUser.username;
    }
  } else {
    if (topLbl) topLbl.textContent = 'Đăng nhập';
    if (lobLbl) lobLbl.textContent = 'Đăng nhập';
    topBtn?.classList.remove('is-logged-in');
    lobBtn?.classList.remove('is-logged-in');
    filterTabs?.classList.add('hidden');
    app.historyMineOnly = false;
  }
}

async function restoreAuthSession() {
  if (!app.authToken) {
    syncAuthUI();
    return;
  }
  try {
    const resp = await fetch('/api/auth/me', { headers: getAuthHeaders() });
    if (resp.ok) {
      app.authUser = await resp.json();
    } else {
      app.authToken = null;
      app.authUser = null;
      localStorage.removeItem('chessllm_auth_token');
    }
  } catch {
    // Giữ nguyên trạng thái nếu mất kết nối tạm thời
  }
  syncAuthUI();
}

function setAuthModalMode(mode) {
  app.authMode = mode === 'register' ? 'register' : 'login';
  const isReg = app.authMode === 'register';
  document.getElementById('tab-auth-login')?.classList.toggle('active', !isReg);
  document.getElementById('tab-auth-register')?.classList.toggle('active', isReg);
  document.getElementById('auth-modal-title').textContent = isReg
    ? 'Tạo tài khoản mới'
    : 'Đăng nhập ChessLLM';
  document.getElementById('btn-auth-submit').textContent = isReg ? 'Đăng ký' : 'Đăng nhập';
  document.getElementById('auth-error-msg')?.classList.add('hidden');
}

function openAuthOrProfile() {
  if (app.authUser) {
    openProfileModal();
  } else {
    setAuthModalMode('login');
    document.getElementById('auth-modal')?.classList.remove('hidden');
    document.getElementById('auth-username')?.focus();
  }
}

async function openProfileModal() {
  if (!app.authUser) return;
  await restoreAuthSession();
  if (!app.authUser) return;
  document.getElementById('profile-username').textContent = app.authUser.username;
  document.getElementById('profile-elo').textContent = String(app.authUser.elo);
  document.getElementById('profile-games').textContent = String(app.authUser.games_played);
  document.getElementById('profile-wins').textContent = String(app.authUser.wins);
  document.getElementById('profile-draws').textContent = String(app.authUser.draws);
  document.getElementById('profile-losses').textContent = String(app.authUser.losses);
  document.getElementById('profile-modal')?.classList.remove('hidden');

  const lbEl = document.getElementById('profile-leaderboard');
  if (lbEl) {
    try {
      const resp = await fetch('/api/leaderboard?limit=8');
      const rows = await resp.json();
      if (!rows.length) {
        lbEl.innerHTML = '<div class="empty-state">Chưa có kỳ thủ nào.</div>';
      } else {
        lbEl.innerHTML = rows
          .map((u, idx) => {
            const isMe = app.authUser && u.id === app.authUser.id;
            return `<div class="lb-row ${isMe ? 'is-me' : ''}">
              <span>#${idx + 1} ${escapeHtml(u.username)}</span>
              <span class="mono">${escapeHtml(u.elo)} Elo (${escapeHtml(u.wins)}W/${escapeHtml(u.draws)}D/${escapeHtml(u.losses)}L)</span>
            </div>`;
          })
          .join('');
      }
    } catch {
      lbEl.innerHTML = '<div class="empty-state">Không tải được bảng xếp hạng.</div>';
    }
  }
}

function initAuthControls() {
  document.getElementById('btn-auth-topbar')?.addEventListener('click', openAuthOrProfile);
  document.getElementById('btn-auth-lobby')?.addEventListener('click', openAuthOrProfile);
  document.getElementById('btn-close-auth')?.addEventListener('click', () => {
    document.getElementById('auth-modal')?.classList.add('hidden');
  });
  document.getElementById('btn-close-profile')?.addEventListener('click', () => {
    document.getElementById('profile-modal')?.classList.add('hidden');
  });
  document.getElementById('tab-auth-login')?.addEventListener('click', () => setAuthModalMode('login'));
  document.getElementById('tab-auth-register')?.addEventListener('click', () => setAuthModalMode('register'));

  document.getElementById('auth-form')?.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const errEl = document.getElementById('auth-error-msg');
    const submitBtn = document.getElementById('btn-auth-submit');
    const username = document.getElementById('auth-username').value.trim();
    const password = document.getElementById('auth-password').value;
    errEl.classList.add('hidden');
    submitBtn.disabled = true;
    try {
      const endpoint = app.authMode === 'register' ? '/api/auth/register' : '/api/auth/login';
      const resp = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username, password }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || 'Xác thực thất bại.');
      }
      app.authToken = data.token;
      app.authUser = data.user;
      localStorage.setItem('chessllm_auth_token', data.token);
      syncAuthUI();
      document.getElementById('auth-modal')?.classList.add('hidden');
      document.getElementById('auth-password').value = '';
      showToast(`Chào mừng ${data.user.username} (${data.user.elo} Elo)!`);
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove('hidden');
    } finally {
      submitBtn.disabled = false;
    }
  });

  document.getElementById('btn-profile-logout')?.addEventListener('click', () => {
    app.authToken = null;
    app.authUser = null;
    app.historyMineOnly = false;
    localStorage.removeItem('chessllm_auth_token');
    syncAuthUI();
    document.getElementById('profile-modal')?.classList.add('hidden');
    showToast('Đã đăng xuất.');
  });

  document.getElementById('btn-profile-my-games')?.addEventListener('click', () => {
    document.getElementById('profile-modal')?.classList.add('hidden');
    app.historyMineOnly = true;
    document.querySelectorAll('#history-filter-tabs .history-tab').forEach((b) => {
      b.classList.toggle('active', b.dataset.filter === 'mine');
    });
    openAnalyzerScreen();
  });

  document.querySelectorAll('#history-filter-tabs .history-tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      app.historyMineOnly = btn.dataset.filter === 'mine';
      document.querySelectorAll('#history-filter-tabs .history-tab').forEach((b) => {
        b.classList.toggle('active', b === btn);
      });
      loadRecentGames();
    });
  });
}

// KHỞI ĐỘNG
(async function bootstrap() {
  initPuzzleLobby();
  initAuthControls();
  await restoreAuthSession();
  await loadMeta();
  const m = location.pathname.match(/^\/room\/([A-Za-z0-9]+)/);
  if (m) {
    history.replaceState({ view: 'arena', roomId: m[1].toUpperCase() }, '', location.pathname);
    connectPvPRoom(m[1]);
  } else if (location.hash === '#arena') {
    openAISetupScreen({ skipHistory: true });
  } else if (location.hash === '#pvp') {
    openPvPSetupScreen({ skipHistory: true });
  } else if (location.hash === '#analyzer') {
    openAnalyzerScreen({ skipHistory: true });
  } else if (location.hash === '#lab') {
    openLabSetupScreen({ skipHistory: true });
  } else {
    updateTopbarNavigation('lobby');
    history.replaceState({ view: 'lobby' }, '', '/');
  }
})();
