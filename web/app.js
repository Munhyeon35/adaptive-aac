"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  vocabulary: [], categories: [], byId: new Map(), profile: null, cloudAvailable: false, localModelAvailable: false,
  account: null, googleLoginAvailable: false,
  mypage: {period: "week", nextBefore: null, lastDay: null, fromApp: false, request: 0, focusAfter: "account-open"},
  recommendationTimeout: 35000,
  selected: [], recommendations: [], excluded: [], category: null, context: "any",
  mode: "adaptive", page: 0, allPage: 0, clicks: 0, started: null, revision: 0, request: 0,
  messageId: crypto.randomUUID(), saved: false, generating: false, confirming: false, measurement: null,
};
const cardExposure = {
  total: 0,
  symbols: {key: null, seen: new Set()},
  "all-symbols": {key: null, seen: new Set()},
};
const cardObserver = new IntersectionObserver(recordExposedCards, {threshold: 0.5});

function activeCardGrid() {
  if (document.hidden) return null;
  const dialog = document.querySelector("dialog[open]");
  if (!dialog) return $("symbols");
  return dialog.id === "all-dialog" ? $("all-symbols") : null;
}

function countCard(button, grid) {
  if (!grid || button.parentElement !== grid || button.disabled) return;
  const seen = cardExposure[grid.id].seen;
  if (seen.has(button.dataset.symbol)) return;
  seen.add(button.dataset.symbol);
  cardExposure.total += 1;
}

function recordExposedCards(entries) {
  const grid = activeCardGrid();
  if (!grid || grid.getAttribute("aria-busy") === "true") return;
  for (const entry of entries) {
    if (entry.intersectionRatio >= 0.5) countCard(entry.target, grid);
  }
}

function watchCards() {
  cardObserver.disconnect();
  cardObserver.takeRecords();
  const grid = activeCardGrid();
  if (!grid || grid.getAttribute("aria-busy") === "true") return;
  for (const button of grid.querySelectorAll("button[data-symbol]:enabled")) cardObserver.observe(button);
}

function presentCards(gridId, key) {
  const view = cardExposure[gridId];
  if (view.key !== key) {
    view.key = key;
    view.seen.clear();
  }
  watchCards();
}

function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function announce(text) { $("status").textContent = text; }
function showError(text = "") { $("error").textContent = text; $("error").hidden = !text; }
function stored(key) { try { return localStorage.getItem(key); } catch { return null; } }
function persist(key, value) { try { localStorage.setItem(key, value); } catch { showError("브라우저 저장 공간을 사용할 수 없어 새로 열면 사용자 설정이 초기화돼요."); } }

async function api(path, body) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), path === "/api/recommend" ? state.recommendationTimeout : 12000);
  try {
    const response = await fetch(path, {
      method: body === undefined ? "GET" : "POST",
      headers: {"Content-Type": "application/json", "X-Profile-ID": state.profile?.id || ""},
      body: body === undefined ? undefined : JSON.stringify(body), signal: controller.signal,
    });
    const data = await response.json();
    if (!response.ok) throw Object.assign(new Error(data.error || "요청을 처리하지 못했어요."), {status: response.status});
    return data;
  } catch (error) {
    if (error.name === "AbortError") throw new Error("연결이 오래 걸리고 있어요. 다시 시도해 주세요.");
    if (error instanceof TypeError) throw new Error("서버에 연결할 수 없어요. 서버가 실행 중인지 확인해 주세요.");
    throw error;
  } finally { clearTimeout(timeout); }
}

function initial(name) { return Array.from((name || "나").trim())[0] || "나"; }

function renderAccount() {
  const button = $("account-open"), user = state.account;
  button.hidden = !state.googleLoginAvailable && !user;
  button.classList.toggle("signed-in", Boolean(user));
  if (user) {
    const avatar = node("span", "avatar", initial(user.name));
    avatar.setAttribute("aria-hidden", "true");
    button.replaceChildren(avatar, node("span", "account-label", "마이페이지"));
    button.setAttribute("aria-label", `마이페이지 (${user.name || user.email})`);
  } else {
    button.replaceChildren(document.createTextNode("마이페이지"));
    button.setAttribute("aria-label", "마이페이지 (로그인 필요)");
  }
}

function openAccount() {
  // Only signed-out visitors see this dialog; signed-in visitors go straight to my page.
  $("account-title").textContent = "로그인하면 마이페이지를 볼 수 있어요";
  $("google-login").disabled = false; $("google-login-label").textContent = "Google 계정으로 로그인";
  $("account-status").textContent = "";
  $("account-dialog").showModal();
}

async function loginWithGoogle() {
  $("google-login").disabled = true; $("google-login-label").textContent = "Google로 이동하고 있어요…";
  $("account-status").textContent = "";
  try {
    // The anonymous profile ID travels in the header, so a first login keeps this device's history.
    const {url} = await api("/api/auth/google/start", {});
    try { sessionStorage.setItem("aac.afterLogin", "mypage"); } catch { /* the page still works, it just stays home */ }
    window.location.assign(url);
  } catch (error) {
    $("google-login").disabled = false; $("google-login-label").textContent = "Google 계정으로 로그인";
    $("account-status").textContent = error.message;
  }
}

async function logout() {
  $("logout").disabled = true;
  try {
    await api("/api/auth/logout", {});
    state.account = null;
    state.profile = await api("/api/profiles", {name: "나"}); persist("aac.profile", state.profile.id);
    renderAccount(); reset(); goHome();
    showAccountNotice("로그아웃했어요. 이 기기에서는 새 사용자로 시작해요.");
  } catch (error) { showMypageError(error.message); }
  finally { $("logout").disabled = false; }
}

function showAccountNotice(text) {
  $("account-notice").textContent = text; $("account-notice").hidden = false;
  clearTimeout(showAccountNotice.timer);
  showAccountNotice.timer = setTimeout(() => { $("account-notice").hidden = true; }, 7000);
}

function readLoginResult() {
  const params = new URLSearchParams(window.location.search), result = params.get("login");
  if (!result) return;
  params.delete("login");
  const query = params.toString();
  history.replaceState(null, "", window.location.pathname + (query ? `?${query}` : "") + window.location.hash);
  let afterLogin = null;
  try { afterLogin = sessionStorage.getItem("aac.afterLogin"); sessionStorage.removeItem("aac.afterLogin"); } catch { /* storage blocked */ }
  if (result === "success" && state.account && afterLogin === "mypage") history.replaceState(null, "", window.location.pathname + "#mypage");
  if (result === "success" && state.account) showAccountNotice(`${state.account.name || "회원"}님, 로그인했어요. 이제 이야기 기록이 계정에 저장돼요.`);
  else if (result === "failed") showError("Google 로그인을 마치지 못했어요. 잠시 후 다시 시도해 주세요.");
}

function touch() {
  recordExposedCards(cardObserver.takeRecords());
  if (state.started === null) state.started = performance.now();
  state.clicks += 1;
}

function newMessageId() {
  state.revision += 1;
  state.saved = false;
  state.messageId = crypto.randomUUID();
  state.measurement = null;
}

function invalidateSentence() {
  newMessageId();
  $("sentence-panel").hidden = true;
  $("sentence").value = "";
}

function reset() {
  state.selected = []; state.excluded = []; state.page = 0; state.category = null;
  state.clicks = 0; state.started = null;
  cardExposure.total = 0;
  for (const gridId of ["symbols", "all-symbols"]) {
    cardExposure[gridId].key = null;
    cardExposure[gridId].seen.clear();
  }
  invalidateSentence(); renderCategories(); renderSelected(); updateBoard(); showError();
  if ("speechSynthesis" in window) speechSynthesis.cancel();
}

function choose(id) {
  if (state.selected.includes(id)) return;
  if (state.selected.length >= 12) { showError("그림은 12개까지 선택할 수 있어요. 문장을 전달한 뒤 새 이야기를 시작해 주세요."); return; }
  touch(); state.selected.push(id); state.excluded = []; state.page = 0;
  invalidateSentence(); renderSelected(); updateBoard(); renderAll(); showError();
  announce(`${state.byId.get(id).label} 선택. ${state.selected.length}개의 그림을 골랐어요.`);
}

function remove(id) {
  touch(); state.selected = state.selected.filter((item) => item !== id);
  state.excluded = []; state.page = 0;
  invalidateSentence(); renderSelected(); updateBoard(); renderAll();
  announce("그림을 취소했어요.");
}

function symbolVisual(symbol, className = "symbol-icon") {
  const wrap = node("span", className);
  wrap.setAttribute("aria-hidden", "true");
  if (symbol.image) {
    const img = document.createElement("img");
    img.className = "aac-symbol-image";
    img.src = symbol.image;
    img.alt = "";
    img.loading = "lazy";
    img.decoding = "async";
    img.addEventListener("error", () => { wrap.replaceChildren(document.createTextNode(symbol.icon || "□")); }, {once: true});
    wrap.append(img);
  } else {
    wrap.textContent = symbol.icon || "□";
  }
  return wrap;
}

function symbolButton(symbol, all = false) {
  const button = node("button", "symbol-card");
  button.dataset.category = symbol.category;
  button.dataset.symbol = symbol.id;
  button.setAttribute("aria-label", `${symbol.label}${state.selected.includes(symbol.id) ? " (선택됨)" : " 선택"}`);
  const icon = symbolVisual(symbol);
  button.append(icon, node("span", "", symbol.label));
  if (all) { button.setAttribute("aria-pressed", String(state.selected.includes(symbol.id))); button.disabled = state.selected.includes(symbol.id); }
  button.addEventListener("click", () => {
    // An activated card counts even if the viewport observer has not delivered its callback.
    countCard(button, activeCardGrid());
    choose(symbol.id);
  });
  return button;
}

function renderCategories() {
  const categories = [{id: null, label: "모두"}, ...state.categories];
  $("categories").replaceChildren(...categories.map((category) => {
    const button = node("button", "category", category.label);
    button.setAttribute("aria-pressed", String(category.id === state.category));
    button.addEventListener("click", () => {
      touch(); state.category = category.id; state.excluded = []; state.page = 0;
      renderCategories(); updateBoard();
      [...$("categories").children].find((b) => b.textContent === category.label)?.focus();
    });
    return button;
  }));
}

function renderSelected() {
  if (state.selected.length) {
    $("selected").replaceChildren(...state.selected.map((id) => {
      const symbol = state.byId.get(id), button = node("button", "token");
      button.setAttribute("aria-label", `${symbol.label} 선택 취소`);
      button.append(symbolVisual(symbol, "token-symbol"), node("span", "", symbol.label), node("span", "remove", "✕"));
      button.addEventListener("click", () => remove(id));
      return button;
    }));
  } else {
    const empty = node("div", "empty-selection");
    empty.append(node("span", "", "💬"), node("p", "", "나의 이야기가 여기에 모여요."));
    $("selected").replaceChildren(empty);
  }
  $("selection-count").textContent = `${state.selected.length} / 12개`;
  $("undo").disabled = $("clear").disabled = state.selected.length === 0;
  $("generate").disabled = state.selected.length === 0 || state.generating;
  for (const mode of ["adaptive", "static"]) {
    $(`mode-${mode}`).disabled = state.selected.length > 0;
    $(`mode-${mode}`).title = state.selected.length ? "새 이야기를 시작하면 방식을 바꿀 수 있어요." : "";
  }
}

function renderGrid(symbols) {
  const focusedId = $("symbols").contains(document.activeElement) ? document.activeElement.dataset.symbol : null;
  $("symbols").classList.toggle("initial-board", state.selected.length === 0);
  $("symbols").replaceChildren(...symbols.map((symbol) => symbolButton(symbol, state.mode === "static")));
  if (!symbols.length) $("symbols").append(node("p", "empty-grid", "이 분류의 그림을 모두 봤어요.\n다른 분류나 전체 그림을 선택해 보세요."));
  $("symbols").setAttribute("aria-busy", "false");
  if (focusedId) {
    const same = [...$("symbols").children].find((button) => button.dataset.symbol === focusedId);
    (same || $("symbols").querySelector("button") || $("all-open")).focus({preventScroll: true});
  }
  presentCards("symbols", JSON.stringify([state.mode, state.category, state.context, state.page,
    state.selected, symbols.map((symbol) => symbol.id)]));
}

async function updateBoard() {
  const request = ++state.request;
  $("grid-title").textContent = state.selected.length ? "다음으로 어떤 말을 더할까요?" : "이런 말부터 시작해 볼까요?";
  $("recommend-notice").textContent = "";
  if (state.mode === "static") {
    const available = state.vocabulary.filter((s) => !state.category || s.category === state.category);
    const pageSize = state.selected.length ? 6 : 16;
    const pages = Math.max(1, Math.ceil(available.length / pageSize));
    state.page %= pages;
    renderGrid(available.slice(state.page * pageSize, (state.page + 1) * pageSize));
    $("source").textContent = `기본 그림판 · ${state.page + 1}/${pages}`;
    $("refresh").textContent = "다음 그림 →"; $("refresh").disabled = pages <= 1;
    return;
  }
  $("symbols").setAttribute("aria-busy", "true");
  watchCards();
  $("refresh").disabled = true;
  $("source").textContent = "추천 준비 중…";
  try {
    const result = await api("/api/recommend", {selected: [...state.selected], excluded: [...state.excluded], category: state.category, context: state.context, limit: state.selected.length ? 6 : 16});
    if (request !== state.request) return;
    state.recommendations = result.symbols.map((s) => s.id);
    renderGrid(result.symbols);
    $("source").textContent = result.source === "local_llm" ? "내 기기 AI 추천" : result.source === "llm" ? "클라우드 AI 추천" : "기본 맞춤 추천";
    $("recommend-notice").textContent = result.notice || "";
    $("refresh").textContent = result.remaining ? "↻ 다른 그림 추천" : "↻ 첫 추천 다시 보기";
    $("refresh").disabled = false;
  } catch (error) {
    if (request !== state.request) return;
    $("symbols").setAttribute("aria-busy", "false");
    watchCards();
    $("source").textContent = "연결 확인 필요";
    $("recommend-notice").textContent = `${error.message} 전체 그림은 계속 사용할 수 있어요.`;
    $("refresh").disabled = false; $("refresh").textContent = "↻ 추천 다시 시도";
  }
}

const ALL_PAGE_SIZE = 48;
function renderAll() {
  if (!$('all-dialog').open) return;
  const total = state.vocabulary.length;
  const pages = Math.max(1, Math.ceil(total / ALL_PAGE_SIZE));
  state.allPage = Math.min(Math.max(0, state.allPage), pages - 1);
  const from = state.allPage * ALL_PAGE_SIZE;
  const visible = state.vocabulary.slice(from, from + ALL_PAGE_SIZE);
  $('all-symbols').replaceChildren(...visible.map((s) => symbolButton(s, true)));
  $('all-count').textContent = `${total}개 중 ${from + 1}~${from + visible.length}개 그림`;
  $('all-page-label').textContent = `${state.allPage + 1} / ${pages} 페이지`;
  $('all-prev').disabled = state.allPage === 0;
  $('all-next').disabled = state.allPage >= pages - 1;
  presentCards("all-symbols", state.allPage);
}
function changeAllPage(delta) {
  recordExposedCards(cardObserver.takeRecords());
  state.allPage += delta;
  renderAll();
  $('all-symbols').scrollTop = 0;
  $('all-page-label').focus({preventScroll: true});
}

async function generate() {
  if (!state.selected.length || state.generating) return;
  state.generating = true; const revision = state.revision;
  $("generate").disabled = true; $("generate").textContent = "문장을 만들고 있어요…"; showError();
  try {
    const result = await api("/api/sentence", {selected: [...state.selected]});
    if (revision !== state.revision) return;
    $("sentence").value = result.sentence; $("sentence-panel").hidden = false;
    $("sentence").focus(); announce("문장을 만들었어요. 내용을 확인해 주세요.");
  } catch (error) { if (revision === state.revision) showError(error.message); }
  finally { state.generating = false; $("generate").textContent = "✦ 문장으로 만들기"; renderSelected(); }
}

function displayOutput(sentence, symbols) {
  $("output-text").textContent = sentence;
  $("output-symbols").textContent = symbols.map((i) => state.byId.get(i)?.icon || "").join(" ");
  $("speech-status").textContent = "";
  $("speak").disabled = !("speechSynthesis" in window);
  if ($("speak").disabled) $("speech-status").textContent = "이 브라우저는 음성 읽기를 지원하지 않아요. 화면의 문장을 보여 주세요.";
  if (!$("output-dialog").open) $("output-dialog").showModal();
}

async function confirmSentence() {
  const sentence = $("sentence").value.trim();
  if (!sentence) { $("sentence").focus(); showError("전달할 문장을 입력해 주세요."); return; }
  if (state.confirming) return;
  recordExposedCards(cardObserver.takeRecords());
  const now = performance.now();
  const measurement = state.measurement ??= {
    selection_count: state.clicks,
    elapsed_ms: Math.min(86400000, Math.round(now - (state.started ?? now))),
    cards_seen: Math.min(1000000, cardExposure.total),
  };
  displayOutput(sentence, state.selected);
  if (state.saved) { $("save-status").textContent = "내 이야기에 저장했어요."; return; }
  state.confirming = true; $("confirm").disabled = true;
  $("save-status").textContent = "내 이야기에 저장하고 있어요…";
  const revision = state.revision;
  try {
    await api("/api/confirm", {id: state.messageId, selected: [...state.selected], sentence,
      mode: state.mode, context: state.context, ...measurement});
    if (revision === state.revision) state.saved = true;
    $("save-status").textContent = "내 이야기에 저장했어요.";
  } catch (error) { $("save-status").textContent = `저장하지 못했어요. ${error.message} 이 창을 닫고 전달하기를 다시 눌러 주세요.`; }
  finally { state.confirming = false; $("confirm").disabled = false; }
}

function speak() {
  if (!("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance($("output-text").textContent);
  utterance.lang = "ko-KR"; utterance.rate = 0.85;
  const koreanVoice = speechSynthesis.getVoices().find((voice) => voice.lang.startsWith("ko"));
  if (koreanVoice) utterance.voice = koreanVoice;
  utterance.onstart = () => { $("speech-status").textContent = "내 이야기를 읽고 있어요."; };
  utterance.onend = () => { $("speech-status").textContent = "이야기를 다 읽었어요."; };
  utterance.onerror = (event) => { $("speech-status").textContent = ["canceled", "interrupted"].includes(event.error) ? "읽기를 멈췄어요." : "음성을 읽지 못했어요. 기기의 한국어 음성 설정을 확인해 주세요."; };
  speechSynthesis.speak(utterance);
}

const KOREA_DAY = new Intl.DateTimeFormat("ko-KR", {timeZone: "Asia/Seoul", year: "numeric", month: "long", day: "numeric", weekday: "short"});
const KOREA_TIME = new Intl.DateTimeFormat("ko-KR", {timeZone: "Asia/Seoul", hour: "numeric", minute: "2-digit"});
function koreaDay(iso) { return KOREA_DAY.format(new Date(iso)); }
function shortDate(isoDate) { const [, month, day] = isoDate.split("-").map(Number); return `${month}월 ${day}일`; }

function historyEntry(message, {withDay = true, onDeleted} = {}) {
  const item = node("div", "history-item");
  const show = node("button", "history-show");
  show.type = "button";
  const time = `작성 ${(message.elapsed_ms / 1000).toLocaleString("ko-KR", {maximumFractionDigits: 2})}초`;
  const cards = message.cards_seen == null ? "" : ` · 본 그림 ${message.cards_seen}개`;
  const when = withDay ? new Date(message.created_at).toLocaleString("ko-KR") : KOREA_TIME.format(new Date(message.created_at));
  show.append(node("p", "", message.sentence), node("small", "", `${when} · 다시 보여주기`), node("small", "", `${time}${cards}`));
  show.addEventListener("click", () => {
    $("history-dialog").close();
    displayOutput(message.sentence, message.symbols); $("save-status").textContent = "이전에 전한 이야기예요.";
  });
  const remove = node("button", "quiet danger history-delete", "지우기");
  remove.type = "button";
  remove.setAttribute("aria-label", `“${message.sentence}” 기록 지우기`);
  const confirm = node("div", "history-confirm");
  confirm.hidden = true;
  const question = node("p", "", "이 이야기를 지울까요? 맞춤 추천에서도 빠져요.");
  const yes = node("button", "secondary danger", "지우기"), no = node("button", "quiet", "취소");
  yes.type = no.type = "button";
  confirm.append(question, yes, no);
  remove.addEventListener("click", () => { confirm.hidden = false; remove.hidden = true; no.focus(); });
  no.addEventListener("click", () => { confirm.hidden = true; remove.hidden = false; remove.focus(); });
  yes.addEventListener("click", async () => {
    yes.disabled = no.disabled = true;
    try {
      await api("/api/history/delete", {id: message.id});
      item.remove(); announce("이야기를 지웠어요."); onDeleted?.();
    } catch (error) { question.textContent = error.message; yes.disabled = no.disabled = false; }
  });
  item.append(show, remove, confirm);
  return item;
}

function statsTable(stats) {
  const table = node("table"), head = node("tr");
  for (const title of ["방식", "메시지", "평균 선택", "평균 본 그림", "평균 시간"]) head.append(node("th", "", title));
  table.append(head);
  for (const row of stats) {
    const tr = node("tr");
    const cards = row.measured_messages ? `${row.average_cards_seen}개 (${row.measured_messages}건)` : "—";
    for (const value of [row.mode === "adaptive" ? "맞춤 추천" : "기본 그림판", row.messages,
      row.average_selections, cards, `${row.average_seconds}초`]) tr.append(node("td", "", value));
    table.append(tr);
  }
  return table;
}

async function openHistory() {
  if (!$("history-dialog").open) $("history-dialog").showModal();
  $("history-list").textContent = "이야기를 불러오고 있어요…";
  try {
    const result = await api("/api/history");
    const refresh = () => { openHistory(); $("history-title").focus(); };
    $("history-list").replaceChildren(...result.messages.map((message) => historyEntry(message, {onDeleted: refresh})));
    if (!result.messages.length) $("history-list").append(node("p", "subtle", "아직 저장한 이야기가 없어요. 그림을 골라 첫 이야기를 만들어 보세요."));
    $("stats").replaceChildren(statsTable(result.stats));
  } catch (error) { $("history-list").textContent = error.message; }
}

/* My page: a full view at #mypage, signed-in only. */
const PERIOD_TEXT = {week: "최근 7일", month: "최근 30일", year: "최근 12개월", all: "처음부터 지금까지"};

function showMypageError(text = "") { $("mp-status").textContent = text; $("mp-status").hidden = !text; }
function clearHash() { history.replaceState(null, "", window.location.pathname + window.location.search); }

function route() {
  const wantsMypage = window.location.hash === "#mypage";
  if (wantsMypage && !state.account) { clearHash(); showView(false); openAccount(); return; }
  showView(wantsMypage);
}

function showView(mypage) {
  const wasMypage = !$("mypage-view").hidden;
  $("home-view").hidden = mypage; $("mypage-view").hidden = !mypage;
  // The skip link jumps to the symbol board, which my page hides.
  document.querySelector(".skip-link").hidden = mypage;
  if (mypage && !wasMypage) {
    window.scrollTo(0, 0); $("mypage-view").focus({preventScroll: true});
    showMypageError(); loadMypage(); loadMypageHistory(true);
  } else if (!mypage && wasMypage) {
    $(state.mypage.focusAfter)?.focus({preventScroll: true}); state.mypage.focusAfter = "account-open";
  }
}

function openMypage() {
  if (!state.account) { openAccount(); return; }
  if (window.location.hash === "#mypage") { route(); return; }
  state.mypage.fromApp = true; window.location.hash = "mypage";
}

function goHome(focusAfter = "account-open") {
  state.mypage.focusAfter = focusAfter;
  if ($("mypage-view").hidden) return;
  // Entered from the app: step back so the browser history stays one entry long.
  if (state.mypage.fromApp) { state.mypage.fromApp = false; history.back(); }
  else { clearHash(); route(); }
}

async function loadMypage() {
  const request = ++state.mypage.request, period = state.mypage.period;
  for (const button of document.querySelectorAll("[data-period]")) button.setAttribute("aria-pressed", String(button.dataset.period === period));
  $("mp-summary").setAttribute("aria-busy", "true");
  try {
    const data = await api(`/api/mypage?period=${period}`);
    if (request !== state.mypage.request) return;
    renderMypage(data);
  } catch (error) {
    if (request !== state.mypage.request) return;
    if (error.status === 401) { state.account = null; renderAccount(); goHome(); openAccount(); return; }
    showMypageError(error.message);
  } finally { if (request === state.mypage.request) $("mp-summary").setAttribute("aria-busy", "false"); }
}

function renderMypage(data) {
  const name = data.user.name || data.profile.name || "회원";
  $("mp-avatar").textContent = initial(name);
  $("mypage-title").textContent = `${name}님의 기록`;
  $("mp-email").textContent = data.user.email;
  $("mp-since").textContent = data.summary.first_used ? `처음 사용한 날 ${koreaDay(data.summary.first_used + "T12:00:00+09:00")}` : "아직 전한 이야기가 없어요.";
  renderSummary(data.summary);
  const period = PERIOD_TEXT[data.period];
  $("mp-activity-caption").textContent = `${period} · 전한 이야기 ${data.period_summary.messages}개`;
  $("mp-ranking-caption").textContent = `${period} · 고른 그림 ${data.period_summary.symbols}번 기준`;
  renderActivity(data.activity, data.period);
  renderRanking($("mp-ranking"), data.ranking, (row) => `${row.count}회`, (row) => row.count,
    (row) => `마지막 ${shortDate(row.last_used)}`, "이 기간에 고른 그림이 없어요. 그림을 골라 이야기를 전해 보세요.");
  renderPairs(data.pairs);
  renderRanking($("mp-personal"), data.personalized, null, (row) => row.weight, null,
    "이야기를 전할수록 나에게 맞는 그림이 여기에 보여요.");
}

function renderSummary(summary) {
  const tiles = [
    ["전한 이야기", `${summary.messages}개`, ""],
    ["고른 그림", `${summary.symbols}번`, ""],
    ["사용한 날", `${summary.active_days}일`, summary.streak_days > 1 ? `${summary.streak_days}일 연속 사용 중` : ""],
    ["평균 작성 시간", summary.average_seconds == null ? "—" : `${summary.average_seconds}초`, "그림 고르기부터 전달까지"],
  ];
  $("mp-summary").replaceChildren(...tiles.map(([label, value, note]) => {
    const tile = node("div", "mp-tile");
    tile.append(node("span", "mp-tile-label", label), node("strong", "mp-tile-value", value));
    if (note) tile.append(node("small", "mp-tile-note", note));
    return tile;
  }));
}

function renderActivity(activity, period) {
  const max = Math.max(...activity.map((row) => row.messages));
  const box = $("mp-activity");
  if (!max) { box.replaceChildren(node("p", "mp-empty", `${PERIOD_TEXT[period]} 동안 전한 이야기가 없어요.`)); return; }
  const unit = period === "week" || period === "month" ? "하루" : "한 달";
  const scale = node("p", "mp-chart-scale", `막대 높이: ${unit}에 전한 이야기 수 · 가장 많을 때 ${max}개`);
  const bars = node("div", "mp-bars");
  bars.setAttribute("aria-hidden", "true");
  const every = activity.length <= 12 ? 1 : activity.length <= 31 ? 5 : Math.ceil(activity.length / 8);
  activity.forEach((row, index) => {
    const column = node("div", "mp-bar-col");
    column.dataset.tip = `${row.label} · 이야기 ${row.messages}개`;
    const track = node("div", "mp-bar-track"), bar = node("span", row.messages ? "mp-bar" : "mp-bar empty");
    bar.style.height = row.messages ? `${Math.max(4, (row.messages / max) * 100)}%` : "";
    track.append(bar);
    const labelled = index % every === 0 || index === activity.length - 1;
    column.append(track, node("span", "mp-bar-label", labelled ? row.label : ""));
    bars.append(column);
  });
  // The same numbers as a table for screen readers.
  const table = node("table", "sr-only"), head = node("tr");
  table.append(node("caption", "", `${PERIOD_TEXT[period]} 사용 횟수`));
  for (const title of ["기간", "전한 이야기", "고른 그림"]) head.append(node("th", "", title));
  table.append(head);
  for (const row of activity) {
    const tr = node("tr");
    for (const value of [row.label, `${row.messages}개`, `${row.symbols}번`]) tr.append(node("td", "", value));
    table.append(tr);
  }
  box.replaceChildren(scale, bars, table);
}

function renderRanking(list, rows, countText, value, noteText, emptyText) {
  if (!rows.length) { list.replaceChildren(node("li", "mp-empty", emptyText)); return; }
  const max = Math.max(...rows.map(value));
  list.replaceChildren(...rows.map((row, index) => {
    const item = node("li", "mp-rank-item");
    const body = node("div", "mp-rank-body"), top = node("div", "mp-rank-top");
    top.append(node("span", "mp-rank-label", row.label));
    if (countText) top.append(node("span", "mp-rank-count", countText(row)));
    const meter = node("div", "mp-meter"), fill = node("span");
    fill.style.width = `${Math.max(4, (value(row) / max) * 100)}%`;
    meter.append(fill); meter.setAttribute("aria-hidden", "true");
    body.append(top, meter);
    if (noteText) body.append(node("small", "mp-rank-note", noteText(row)));
    item.append(node("span", "mp-rank-no", String(index + 1)), symbolVisual(row, "mp-rank-symbol"), body);
    return item;
  }));
}

function renderPairs(pairs) {
  if (!pairs.length) { $("mp-pairs").replaceChildren(node("li", "mp-empty", "그림을 두 개 이상 이어서 고르면 여기에 보여요.")); return; }
  $("mp-pairs").replaceChildren(...pairs.map((pair) => {
    const item = node("li", "mp-pair");
    const arrow = node("span", "mp-pair-arrow", "→"); arrow.setAttribute("aria-label", "다음에");
    item.append(symbolVisual(pair.from, "mp-pair-symbol"), node("span", "mp-pair-label", pair.from.label), arrow,
      symbolVisual(pair.to, "mp-pair-symbol"), node("span", "mp-pair-label", pair.to.label), node("span", "mp-rank-count", `${pair.count}회`));
    return item;
  }));
}

async function loadMypageHistory(fresh) {
  const more = $("mp-history-more");
  if (fresh) { state.mypage.nextBefore = null; state.mypage.lastDay = null; $("mp-history").replaceChildren(node("p", "mp-muted", "기록을 불러오고 있어요…")); }
  more.disabled = true;
  try {
    const query = new URLSearchParams({limit: "30"});
    if (!fresh && state.mypage.nextBefore) query.set("before", state.mypage.nextBefore);
    const result = await api(`/api/history?${query}`);
    if (fresh) $("mp-history").replaceChildren();
    for (const message of result.messages) {
      const day = koreaDay(message.created_at);
      if (day !== state.mypage.lastDay) { $("mp-history").append(node("h3", "mp-day", day)); state.mypage.lastDay = day; }
      $("mp-history").append(historyEntry(message, {withDay: false, onDeleted: afterMypageDelete}));
    }
    if (!$("mp-history").children.length) $("mp-history").append(node("p", "mp-empty", "아직 전한 이야기가 없어요."));
    state.mypage.nextBefore = result.next_before;
    more.hidden = !result.next_before;
  } catch (error) { showMypageError(error.message); }
  finally { more.disabled = false; }
}

function afterMypageDelete() {
  // Drop date headings left without entries, then refresh the numbers.
  for (const heading of $("mp-history").querySelectorAll(".mp-day")) {
    if (!heading.nextElementSibling || heading.nextElementSibling.classList.contains("mp-day")) heading.remove();
  }
  if (!$("mp-history").querySelector(".history-item") && $("mp-history-more").hidden) $("mp-history").replaceChildren(node("p", "mp-empty", "아직 전한 이야기가 없어요."));
  $("mp-history-title").focus?.();
  loadMypage(); updateBoard();
}

async function exportHistory(status) {
  try {
    const data = await api("/api/export");
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: "application/json"}));
    const anchor = node("a"); anchor.href = url; anchor.download = "aac-interactions.json"; anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (error) { status.textContent = error.message; }
}

function bind() {
  $("undo").addEventListener("click", () => { if (state.selected.length) remove(state.selected.at(-1)); });
  $("clear").addEventListener("click", reset);
  $("generate").addEventListener("click", generate);
  $("confirm").addEventListener("click", confirmSentence);
  $("sentence").addEventListener("input", newMessageId);
  $("context").addEventListener("change", () => { touch(); state.context = $("context").value; state.excluded = []; updateBoard(); });
  $("refresh").addEventListener("click", () => {
    touch();
    if (state.mode === "static") state.page += 1;
    else {
      state.excluded = [...new Set([...state.excluded, ...state.recommendations])];
      const available = state.vocabulary.filter((s) => !state.selected.includes(s.id) && (!state.category || s.category === state.category));
      if (available.every((s) => state.excluded.includes(s.id))) state.excluded = [];
    }
    updateBoard();
  });
  for (const mode of ["adaptive", "static"]) $(`mode-${mode}`).addEventListener("click", () => {
    if (state.selected.length) return;
    state.mode = mode;
    for (const m of ["adaptive", "static"]) $(`mode-${m}`).setAttribute("aria-pressed", String(m === mode));
    reset();
  });
  $("all-open").addEventListener("click", () => {
    touch(); state.allPage = 0; cardExposure["all-symbols"].key = null;
    $("all-dialog").showModal(); renderAll(); $("all-symbols").scrollTop = 0; $("all-next").focus();
  });
  $("all-prev").addEventListener("click", () => changeAllPage(-1));
  $("all-next").addEventListener("click", () => changeAllPage(1));
  document.querySelectorAll("[data-close]").forEach((button) => button.addEventListener("click", () => $(button.dataset.close).close()));
  document.querySelectorAll("dialog").forEach((dialog) => dialog.addEventListener("close", watchCards));
  document.addEventListener("visibilitychange", watchCards);
  $("speak").addEventListener("click", speak);
  $("stop-speech").addEventListener("click", () => { if ("speechSynthesis" in window) speechSynthesis.cancel(); $("speech-status").textContent = "읽기를 멈췄어요."; });
  $("output-dialog").addEventListener("close", () => { if ("speechSynthesis" in window) speechSynthesis.cancel(); });
  $("new-message").addEventListener("click", () => {
    $("output-dialog").close(); reset();
    if ($("mypage-view").hidden) $("board").focus(); else goHome("board");
  });
  $("history-open").addEventListener("click", openHistory);
  $("account-open").addEventListener("click", openMypage);
  $("mypage-back").addEventListener("click", () => goHome());
  window.addEventListener("hashchange", route);
  for (const button of document.querySelectorAll("[data-period]")) button.addEventListener("click", () => {
    if (state.mypage.period === button.dataset.period) return;
    state.mypage.period = button.dataset.period; loadMypage();
  });
  $("mp-history-more").addEventListener("click", () => loadMypageHistory(false));
  $("mp-export").addEventListener("click", () => exportHistory($("mp-data-status")));
  $("mp-delete-all").addEventListener("click", () => { $("mp-delete-confirm").hidden = false; $("mp-delete-no").focus(); });
  $("mp-delete-no").addEventListener("click", () => { $("mp-delete-confirm").hidden = true; $("mp-delete-all").focus(); });
  $("mp-delete-yes").addEventListener("click", async () => {
    try {
      await api("/api/history/clear", {});
      $("mp-delete-confirm").hidden = true; $("mp-data-status").textContent = "이야기 기록을 모두 지웠어요.";
      loadMypage(); loadMypageHistory(true); updateBoard();
    } catch (error) { $("mp-data-status").textContent = error.message; }
  });
  $("google-login").addEventListener("click", loginWithGoogle);
  $("logout").addEventListener("click", logout);
  $("settings-open").addEventListener("click", () => {
    $("profile-name").value = state.profile.name; $("cloud-enabled").checked = state.profile.cloud_enabled;
    $("cloud-enabled").disabled = !state.cloudAvailable; $("large-text").checked = document.documentElement.classList.contains("large");
    $("settings-status").textContent = state.localModelAvailable ? "로컬 AI가 설정되어 있어요. 아래 설정은 클라우드 AI 사용 여부예요." : state.cloudAvailable ? "" : "로컬 모델 설치 전에는 기본 추천을 사용해요.";
    $("delete-confirm").hidden = true; $("settings-dialog").showModal();
  });
  $("settings-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    try {
      state.profile = await api("/api/profile", {name: $("profile-name").value, cloud_enabled: $("cloud-enabled").checked});
      document.documentElement.classList.toggle("large", $("large-text").checked);
      persist("aac.large", String($("large-text").checked)); $("settings-dialog").close(); updateBoard();
    } catch (error) { $("settings-status").textContent = error.message; }
  });
  $("export").addEventListener("click", () => exportHistory($("settings-status")));
  $("delete-history").addEventListener("click", () => { $("delete-confirm").hidden = false; });
  $("delete-cancel").addEventListener("click", () => { $("delete-confirm").hidden = true; });
  $("delete-confirm-yes").addEventListener("click", async () => {
    try { await api("/api/history/clear", {}); $("delete-confirm").hidden = true; $("settings-status").textContent = "이야기 기록을 지웠어요."; updateBoard(); }
    catch (error) { $("settings-status").textContent = error.message; }
  });
}

async function start() {
  try {
    const bootstrap = await api("/api/bootstrap");
    state.vocabulary = bootstrap.vocabulary; state.categories = bootstrap.categories;
    state.byId = new Map(state.vocabulary.map((symbol) => [symbol.id, symbol])); state.cloudAvailable = bootstrap.cloud_available;
    state.localModelAvailable = bootstrap.local_model_available;
    state.recommendationTimeout = bootstrap.recommendation_timeout_ms || 35000;
    state.googleLoginAvailable = Boolean(bootstrap.google_login_available);
    const auth = await api("/api/auth/me");
    state.account = auth.authenticated ? auth.user : null;
    const profileId = stored("aac.profile");
    if (state.account || profileId) {
      // With a session the server answers with the account's profile, whatever ID is stored.
      state.profile = {id: profileId || ""};
      try { state.profile = await api("/api/profile"); persist("aac.profile", state.profile.id); }
      catch (error) { if (error.status !== 401) throw error; state.profile = null; }
    }
    if (!state.profile) { state.profile = await api("/api/profiles", {name: "나"}); persist("aac.profile", state.profile.id); }
    renderAccount(); readLoginResult();
    document.documentElement.classList.toggle("large", stored("aac.large") === "true");
    bind(); renderCategories(); renderSelected(); route(); await updateBoard();
  } catch (error) { showError(`${error.message} 페이지를 새로 열어 다시 시도해 주세요.`); }
}

start();
