"use strict";

const $ = (id) => document.getElementById(id);

const state = {
  vocabulary: [],
  categories: [],
  byId: new Map(),
  profile: null,
  cloudAvailable: false,
  localModelAvailable: false,
  account: null,
  googleLoginAvailable: false,
  mypage: {period: "week", nextBefore: null, lastDay: null, fromApp: false, request: 0, focusAfter: "account-open", rankingOpen: false},
  recommendationTimeout: 35000,

  selected: [],
  recommendations: [],
  excluded: [],
  category: null,
  // The category came from an intent tile, not a category chip: the model may look past it.
  softCategory: false,
  context: "any",
  mode: "adaptive",
  page: 0,
  allPage: 0,
  clicks: 0,
  started: null,
  revision: 0,
  request: 0,

  messageId: crypto.randomUUID(),
  saved: false,
  generating: false,
  confirming: false,
  measurement: null,

  // Favorites and history-based recommendations.
  favorites: new Set(),
  frequentSentences: [],
  favoritePending: false,
  personalRevision: 0,
  frequentRequest: 0,
};

const CATEGORY_REPRESENTATIVES = {
  eat: "eat",
  drink: "drink",
  caregiver: "mulberry:parents",
  toilet: "bathroom",
  go_home: "go_home",
  go_out: "go_out",
  play: "play",
  rest: "rest",
  pain: "hurt",
  happy: "happy",
  unhappy: "sad",
  help: "help",
  dislike: "not",
  like: "like",
  want: "want",
  other: null,
};

const matchesCategory = (symbol, category) =>
  !category || symbol.categories.includes(category);

const initialCategoryBoard = () =>
  state.mode === "adaptive" &&
  !state.selected.length &&
  !state.category;

const cardExposure = {
  total: 0,
  symbols: {key: null, seen: new Set()},
  "all-symbols": {key: null, seen: new Set()},
  "favorites-symbols": {key: null, seen: new Set()},
};

const cardObserver = new IntersectionObserver(
  recordExposedCards,
  {threshold: 0.5}
);


// ==================================================
// Card exposure measurement
// ==================================================

function activeCardGrid() {
  if (document.hidden) return null;

  const dialog = document.querySelector("dialog[open]");

  if (!dialog) return $("symbols");

  if (dialog.id === "all-dialog") {
    return $("all-symbols");
  }

  if (dialog.id === "favorites-dialog") {
    return $("favorites-symbols");
  }

  return null;
}

function countCard(button, grid) {
  if (
    !grid ||
    !grid.contains(button) ||
    button.disabled ||
    !cardExposure[grid.id]
  ) {
    return;
  }

  const seen = cardExposure[grid.id].seen;

  if (seen.has(button.dataset.symbol)) return;

  seen.add(button.dataset.symbol);
  cardExposure.total += 1;
}

function recordExposedCards(entries) {
  const grid = activeCardGrid();

  if (
    !grid ||
    grid.getAttribute("aria-busy") === "true"
  ) {
    return;
  }

  for (const entry of entries) {
    if (entry.intersectionRatio >= 0.5) {
      countCard(entry.target, grid);
    }
  }
}

function watchCards() {
  cardObserver.disconnect();
  cardObserver.takeRecords();

  const grid = activeCardGrid();

  if (
    !grid ||
    grid.getAttribute("aria-busy") === "true"
  ) {
    return;
  }

  for (
    const button of grid.querySelectorAll(
      "button[data-symbol]:enabled"
    )
  ) {
    cardObserver.observe(button);
  }
}

function presentCards(gridId, key) {
  const view = cardExposure[gridId];

  if (!view) return;

  if (view.key !== key) {
    view.key = key;
    view.seen.clear();
  }

  watchCards();
}


// ==================================================
// Common utilities
// ==================================================

function node(tag, className, text) {
  const element = document.createElement(tag);

  if (className) {
    element.className = className;
  }

  if (text !== undefined) {
    element.textContent = text;
  }

  return element;
}

function announce(text) {
  $("status").textContent = text;
}

function showError(text = "") {
  $("error").textContent = text;
  $("error").hidden = !text;
}

function stored(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function persist(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    showError(
      "브라우저 저장 공간을 사용할 수 없어 새로 열면 사용자 설정이 초기화돼요."
    );
  }
}

async function api(path, body) {
  const controller = new AbortController();

  const timeout = setTimeout(
    () => controller.abort(),
    path === "/api/recommend"
      ? state.recommendationTimeout
      : 12000
  );

  try {
    const response = await fetch(path, {
      method: body === undefined ? "GET" : "POST",

      headers: {
        "Content-Type": "application/json",
        "X-Profile-ID": state.profile?.id || "",
      },

      body: body === undefined
        ? undefined
        : JSON.stringify(body),

      signal: controller.signal,
    });

    const data = await response.json();

    if (!response.ok) {
      throw Object.assign(
        new Error(
          data.error || "요청을 처리하지 못했어요."
        ),
        {status: response.status}
      );
    }

    return data;

  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error(
        "연결이 오래 걸리고 있어요. 다시 시도해 주세요."
      );
    }

    if (error instanceof TypeError) {
      throw new Error(
        "서버에 연결할 수 없어요. 서버가 실행 중인지 확인해 주세요."
      );
    }

    throw error;

  } finally {
    clearTimeout(timeout);
  }
}


// ==================================================
// Account and authentication
// ==================================================

function initial(name) {
  return Array.from(
    (name || "나").trim()
  )[0] || "나";
}

function renderAccount() {
  const button = $("account-open");
  const user = state.account;

  button.hidden =
    !state.googleLoginAvailable && !user;

  button.classList.toggle(
    "signed-in",
    Boolean(user)
  );

  if (user) {
    const avatar = node(
      "span",
      "avatar",
      initial(user.name)
    );

    avatar.setAttribute("aria-hidden", "true");

    button.replaceChildren(
      avatar,
      node(
        "span",
        "account-label",
        "마이페이지"
      )
    );

    button.setAttribute(
      "aria-label",
      `마이페이지 (${user.name || user.email})`
    );

  } else {
    button.replaceChildren(
      document.createTextNode("로그인")
    );

    button.removeAttribute("aria-label");
  }
}

function openAccount() {
  // Only signed-out visitors see this dialog; signed-in visitors go straight to my page.
  $("google-login").disabled = false;

  $("google-login-label").textContent =
    "Google 계정으로 로그인";

  $("account-status").textContent = "";

  $("account-dialog").showModal();
}

async function loginWithGoogle() {
  $("google-login").disabled = true;

  $("google-login-label").textContent =
    "Google로 이동하고 있어요…";

  $("account-status").textContent = "";

  try {
    const {url} = await api(
      "/api/auth/google/start",
      {}
    );

    try { sessionStorage.setItem("aac.afterLogin", "mypage"); } catch { /* the page still works, it just stays home */ }

    window.location.assign(url);

  } catch (error) {
    $("google-login").disabled = false;

    $("google-login-label").textContent =
      "Google 계정으로 로그인";

    $("account-status").textContent =
      error.message;
  }
}

async function logout() {
  $("logout").disabled = true;

  try {
    await api("/api/auth/logout", {});

    // Invalidate requests belonging to the old profile.
    state.personalRevision += 1;
    state.frequentRequest += 1;
    state.request += 1;

    state.account = null;
    state.favorites = new Set();
    state.frequentSentences = [];
    state.favoritePending = false;

    updateFavoriteUI();
    renderFrequentSentences();

    state.profile = await api(
      "/api/profiles",
      {name: "나"}
    );

    persist("aac.profile", state.profile.id);

    renderAccount();
    reset();
    goHome();

    showAccountNotice(
      "로그아웃했어요. 이 기기에서는 새 사용자로 시작해요."
    );

    await loadPersonalData();

  } catch (error) {
    showMypageError(error.message);

  } finally {
    $("logout").disabled = false;
  }
}

function showAccountNotice(text) {
  $("account-notice").textContent = text;
  $("account-notice").hidden = false;

  clearTimeout(showAccountNotice.timer);

  showAccountNotice.timer = setTimeout(() => {
    $("account-notice").hidden = true;
  }, 7000);
}

function readLoginResult() {
  const params = new URLSearchParams(
    window.location.search
  );

  const result = params.get("login");

  if (!result) return;

  params.delete("login");

  const query = params.toString();

  history.replaceState(
    null,
    "",
    window.location.pathname +
      (query ? `?${query}` : "") +
      window.location.hash
  );

  let afterLogin = null;
  try { afterLogin = sessionStorage.getItem("aac.afterLogin"); sessionStorage.removeItem("aac.afterLogin"); } catch { /* storage blocked */ }
  if (result === "success" && state.account && afterLogin === "mypage") history.replaceState(null, "", window.location.pathname + "#mypage");

  if (result === "success" && state.account) {
    showAccountNotice(
      `${state.account.name || "회원"}님, 로그인했어요. 이제 이야기 기록이 계정에 저장돼요.`
    );

  } else if (result === "failed") {
    showError(
      "Google 로그인을 마치지 못했어요. 잠시 후 다시 시도해 주세요."
    );
  }
}


// ==================================================
// Favorites
// ==================================================

function renderPersonalVisibility() {
  const adaptive =
    state.mode === "adaptive";

  $("favorites-open").hidden = !adaptive;
  $("frequent-section").hidden = !adaptive;
}

function updateFavoriteUI() {
  const count = state.favorites.size;

  $("favorites-count").textContent =
    String(count);

  $("favorites-count").hidden =
    count === 0;

  document.querySelectorAll(
    "button[data-favorite-id]"
  ).forEach((button) => {
    const id = button.dataset.favoriteId;

    const active = state.favorites.has(id);

    const label =
      state.byId.get(id)?.label || id;

    button.textContent = active ? "★" : "☆";

    button.classList.toggle(
      "active",
      active
    );

    button.setAttribute(
      "aria-pressed",
      String(active)
    );

    button.setAttribute(
      "aria-label",
      active
        ? `${label} 즐겨찾기 해제`
        : `${label} 즐겨찾기 등록`
    );

    button.title = active
      ? "즐겨찾기 해제"
      : "즐겨찾기 등록";

    button.disabled = state.favoritePending;
  });
}

async function loadFavorites() {
  const revision = state.personalRevision;

  try {
    const result = await api(
      "/api/favorites"
    );

    if (
      revision !== state.personalRevision
    ) {
      return;
    }

    state.favorites = new Set(
      result.favorites.filter(
        (id) => state.byId.has(id)
      )
    );

    updateFavoriteUI();
    renderFavorites();

  } catch (error) {
    if (
      revision !== state.personalRevision
    ) {
      return;
    }

    $("favorites-status").textContent =
      error.message;
  }
}

async function toggleFavorite(id) {
  if (
    state.mode !== "adaptive" ||
    state.favoritePending ||
    !state.byId.has(id)
  ) {
    return;
  }

  const revision = state.personalRevision;

  const removing = state.favorites.has(id);

  const path = removing
    ? "/api/favorites/remove"
    : "/api/favorites/add";

  state.favoritePending = true;

  updateFavoriteUI();

  $("favorites-status").textContent = "";

  try {
    const result = await api(
      path,
      {symbol_id: id}
    );

    if (
      revision !== state.personalRevision
    ) {
      return;
    }

    state.favorites = new Set(
      result.favorites.filter(
        (symbolId) => state.byId.has(symbolId)
      )
    );

    const label = state.byId.get(id).label;

    const message = removing
      ? `${label} 즐겨찾기를 해제했어요.`
      : `${label} 즐겨찾기에 추가했어요.`;

    $("favorites-status").textContent =
      message;

    announce(message);

    renderFavorites();

  } catch (error) {
    if (
      revision !== state.personalRevision
    ) {
      return;
    }

    $("favorites-status").textContent =
      error.message;

    if (!$("favorites-dialog").open) {
      showError(error.message);
    }

  } finally {
    if (
      revision === state.personalRevision
    ) {
      state.favoritePending = false;

      updateFavoriteUI();
    }
  }
}

function favoriteButton(symbol) {
  const active =
    state.favorites.has(symbol.id);

  const button = node(
    "button",
    "favorite-toggle",
    active ? "★" : "☆"
  );

  button.type = "button";

  button.dataset.favoriteId = symbol.id;

  button.classList.toggle(
    "active",
    active
  );

  button.setAttribute(
    "aria-pressed",
    String(active)
  );

  button.setAttribute(
    "aria-label",
    active
      ? `${symbol.label} 즐겨찾기 해제`
      : `${symbol.label} 즐겨찾기 등록`
  );

  button.title = active
    ? "즐겨찾기 해제"
    : "즐겨찾기 등록";

  button.disabled = state.favoritePending;

  button.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();

    toggleFavorite(symbol.id);
  });

  return button;
}

function renderFavorites() {
  const grid = $("favorites-symbols");

  const symbols = [...state.favorites]
    .map((id) => state.byId.get(id))
    .filter(Boolean);

  $("favorites-empty").hidden =
    symbols.length > 0;

  grid.replaceChildren(
    ...symbols.map(
      (symbol) => symbolButton(
        symbol,
        true,
        true
      )
    )
  );

  updateFavoriteUI();

  if ($("favorites-dialog").open) {
    presentCards(
      "favorites-symbols",
      JSON.stringify(symbols.map(
        (symbol) => symbol.id
      ))
    );
  }
}

function openFavorites() {
  if (state.mode !== "adaptive") return;

  touch();

  $("favorites-status").textContent = "";

  cardExposure["favorites-symbols"].key =
    null;

  $("favorites-dialog").showModal();

  renderFavorites();
}


// ==================================================
// History-based sentence recommendations
// ==================================================

async function loadFrequentSentences() {
  const revision = state.personalRevision;
  const request = ++state.frequentRequest;

  try {
    const result = await api(
      "/api/recommended-sentences"
    );

    if (
      revision !== state.personalRevision ||
      request !== state.frequentRequest
    ) {
      return;
    }

    state.frequentSentences =
      result.recommendations
        .filter((item) =>
          Array.isArray(item.symbols) &&
          item.symbols.length > 0 &&
          item.symbols.length <= 12 &&
          item.symbols.every(
            (id) => state.byId.has(id)
          )
        )
        .slice(0, 3);

    $("frequent-status").textContent = "";

    renderFrequentSentences();

  } catch (error) {
    if (
      revision !== state.personalRevision ||
      request !== state.frequentRequest
    ) {
      return;
    }

    $("frequent-status").textContent =
      error.message;
  }
}

function renderFrequentSentences() {
  const list = $("frequent-list");

  const recommendations =
    state.frequentSentences;

  $("frequent-empty").hidden =
    recommendations.length > 0;

  list.replaceChildren(
    ...recommendations.map((item) => {
      const button = node(
        "button",
        "frequent-card"
      );

      button.type = "button";

      button.disabled =
        state.generating ||
        state.confirming ||
        state.selected.length > 0;

      const symbols = node(
        "span",
        "frequent-symbols"
      );

      const visible = item.symbols.slice(0, 3);

      for (const id of visible) {
        const symbol = state.byId.get(id);

        if (symbol) {
          symbols.append(
            symbolVisual(
              symbol,
              "frequent-symbol"
            )
          );
        }
      }

      // Usage is shown only as "n회 사용"; the label lists every symbol.
      const content = node(
        "span",
        "frequent-content"
      );

      const labels = item.symbols.map(
        (id) => state.byId.get(id).label
      );

      content.append(
        node(
          "span",
          "frequent-label",
          labels.join(" · ")
        ),

        node(
          "span",
          "frequent-frequency",
          `${item.frequency}회 사용`
        )
      );

      button.append(
        symbols,
        content,
        node(
          "span",
          "frequent-arrow",
          "→"
        )
      );

      button.setAttribute(
        "aria-label",
        `${labels.join(", ")} 문장으로 만들기`
      );

      button.addEventListener("click", () => {
        chooseFrequentSentence(item);
      });

      return button;
    })
  );
}

async function chooseFrequentSentence(item) {
  if (
    state.mode !== "adaptive" ||
    state.generating ||
    state.confirming ||
    state.selected.length
  ) {
    return;
  }

  const ids = [...item.symbols];

  if (
    !ids.length ||
    ids.length > 12 ||
    new Set(ids).size !== ids.length ||
    !ids.every((id) => state.byId.has(id))
  ) {
    showError(
      "추천 문장의 그림을 불러올 수 없어요."
    );

    return;
  }

  // A recommendation card requires one actual click.
  touch();

  state.selected = ids;
  state.category = null;
  state.softCategory = false;
  state.excluded = [];
  state.page = 0;

  invalidateSentence();

  renderCategories();
  renderSelected();
  renderFrequentSentences();

  updateBoard();
  renderAll();
  renderFavorites();

  showError();

  announce(
    "자주 사용하는 그림을 선택했어요."
  );

  // Generate through the existing sentence API.
  await generate();
}

async function loadPersonalData() {
  renderPersonalVisibility();

  await Promise.all([
    loadFavorites(),
    loadFrequentSentences(),
  ]);
}


// ==================================================
// Selection and interaction state
// ==================================================

function touch() {
  recordExposedCards(
    cardObserver.takeRecords()
  );

  if (state.started === null) {
    state.started = performance.now();
  }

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
  state.selected = [];
  state.excluded = [];
  state.page = 0;
  state.category = null;
  state.softCategory = false;

  state.clicks = 0;
  state.started = null;

  cardExposure.total = 0;

  for (const gridId of [
    "symbols",
    "all-symbols",
    "favorites-symbols",
  ]) {
    cardExposure[gridId].key = null;
    cardExposure[gridId].seen.clear();
  }

  invalidateSentence();

  renderPersonalVisibility();
  renderCategories();
  renderSelected();
  renderFavorites();
  renderFrequentSentences();

  updateBoard();

  showError();

  if ("speechSynthesis" in window) {
    speechSynthesis.cancel();
  }
}

function choose(id, initialCategory = null) {
  if (
    !state.byId.has(id) ||
    state.selected.includes(id)
  ) {
    return;
  }

  if (state.selected.length >= 12) {
    showError(
      "그림은 12개까지 선택할 수 있어요. 문장을 전달한 뒤 새 이야기를 시작해 주세요."
    );

    return;
  }

  touch();

  state.selected.push(id);
  state.excluded = [];
  state.page = 0;

  if (state.mode === "adaptive") {
    state.category = initialCategory;
    state.softCategory = Boolean(initialCategory);
  }

  renderCategories();

  invalidateSentence();

  renderSelected();

  updateBoard();
  renderAll();
  renderFavorites();

  showError();

  announce(
    `${state.byId.get(id).label} 선택. ${state.selected.length}개의 그림을 골랐어요.`
  );
}

function remove(id) {
  touch();

  state.selected = state.selected.filter(
    (item) => item !== id
  );

  state.excluded = [];
  state.page = 0;

  if (state.mode === "adaptive") {
    state.category = null;
    state.softCategory = false;
  }

  renderCategories();

  invalidateSentence();

  renderSelected();

  updateBoard();
  renderAll();
  renderFavorites();

  announce("그림을 취소했어요.");
}


// ==================================================
// Symbol rendering
// ==================================================

function symbolVisual(
  symbol,
  className = "symbol-icon"
) {
  const wrap = node(
    "span",
    className
  );

  wrap.setAttribute("aria-hidden", "true");

  if (symbol.image) {
    const img = document.createElement("img");

    img.className = "aac-symbol-image";
    img.src = symbol.image;
    img.alt = "";
    img.loading = "lazy";
    img.decoding = "async";

    img.addEventListener("error", () => {
      wrap.replaceChildren(
        document.createTextNode(
          symbol.icon || "□"
        )
      );
    }, {once: true});

    wrap.append(img);

  } else {
    wrap.textContent = symbol.icon || "□";
  }

  return wrap;
}

function symbolButton(
  symbol,
  all = false,
  fromFavorites = false
) {
  const button = node(
    "button",
    "symbol-card"
  );

  button.type = "button";

  button.dataset.category =
    symbol.semantic_category;

  button.dataset.symbol = symbol.id;

  button.setAttribute(
    "aria-label",
    `${symbol.label}${state.selected.includes(symbol.id) ? " (선택됨)" : " 선택"}`
  );

  button.append(
    symbolVisual(symbol),
    node("span", "", symbol.label)
  );

  if (all) {
    button.setAttribute(
      "aria-pressed",
      String(
        state.selected.includes(symbol.id)
      )
    );

    button.disabled =
      state.selected.includes(symbol.id);
  }

  button.addEventListener("click", () => {
    countCard(button, activeCardGrid());

    choose(symbol.id);

    if (
      fromFavorites &&
      $("favorites-dialog").open
    ) {
      $("favorites-dialog").close();
    }
  });

  // Keep the static comparison board unchanged.
  if (state.mode !== "adaptive") {
    return button;
  }

  // Separate buttons prevent a favorite click
  // from selecting the symbol itself.
  const wrapper = node(
    "div",
    "symbol-card-wrapper has-favorite"
  );

  wrapper.append(
    button,
    favoriteButton(symbol)
  );

  return wrapper;
}

function renderCategories() {
  const categories = [
    {id: null, label: "모두"},
    ...state.categories,
  ];

  $("categories").replaceChildren(
    ...categories.map((category) => {
      const button = node(
        "button",
        "category",
        category.label
      );

      button.setAttribute(
        "aria-pressed",
        String(
          category.id === state.category
        )
      );

      button.addEventListener("click", () => {
        touch();

        state.category = category.id;
        state.softCategory = false;
        state.excluded = [];
        state.page = 0;

        renderCategories();
        renderSelected();

        updateBoard();

        [...$("categories").children]
          .find(
            (b) =>
              b.textContent === category.label
          )
          ?.focus();
      });

      return button;
    })
  );
}

function renderSelected() {
  if (state.selected.length) {
    $("selected").replaceChildren(
      ...state.selected.map((id) => {
        const symbol = state.byId.get(id);

        const button = node(
          "button",
          "token"
        );

        button.setAttribute(
          "aria-label",
          `${symbol.label} 선택 취소`
        );

        button.append(
          symbolVisual(
            symbol,
            "token-symbol"
          ),

          node(
            "span",
            "",
            symbol.label
          ),

          node(
            "span",
            "remove",
            "✕"
          )
        );

        button.addEventListener(
          "click",
          () => remove(id)
        );

        return button;
      })
    );

  } else {
    const empty = node(
      "div",
      "empty-selection"
    );

    empty.append(
      node("span", "", "💬"),

      node(
        "p",
        "",
        "나의 이야기가 여기에 모여요."
      )
    );

    $("selected").replaceChildren(empty);
  }

  $("selection-count").textContent =
    `${state.selected.length} / 12개`;

  $("undo").disabled =
    state.selected.length === 0;

  $("clear").disabled =
    state.selected.length === 0 &&
    !state.category;

  $("generate").disabled =
    state.selected.length === 0 ||
    state.generating;

  for (const mode of [
    "adaptive",
    "static",
  ]) {
    $(`mode-${mode}`).disabled =
      state.selected.length > 0;

    $(`mode-${mode}`).title =
      state.selected.length
        ? "새 이야기를 시작하면 방식을 바꿀 수 있어요."
        : "";
  }

  renderFrequentSentences();
}

function renderGrid(symbols) {
  const focusedId = $("symbols").contains(
    document.activeElement
  )
    ? document.activeElement.dataset.symbol
    : null;

  $("symbols").classList.toggle(
    "initial-board",
    state.mode === "static" &&
      state.selected.length === 0
  );

  $("symbols").replaceChildren(
    ...symbols.map((symbol) =>
      symbolButton(
        symbol,
        state.mode === "static"
      )
    )
  );

  if (!symbols.length) {
    $("symbols").append(
      node(
        "p",
        "empty-grid",
        "이 분류의 그림을 모두 봤어요.\n다른 분류나 전체 그림을 선택해 보세요."
      )
    );
  }

  $("symbols").setAttribute(
    "aria-busy",
    "false"
  );

  if (focusedId) {
    const same = [
      ...$("symbols").querySelectorAll(
        "button[data-symbol]"
      ),
    ].find(
      (button) =>
        button.dataset.symbol === focusedId
    );

    (
      same ||
      $("symbols").querySelector("button") ||
      $("all-open")
    ).focus({preventScroll: true});
  }

  presentCards(
    "symbols",
    JSON.stringify([
      state.mode,
      state.category,
      state.context,
      state.page,
      state.selected,
      symbols.map((symbol) => symbol.id),
    ])
  );

  updateFavoriteUI();
}

function renderInitialCategories() {
  const grid = $("symbols");

  grid.classList.add("initial-board");

  grid.replaceChildren(
    ...state.categories.map((category) => {
      const id =
        CATEGORY_REPRESENTATIVES[category.id];

      const representative = id
        ? state.byId.get(id)
        : null;

      const button = node(
        "button",
        "symbol-card"
      );

      button.dataset.symbol =
        `category:${category.id}`;

      button.dataset.category =
        representative?.semantic_category || "";

      button.setAttribute(
        "aria-label",
        category.label
      );

      button.append(
        symbolVisual(
          representative || {
            icon: category.icon || "💬",
          }
        ),

        node(
          "span",
          "",
          category.label
        )
      );

      button.addEventListener("click", () => {
        countCard(
          button,
          activeCardGrid()
        );

        if (representative) {
          choose(
            representative.id,
            category.id
          );

        } else if (category.id === "other") {
          touch();

          state.category = category.id;
          state.softCategory = false;
          state.excluded = [];
          state.page = 0;

          renderCategories();
          renderSelected();

          updateBoard();

        } else {
          showError(
            "대표 그림을 찾을 수 없어요."
          );
        }
      });

      return button;
    })
  );

  grid.setAttribute(
    "aria-busy",
    "false"
  );

  presentCards(
    "symbols",
    "initial-categories"
  );
}


// ==================================================
// Adaptive and static boards
// ==================================================

async function updateBoard() {
  const request = ++state.request;

  $("grid-title").textContent =
    state.selected.length
      ? "다음으로 어떤 말을 더할까요?"
      : "이런 말부터 시작해 볼까요?";

  $("recommend-notice").textContent = "";

  renderPersonalVisibility();

  // Adaptive mode: fixed initial category board.
  if (initialCategoryBoard()) {
    state.recommendations = [];

    $("grid-title").textContent =
      "어떤 이야기를 하고 싶나요?";

    $("source").textContent =
      "카테고리 선택";

    $("refresh").disabled = true;

    $("refresh").textContent =
      "다른 그림 추천";

    renderInitialCategories();

    return;
  }

  // Static mode: preserve the comparison board.
  if (state.mode === "static") {
    const available = state.vocabulary.filter(
      (symbol) =>
        matchesCategory(
          symbol,
          state.category
        )
    );

    const pageSize =
      state.selected.length ? 6 : 16;

    const pages = Math.max(
      1,
      Math.ceil(
        available.length / pageSize
      )
    );

    state.page %= pages;

    renderGrid(
      available.slice(
        state.page * pageSize,
        (state.page + 1) * pageSize
      )
    );

    $("source").textContent =
      `기본 그림판 · ${state.page + 1}/${pages}`;

    $("refresh").textContent =
      "다음 그림 →";

    $("refresh").disabled =
      pages <= 1;

    return;
  }

  // Adaptive mode: six recommended symbols.
  if (
    $("symbols").classList.contains(
      "initial-board"
    )
  ) {
    $("symbols").classList.remove(
      "initial-board"
    );

    $("symbols").replaceChildren(
      node(
        "p",
        "empty-grid",
        "그림을 준비하고 있어요…"
      )
    );
  }

  $("symbols").setAttribute(
    "aria-busy",
    "true"
  );

  watchCards();

  $("refresh").disabled = true;

  $("source").textContent =
    "추천 준비 중…";

  try {
    const result = await api(
      "/api/recommend",
      {
        selected: [...state.selected],
        excluded: [...state.excluded],
        category: state.category,
        soft_category: state.softCategory,
        context: state.context,
        limit: 6,
      }
    );

    if (request !== state.request) {
      return;
    }

    if (result.source === "fallback") {
      state.recommendations = [];
      $("symbols").replaceChildren();
      throw new Error("AI 추천을 받지 못했어요. 다시 시도해 주세요.");
    }

    state.recommendations =
      result.symbols.map(
        (symbol) => symbol.id
      );

    renderGrid(result.symbols);

    $("source").textContent =
      result.source === "local_llm"
        ? "내 기기 AI 추천"
        : result.source === "llm"
          ? "클라우드 AI 추천"
          : "기본 맞춤 추천";

    $("recommend-notice").textContent =
      result.notice || "";

    $("refresh").textContent =
      result.remaining
        ? "↻ 다른 그림 추천"
        : "↻ 첫 추천 다시 보기";

    $("refresh").disabled = false;

  } catch (error) {
    if (request !== state.request) {
      return;
    }

    $("symbols").setAttribute(
      "aria-busy",
      "false"
    );

    watchCards();

    $("source").textContent =
      "연결 확인 필요";

    $("recommend-notice").textContent =
      `${error.message} 전체 그림은 계속 사용할 수 있어요.`;

    $("refresh").disabled = false;

    $("refresh").textContent =
      "↻ 추천 다시 시도";
  }
}


// ==================================================
// All symbols dialog
// ==================================================

const ALL_PAGE_SIZE = 48;

function renderAll() {
  if (!$("all-dialog").open) return;

  const total = state.vocabulary.length;

  const pages = Math.max(
    1,
    Math.ceil(
      total / ALL_PAGE_SIZE
    )
  );

  state.allPage = Math.min(
    Math.max(0, state.allPage),
    pages - 1
  );

  const from =
    state.allPage * ALL_PAGE_SIZE;

  const visible = state.vocabulary.slice(
    from,
    from + ALL_PAGE_SIZE
  );

  $("all-symbols").replaceChildren(
    ...visible.map(
      (symbol) =>
        symbolButton(symbol, true)
    )
  );

  $("all-count").textContent =
    `${total}개 중 ${from + 1}~${from + visible.length}개 그림`;

  $("all-page-label").textContent =
    `${state.allPage + 1} / ${pages} 페이지`;

  $("all-prev").disabled =
    state.allPage === 0;

  $("all-next").disabled =
    state.allPage >= pages - 1;

  presentCards(
    "all-symbols",
    state.allPage
  );

  updateFavoriteUI();
}

function changeAllPage(delta) {
  recordExposedCards(
    cardObserver.takeRecords()
  );

  state.allPage += delta;

  renderAll();

  $("all-symbols").scrollTop = 0;

  $("all-page-label").focus({
    preventScroll: true,
  });
}


// ==================================================
// Sentence generation and confirmation
// ==================================================

async function generate() {
  if (
    !state.selected.length ||
    state.generating
  ) {
    return;
  }

  state.generating = true;

  const revision = state.revision;

  $("generate").disabled = true;

  $("generate").textContent =
    "문장을 만들고 있어요…";

  renderFrequentSentences();

  showError();

  try {
    const result = await api(
      "/api/sentence",
      {
        selected: [...state.selected],
        context: state.context,
      }
    );

    if (revision !== state.revision) {
      return;
    }

    $("sentence").value =
      result.sentence;

    const source = {
      local_llm: "내 기기 AI가 만든 문장이에요.",
      llm: "클라우드 AI가 만든 문장이에요.",
      fallback: "AI 문장을 확인할 수 없어 그림 이름을 표시했어요.",
      local: "문장 AI가 설정되지 않아 그림 이름을 표시했어요.",
    }[result.source];
    $("sentence-source").textContent = source || "직접 고칠 수도 있어요.";
    $("sentence-panel").hidden = false;

    $("sentence").focus();

    announce(
      "문장을 만들었어요. 내용을 확인해 주세요."
    );

  } catch (error) {
    if (revision === state.revision) {
      showError(error.message);
    }

  } finally {
    state.generating = false;

    $("generate").textContent =
      "✦ 문장으로 만들기";

    renderSelected();
  }
}

function displayOutput(sentence, symbols) {
  $("output-text").textContent =
    sentence;

  $("output-symbols").textContent =
    symbols.map(
      (id) =>
        state.byId.get(id)?.icon || ""
    ).join(" ");

  $("speech-status").textContent = "";

  $("speak").disabled =
    !("speechSynthesis" in window);

  if ($("speak").disabled) {
    $("speech-status").textContent =
      "이 브라우저는 음성 읽기를 지원하지 않아요. 화면의 문장을 보여 주세요.";
  }

  if (!$("output-dialog").open) {
    $("output-dialog").showModal();
  }
}

async function confirmSentence() {
  const sentence =
    $("sentence").value.trim();

  if (!sentence) {
    $("sentence").focus();

    showError(
      "전달할 문장을 입력해 주세요."
    );

    return;
  }

  if (state.confirming) return;

  recordExposedCards(
    cardObserver.takeRecords()
  );

  const now = performance.now();

  const measurement = state.measurement ??= {
    selection_count: state.clicks,

    elapsed_ms: Math.min(
      86400000,
      Math.round(
        now - (state.started ?? now)
      )
    ),

    cards_seen: Math.min(
      1000000,
      cardExposure.total
    ),
  };

  displayOutput(
    sentence,
    state.selected
  );

  if (state.saved) {
    $("save-status").textContent =
      "내 이야기에 저장했어요.";

    return;
  }

  state.confirming = true;

  $("confirm").disabled = true;

  $("save-status").textContent =
    "내 이야기에 저장하고 있어요…";

  const revision = state.revision;

  const personalRevision =
    state.personalRevision;

  try {
    await api(
      "/api/confirm",
      {
        id: state.messageId,
        selected: [...state.selected],
        sentence,
        mode: state.mode,
        context: state.context,
        ...measurement,
      }
    );

    if (
      personalRevision !==
      state.personalRevision
    ) {
      return;
    }

    if (revision === state.revision) {
      state.saved = true;

      // Closed before the save finished: clear now, as closing would have.
      if (
        state.mode === "adaptive" &&
        !$("output-dialog").open
      ) {
        reset();
      }
    }

    $("save-status").textContent =
      "내 이야기에 저장했어요.";

    // Refresh frequently used combinations
    // only after successful confirmation.
    await loadFrequentSentences();

  } catch (error) {
    if (
      personalRevision ===
      state.personalRevision
    ) {
      $("save-status").textContent =
        `저장하지 못했어요. ${error.message} 이 창을 닫고 전달하기를 다시 눌러 주세요.`;
    }

  } finally {
    state.confirming = false;

    $("confirm").disabled = false;

    renderFrequentSentences();
  }
}


// ==================================================
// Text-to-speech
// ==================================================

function speak() {
  if (!("speechSynthesis" in window)) {
    return;
  }

  speechSynthesis.cancel();

  const utterance =
    new SpeechSynthesisUtterance(
      $("output-text").textContent
    );

  utterance.lang = "ko-KR";
  utterance.rate = 0.85;

  const koreanVoice = speechSynthesis
    .getVoices()
    .find(
      (voice) =>
        voice.lang.startsWith("ko")
    );

  if (koreanVoice) {
    utterance.voice = koreanVoice;
  }

  utterance.onstart = () => {
    $("speech-status").textContent =
      "내 이야기를 읽고 있어요.";
  };

  utterance.onend = () => {
    $("speech-status").textContent =
      "이야기를 다 읽었어요.";
  };

  utterance.onerror = (event) => {
    $("speech-status").textContent =
      ["canceled", "interrupted"].includes(
        event.error
      )
        ? "읽기를 멈췄어요."
        : "음성을 읽지 못했어요. 기기의 한국어 음성 설정을 확인해 주세요.";
  };

  speechSynthesis.speak(utterance);
}


// ==================================================
// History and statistics
// ==================================================

const KOREA_DATE = new Intl.DateTimeFormat("ko-KR", {timeZone: "Asia/Seoul", year: "numeric", month: "numeric", day: "numeric", weekday: "short"});
const KOREA_TIME = new Intl.DateTimeFormat("ko-KR", {timeZone: "Asia/Seoul", hour: "numeric", minute: "2-digit"});
function koreaParts(iso) {
  const parts = Object.fromEntries(KOREA_DATE.formatToParts(new Date(iso)).map((part) => [part.type, part.value]));
  return {year: Number(parts.year), month: Number(parts.month), day: Number(parts.day), weekday: parts.weekday};
}
// "11월 29일 (일)"; the year shows only when it is not this year.
function koreaDay(iso) {
  const day = koreaParts(iso), year = day.year === koreaParts(new Date().toISOString()).year ? "" : `${day.year}년 `;
  return `${year}${day.month}월 ${day.day}일 (${day.weekday})`;
}
function longDate(isoDate) { const [year, month, day] = isoDate.split("-").map(Number); return `${year}년 ${month}월 ${day}일`; }
function shortDate(isoDate) { const [, month, day] = isoDate.split("-").map(Number); return `${month}월 ${day}일`; }

function historyEntry(message, onDeleted) {
  const item = node("div", "history-item");
  const show = node("button", "history-show");
  show.type = "button"; show.title = "다시 보여주기";
  show.append(node("span", "history-sentence", message.sentence), node("span", "history-time", KOREA_TIME.format(new Date(message.created_at))));
  show.addEventListener("click", () => {
    displayOutput(message.sentence, message.symbols); $("save-status").textContent = "이전에 전한 이야기예요.";
  });
  const remove = node("button", "quiet history-delete", "지우기");
  remove.type = "button";
  remove.setAttribute("aria-label", `“${message.sentence}” 지우기`);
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
  if (mypage) $("account-open").setAttribute("aria-current", "page"); else $("account-open").removeAttribute("aria-current");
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
  $("mp-since").textContent = data.summary.first_used ? `${longDate(data.summary.first_used)}부터 사용` : "";
  renderSummary(data.summary);
  const period = PERIOD_TEXT[data.period];
  $("mp-activity-caption").textContent = `${period} · 이야기 ${data.period_summary.messages}개`;
  $("mp-ranking-caption").textContent = period;
  renderActivity(data.activity, data.period);
  state.mypage.ranking = data.ranking; renderRanking(data.ranking);
  renderPairs(data.pairs);
}

function renderSummary(summary) {
  const tiles = [
    ["전한 이야기", `${summary.messages}개`, ""],
    ["고른 그림", `${summary.symbols}개`, ""],
    ["사용한 날", `${summary.active_days}일`, summary.streak_days > 1 ? `${summary.streak_days}일째 연속` : ""],
    ["작성 시간", summary.average_seconds == null ? "기록 없음" : `평균 ${Math.round(summary.average_seconds)}초`, ""],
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
  // Few bars carry their number on top; the 30-day view relies on the hover tip instead.
  const labelled = activity.length <= 12;
  const bars = node("div", labelled ? "mp-bars labelled" : "mp-bars");
  bars.setAttribute("aria-hidden", "true");
  const every = activity.length <= 12 ? 1 : activity.length <= 31 ? 5 : Math.ceil(activity.length / 8);
  activity.forEach((row, index) => {
    const column = node("div", "mp-bar-col");
    column.dataset.tip = `${row.label} · 이야기 ${row.messages}개`;
    const track = node("div", "mp-bar-track"), bar = node("span", row.messages ? "mp-bar" : "mp-bar empty");
    bar.style.height = row.messages ? `${Math.max(4, (row.messages / max) * 100)}%` : "";
    if (labelled && row.messages) bar.append(node("span", "mp-bar-value", String(row.messages)));
    track.append(bar);
    const named = index % every === 0 || index === activity.length - 1;
    column.append(track, node("span", "mp-bar-label", named ? row.label : ""));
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
  box.replaceChildren(bars, table);
}

const RANKING_PREVIEW = 5;

function renderRanking(rows) {
  const list = $("mp-ranking"), more = $("mp-ranking-more");
  more.hidden = rows.length <= RANKING_PREVIEW;
  more.textContent = state.mypage.rankingOpen ? "접기" : `${rows.length}위까지 보기`;
  more.setAttribute("aria-expanded", String(state.mypage.rankingOpen));
  if (!rows.length) { list.replaceChildren(node("li", "mp-empty", "이 기간에 고른 그림이 없어요.")); return; }
  const max = rows[0].count;
  const visible = state.mypage.rankingOpen ? rows : rows.slice(0, RANKING_PREVIEW);
  list.replaceChildren(...visible.map((row, index) => {
    const item = node("li", "mp-rank-item");
    const body = node("div", "mp-rank-body"), top = node("div", "mp-rank-top");
    top.append(node("span", "mp-rank-label", row.label), node("span", "mp-rank-note", `마지막 ${shortDate(row.last_used)}`));
    const meter = node("div", "mp-meter"), fill = node("span");
    fill.style.width = `${Math.max(4, (row.count / max) * 100)}%`;
    meter.append(fill); meter.setAttribute("aria-hidden", "true");
    body.append(top, meter);
    item.append(node("span", "mp-rank-no", String(index + 1)), symbolVisual(row, "mp-rank-symbol"), body, node("span", "mp-rank-count", `${row.count}회`));
    return item;
  }));
}

function renderPairs(pairs) {
  if (!pairs.length) { $("mp-pairs").replaceChildren(node("li", "mp-empty", "아직 이어서 고른 그림이 없어요.")); return; }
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
    const query = new URLSearchParams({limit: "20"});
    if (!fresh && state.mypage.nextBefore) query.set("before", state.mypage.nextBefore);
    const result = await api(`/api/history?${query}`);
    if (fresh) $("mp-history").replaceChildren();
    for (const message of result.messages) {
      const day = koreaDay(message.created_at);
      if (day !== state.mypage.lastDay) { $("mp-history").append(node("h3", "mp-day", day)); state.mypage.lastDay = day; }
      $("mp-history").append(historyEntry(message, afterMypageDelete));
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
  // Frequent sentences come from history, so a deleted message must leave them too.
  loadMypage(); updateBoard(); loadFrequentSentences();
}

async function exportHistory(status) {
  try {
    const data = await api("/api/export");
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], {type: "application/json"}));
    const anchor = node("a"); anchor.href = url; anchor.download = "aac-interactions.json"; anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (error) { status.textContent = error.message; }
}

// ==================================================
// Event bindings
// ==================================================

function bind() {
  $("undo").addEventListener(
    "click",
    () => {
      if (state.selected.length) {
        remove(
          state.selected.at(-1)
        );
      }
    }
  );

  $("clear").addEventListener(
    "click",
    reset
  );

  $("generate").addEventListener(
    "click",
    generate
  );

  $("confirm").addEventListener(
    "click",
    confirmSentence
  );

  $("sentence").addEventListener(
    "input",
    newMessageId
  );

  $("favorites-open").addEventListener(
    "click",
    openFavorites
  );

  $("context").addEventListener(
    "change",
    () => {
      touch();

      state.context = $("context").value;
      state.excluded = [];

      updateBoard();
    }
  );

  $("refresh").addEventListener(
    "click",
    () => {
      touch();

      if (state.mode === "static") {
        state.page += 1;

      } else {
        state.excluded = [
          ...new Set([
            ...state.excluded,
            ...state.recommendations,
          ]),
        ];

        const available =
          state.vocabulary.filter(
            (symbol) =>
              !state.selected.includes(
                symbol.id
              ) &&
              matchesCategory(
                symbol,
                state.category
              )
          );

        if (
          available.every(
            (symbol) =>
              state.excluded.includes(
                symbol.id
              )
          )
        ) {
          state.excluded = [];
        }
      }

      updateBoard();
    }
  );

  for (const mode of [
    "adaptive",
    "static",
  ]) {
    $(`mode-${mode}`).addEventListener(
      "click",
      () => {
        if (state.selected.length) {
          return;
        }

        state.mode = mode;

        for (const m of [
          "adaptive",
          "static",
        ]) {
          $(`mode-${m}`).setAttribute(
            "aria-pressed",
            String(m === mode)
          );
        }

        reset();
      }
    );
  }

  $("all-open").addEventListener(
    "click",
    () => {
      touch();

      state.allPage = 0;

      cardExposure["all-symbols"].key =
        null;

      $("all-dialog").showModal();

      renderAll();

      $("all-symbols").scrollTop = 0;

      $("all-next").focus();
    }
  );

  $("all-prev").addEventListener(
    "click",
    () => changeAllPage(-1)
  );

  $("all-next").addEventListener(
    "click",
    () => changeAllPage(1)
  );

  document.querySelectorAll(
    "[data-close]"
  ).forEach((button) =>
    button.addEventListener(
      "click",
      () => {
        $(button.dataset.close).close();
      }
    )
  );

  document.querySelectorAll(
    "dialog"
  ).forEach((dialog) =>
    dialog.addEventListener(
      "close",
      watchCards
    )
  );

  document.addEventListener(
    "visibilitychange",
    watchCards
  );

  $("speak").addEventListener(
    "click",
    speak
  );

  $("stop-speech").addEventListener(
    "click",
    () => {
      if ("speechSynthesis" in window) {
        speechSynthesis.cancel();
      }

      $("speech-status").textContent =
        "읽기를 멈췄어요.";
    }
  );

  $("output-dialog").addEventListener(
    "close",
    () => {
      if ("speechSynthesis" in window) {
        speechSynthesis.cancel();
      }

      // A delivered message starts a fresh board, so frequent sentences
      // are usable right away. Unsaved messages stay for a retry.
      if (state.mode === "adaptive" && state.saved) {
        reset();

        if ($("mypage-view").hidden) $("board").focus();
      }
    }
  );

  $("new-message").addEventListener(
    "click",
    () => {
      $("output-dialog").close();

      reset();

      if ($("mypage-view").hidden) $("board").focus(); else goHome("board");
    }
  );

  $("account-open").addEventListener("click", openMypage);
  $("mypage-back").addEventListener("click", () => goHome());
  window.addEventListener("hashchange", route);
  for (const button of document.querySelectorAll("[data-period]")) button.addEventListener("click", () => {
    if (state.mypage.period === button.dataset.period) return;
    state.mypage.period = button.dataset.period; loadMypage();
  });
  $("mp-history-more").addEventListener("click", () => loadMypageHistory(false));
  $("mp-ranking-more").addEventListener("click", () => { state.mypage.rankingOpen = !state.mypage.rankingOpen; renderRanking(state.mypage.ranking || []); });
  $("mp-export").addEventListener("click", () => exportHistory($("mp-data-status")));
  $("mp-delete-all").addEventListener("click", () => { $("mp-delete-confirm").hidden = false; $("mp-delete-no").focus(); });
  $("mp-delete-no").addEventListener("click", () => { $("mp-delete-confirm").hidden = true; $("mp-delete-all").focus(); });
  $("mp-delete-yes").addEventListener("click", async () => {
    try {
      await api("/api/history/clear", {});
      $("mp-delete-confirm").hidden = true; $("mp-data-status").textContent = "이야기 기록을 모두 지웠어요.";
      // Clear history recommendations, but retain manually saved favorites.
      state.frequentSentences = []; renderFrequentSentences();
      loadMypage(); loadMypageHistory(true); updateBoard(); loadFrequentSentences();
    } catch (error) { $("mp-data-status").textContent = error.message; }
  });

  $("google-login").addEventListener(
    "click",
    loginWithGoogle
  );

  $("logout").addEventListener(
    "click",
    logout
  );

  $("settings-open").addEventListener(
    "click",
    () => {
      $("profile-name").value =
        state.profile.name;

      $("cloud-enabled").checked =
        state.profile.cloud_enabled;

      $("cloud-enabled").disabled =
        !state.cloudAvailable;

      $("large-text").checked =
        document.documentElement
          .classList.contains("large");

      $("settings-status").textContent =
        state.localModelAvailable
          ? "로컬 AI가 설정되어 있어요. 아래 설정은 클라우드 AI 사용 여부예요."
          : state.cloudAvailable
            ? ""
            : "로컬 모델 설치 전에는 기본 추천을 사용해요.";

      // Signed in, history is managed on my page.
      $("settings-data").hidden = Boolean(state.account);

      $("delete-confirm").hidden = true;

      $("settings-dialog").showModal();
    }
  );

  $("settings-form").addEventListener(
    "submit",
    async (event) => {
      event.preventDefault();

      try {
        state.profile = await api(
          "/api/profile",
          {
            name: $("profile-name").value,

            cloud_enabled:
              $("cloud-enabled").checked,
          }
        );

        document.documentElement
          .classList.toggle(
            "large",
            $("large-text").checked
          );

        persist(
          "aac.large",
          String(
            $("large-text").checked
          )
        );

        $("settings-dialog").close();

        updateBoard();

      } catch (error) {
        $("settings-status").textContent =
          error.message;
      }
    }
  );

  $("export").addEventListener(
    "click",
    () => exportHistory($("settings-status"))
  );

  $("delete-history").addEventListener(
    "click",
    () => {
      $("delete-confirm").hidden = false;
    }
  );

  $("delete-cancel").addEventListener(
    "click",
    () => {
      $("delete-confirm").hidden = true;
    }
  );

  $("delete-confirm-yes").addEventListener(
    "click",
    async () => {
      try {
        await api(
          "/api/history/clear",
          {}
        );

        $("delete-confirm").hidden = true;

        $("settings-status").textContent =
          "이야기 기록을 지웠어요.";

        // Clear history recommendations,
        // but retain manually saved favorites.
        state.frequentSentences = [];

        renderFrequentSentences();

        await loadFrequentSentences();

        updateBoard();

      } catch (error) {
        $("settings-status").textContent =
          error.message;
      }
    }
  );
}


// ==================================================
// Application initialization
// ==================================================

async function start() {
  try {
    const bootstrap = await api(
      "/api/bootstrap"
    );

    state.vocabulary =
      bootstrap.vocabulary;

    state.categories =
      bootstrap.categories;

    state.byId = new Map(
      state.vocabulary.map(
        (symbol) =>
          [symbol.id, symbol]
      )
    );

    state.cloudAvailable =
      bootstrap.cloud_available;

    state.localModelAvailable =
      bootstrap.local_model_available;

    state.recommendationTimeout =
      bootstrap.recommendation_timeout_ms ||
      35000;

    state.googleLoginAvailable =
      Boolean(
        bootstrap.google_login_available
      );

    const auth = await api(
      "/api/auth/me"
    );

    state.account = auth.authenticated
      ? auth.user
      : null;

    const profileId =
      stored("aac.profile");

    if (state.account || profileId) {
      state.profile = {
        id: profileId || "",
      };

      try {
        state.profile = await api(
          "/api/profile"
        );

        persist(
          "aac.profile",
          state.profile.id
        );

      } catch (error) {
        if (error.status !== 401) {
          throw error;
        }

        state.profile = null;
      }
    }

    if (!state.profile) {
      state.profile = await api(
        "/api/profiles",
        {name: "나"}
      );

      persist(
        "aac.profile",
        state.profile.id
      );
    }

    renderAccount();
    readLoginResult();

    document.documentElement
      .classList.toggle(
        "large",
        stored("aac.large") === "true"
      );

    state.context = $("context").value;
    bind();

    renderPersonalVisibility();
    renderCategories();
    renderSelected();
    route();

    await updateBoard();

    // Load personal features for the current profile.
    await loadPersonalData();

  } catch (error) {
    showError(
      `${error.message} 페이지를 새로 열어 다시 시도해 주세요.`
    );
  }
}

start();