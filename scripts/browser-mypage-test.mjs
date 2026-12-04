// Optional browser check for my page. Requires Node 20+ and CHROMIUM_PATH. Google sign-in is faked by the bridge.
import {mkdir, writeFile} from "node:fs/promises";
import assert from "node:assert/strict";
import {withBrowser} from "./browser-harness.mjs";

await withBrowser(async ({send, evaluate, until, errors, navigate}) => {
  const click = (selector) => evaluate(`document.querySelector(${JSON.stringify(selector)}).click()`);
  const text = (selector) => evaluate(`document.querySelector(${JSON.stringify(selector)})?.textContent ?? ""`);
  await mkdir("artifacts", {recursive: true});
  async function screenshot(name) {
    const shot = await send("Page.captureScreenshot", {format: "png", captureBeyondViewport: true});
    await writeFile(`artifacts/${name}.png`, Buffer.from(shot.data, "base64"));
  }
  async function tell(first, second) {
    await until(`document.querySelector('#symbols [data-symbol="category:${first}"]') !== null`);
    await click(`#symbols [data-symbol="category:${first}"]`);
    await until(`document.querySelector('#symbols [data-symbol="${second}"]') !== null`);
    await click(`#symbols [data-symbol="${second}"]`);
    await click("#generate");
    await until('document.querySelector("#sentence").value.length > 0');
    await click("#confirm");
    await until('document.querySelector("#save-status").textContent === "내 이야기에 저장했어요."');
    await click("#new-message");
  }

  await navigate();
  await until('document.querySelectorAll("#symbols button").length === 16');
  // History made before signing in moves to the account at first login.
  await tell("eat", "bread");
  await tell("eat", "bread");

  // Signed out, the my-page button opens the login dialog instead.
  await until('!document.querySelector("#account-open").hidden');
  // Signed out, the header button says what it does: log in.
  assert.equal(await text("#account-open"), "로그인");
  await click("#account-open");
  assert.equal(await evaluate('document.querySelector("#account-dialog").open'), true);
  assert.match(await text("#account-dialog"), /마이페이지/);
  assert.equal(await evaluate('document.querySelector("#mypage-view").hidden'), true);
  await click('[data-close="account-dialog"]');

  // Sign in the way the login button does, then follow Google's redirect back to the callback.
  const callback = await evaluate(`(async () => {
    const response = await fetch("/api/auth/google/start", {method: "POST", headers: {"Content-Type": "application/json",
      "X-Profile-ID": localStorage.getItem("aac.profile")}, body: "{}"});
    const state = new URL((await response.json()).url).searchParams.get("state");
    sessionStorage.setItem("aac.afterLogin", "mypage");
    return "/auth/google/callback?code=browser-test&state=" + encodeURIComponent(state);
  })()`);
  await send("Page.navigate", {url: "http://localhost:8765" + callback});
  await until('location.hash === "#mypage" && !document.querySelector("#mypage-view").hidden');
  await until('document.querySelectorAll("#mp-summary .mp-tile").length === 4 && document.querySelectorAll("#mp-history .history-item").length === 2');
  assert.equal(await text("#mypage-title"), "브라우저님의 기록");
  assert.match(await text("#mp-summary"), /전한 이야기2개/);
  assert.equal(await evaluate('document.querySelector("#account-open").getAttribute("aria-current")'), "page");
  // Both symbols were chosen twice; ties fall back to a stable ID order.
  assert.match(await text("#mp-ranking li:nth-child(1)"), /빵.*2회/);
  assert.match(await text("#mp-ranking li:nth-child(2)"), /먹고 싶어요.*2회/);
  assert.ok(await evaluate(`Boolean(document.querySelector('#mp-ranking img[src="/symbols/bread.svg"]'))`));
  assert.equal(await evaluate('document.querySelectorAll("#mp-activity .mp-bar-col").length'), 7);
  assert.match(await text("#mp-pairs"), /먹고 싶어요→빵2회/);
  assert.equal(await evaluate('document.querySelector("#mp-personal")'), null);
  assert.equal(await evaluate('document.querySelector("#history-open")'), null);
  assert.equal(await evaluate('document.querySelector("#mp-activity table caption").textContent'), "최근 7일 사용 횟수");
  await screenshot("mypage");

  await click('[data-period="year"]');
  // Months start at the first use, so a new account sees one bar, not twelve.
  await until('document.querySelectorAll("#mp-activity .mp-bar-col").length === 1');
  assert.equal(await evaluate('document.querySelector("[data-period=year]").getAttribute("aria-pressed")'), "true");

  // Delete one message after confirming; the numbers follow.
  await click("#mp-history .history-delete");
  assert.equal(await evaluate('document.querySelector("#mp-history .history-confirm").hidden'), false);
  await click("#mp-history .history-confirm .danger");
  await until('document.querySelectorAll("#mp-history .history-item").length === 1');
  await until('/전한 이야기1개/.test(document.querySelector("#mp-summary").textContent)');

  await send("Emulation.setDeviceMetricsOverride", {width: 390, height: 844, deviceScaleFactor: 1, mobile: true});
  await until('document.documentElement.scrollWidth <= window.innerWidth');
  await screenshot("mypage-mobile");
  await send("Emulation.setDeviceMetricsOverride", {width: 1365, height: 1000, deviceScaleFactor: 1, mobile: false});

  await click("#mypage-back");
  await until('!document.querySelector("#home-view").hidden && location.hash === ""');
  await click("#account-open");
  await until('!document.querySelector("#mypage-view").hidden');
  await click("#logout");
  await until('!document.querySelector("#home-view").hidden && document.querySelector("#account-open").textContent === "로그인"');
  assert.match(await text("#account-notice"), /로그아웃/);
  assert.deepEqual(errors, []);
  console.log("PASS: my page sign-in gate, statistics, period switch, single delete, mobile layout, back, logout. Screenshots: artifacts/mypage*.png");
}, {fakeGoogle: true});
