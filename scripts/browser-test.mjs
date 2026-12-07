// Optional browser integration check. Requires Node 20+ and CHROMIUM_PATH.
import {mkdir, writeFile} from "node:fs/promises";
import assert from "node:assert/strict";
import {readEvalCards, showEvalToast, trackEvalCards} from "./eval-overlay.mjs";
import {withBrowser} from "./browser-harness.mjs";

await withBrowser(async ({send, evaluate, until, errors, navigate}) => {
  await navigate();
  const click = (selector) => evaluate(`document.querySelector(${JSON.stringify(selector)}).click()`);
  await until('document.querySelectorAll("#symbols button").length === 16 && document.querySelector("#symbols").getAttribute("aria-busy") === "false"');
  await mkdir("artifacts", {recursive: true});
  async function screenshot(name) {
    const shot = await send("Page.captureScreenshot", {format: "png", captureBeyondViewport: true});
    await writeFile(`artifacts/${name}.png`, Buffer.from(shot.data, "base64"));
  }
  await screenshot("desktop");
  await trackEvalCards({evaluate});
  await click('[data-symbol="category:eat"]');
  await until('document.querySelector("#symbols [data-symbol=bread]") !== null');
  await click('#symbols [data-symbol="bread"]');
  await click("#generate");
  // Without a model the draft is the selected labels verbatim; the user edits it if needed.
  await until('document.querySelector("#sentence").value.includes("빵")');
  const drafted = await evaluate('document.querySelector("#sentence").value');
  await click("#confirm");
  await until('document.querySelector("#save-status").textContent === "내 이야기에 저장했어요."');
  assert.equal(await evaluate('document.querySelector("#output-text").textContent'), drafted.trim());
  await screenshot("message");
  const exposures = await readEvalCards({evaluate});
  assert.ok(exposures.total >= exposures.previews.length);
  assert.ok(exposures.previews.some((card) => card.label === "빵" && card.image === "/symbols/bread.svg"));
  await showEvalToast({evaluate}, {
    durationMs: 1234, completed: true, count: exposures.total, previews: exposures.previews, score: 5,
  });
  assert.equal(await evaluate('document.getElementById("aac-eval-result").matches(":popover-open")'), true);
  assert.match(await evaluate('document.querySelector("#aac-eval-result [role=status]").textContent'), /완료 시간 1.23초 · 카드 노출/);
  assert.ok(await evaluate(`Boolean(document.querySelector('#aac-eval-result img[src="/symbols/bread.svg"]'))`));
  await screenshot("eval-result");
  await click("#aac-eval-result button");
  assert.equal(await evaluate('document.getElementById("aac-eval-result")'), null);
  await click("#new-message");
  // The confirmed message is stored with its measurements (history lives on my page now).
  const stored = await evaluate(`fetch("/api/history", {headers: {"X-Profile-ID": localStorage.getItem("aac.profile")}}).then((r) => r.json())`);
  assert.equal(stored.messages.length, 1);
  assert.ok(stored.messages[0].cards_seen > 0 && stored.messages[0].elapsed_ms > 0);
  assert.ok(stored.stats.some((row) => row.average_cards_seen > 0));
  await click("#all-open");
  assert.equal(await evaluate('document.querySelectorAll("#all-symbols button[data-symbol]").length'), 48);
  await click("#all-next");
  assert.match(await evaluate('document.querySelector("#all-page-label").textContent'), /^2 /);
  await click("#all-prev");
  await click('#all-symbols [data-symbol="bathroom"]');
  await click('[data-close="all-dialog"]');
  assert.equal(await evaluate('document.querySelectorAll("#selected .token").length'), 1);
  await click("#undo");
  assert.equal(await evaluate('document.querySelectorAll("#selected .token").length'), 0);
  await click("#mode-static");
  assert.equal(await evaluate('document.querySelector("#mode-static").getAttribute("aria-pressed")'), "true");
  await click("#refresh");
  assert.ok((await evaluate('document.querySelector("#source").textContent')).includes("2/"));
  await click("#mode-adaptive");
  await send("Emulation.setDeviceMetricsOverride", {width: 390, height: 844, deviceScaleFactor: 1, mobile: true});
  await until('document.querySelector("#symbols").getAttribute("aria-busy") === "false"');
  assert.equal(await evaluate('document.documentElement.scrollWidth <= window.innerWidth'), true);
  await screenshot("mobile");
  await click("#settings-open");
  assert.equal(await evaluate('document.querySelector("#cloud-enabled").disabled'), true);
  await click("#delete-history"); await click("#delete-confirm-yes");
  await until('document.querySelector("#settings-status").textContent.includes("기록을 지웠어요")');
  await click('[data-close="settings-dialog"]');
  const cleared = await evaluate(`fetch("/api/history", {headers: {"X-Profile-ID": localStorage.getItem("aac.profile")}}).then((r) => r.json())`);
  assert.equal(cleared.messages.length, 0);
  assert.deepEqual(errors, []);
  console.log("PASS: browser communication, persistence and metrics, full vocabulary paging, undo, static mode, mobile layout, consent, deletion. Screenshots: artifacts/*.png");
});
