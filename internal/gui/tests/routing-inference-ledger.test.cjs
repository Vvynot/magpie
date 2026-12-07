// #9264: one client request can make more than one provider inference.
// A search continuation and its answer each keep their own usage and price,
// and the final inference's cache rate is shown beside the client request's
// total. A continuation is never presented as a retry. The numbers are the
// observed Gemini 4 request: 29,715 + 3,465 uncached input, 27,555 cache read,
// 228 + 311 output, with the final inference at 88.83% and the request total
// at 45.37%. APIs are fixtures; no live gateway or private prompt is read.
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { test } = require("node:test");
const { chromium, webkit } = require("playwright");

const assets = path.resolve(__dirname, "../assets");
const now = new Date();
const model = "gemini-4-hydrogen";
const seat = { id: "relay@test", provider: "relay", name: "Tokenshop", who: "test@example.com", kind: "account", model };
const prompt = (turns) => ({
  window: 200000, tokens: 179247, counted: true, turns,
  parts: [
    { kind: "system", tokens: 52000, items: [{ name: "prompt", tokens: 52000 }] },
    { kind: "tools", tokens: 13449, items: [{ name: "tools", tokens: 13449 }] },
    { kind: "chat", tokens: 113798, items: [{ name: "turn", tag: "turns", n: turns, tokens: 113798 }] },
  ],
});
const route = (id, turns, inferences) => ({
  id, seq: id, time: new Date(now.getTime() - 20e3).toISOString(), agent: "codex",
  session: "cache-diagnosis", model: `relay/${model}`, provider: "relay",
  order: [seat], tries: [{ id: seat.id, model, start: now.toISOString(), done: true, status: 200, ms: 12000 }],
  done: true, status: 200, ms: 12000, tokens: 31020, out: 539,
  usage: [{ provider: "relay", model, in: 33180, cache_read: 27555, out: 539 }],
  inferences, cost: 0.024587, priced: true, unpriced: 0, prompt: prompt(turns),
});
const search = route(4, 4, [
  {
    index: 1, try: 1, role: "continuation", protocol: "chat", model, provider: "relay",
    in: 29715, cache_read: 0, cache_write: 0, out: 228, cost: 0.020364, priced: true,
  },
  {
    index: 2, try: 1, role: "final", protocol: "chat", model, provider: "relay",
    in: 3465, cache_read: 27555, cache_write: 0, out: 311, cost: 0.004223, priced: true,
    requestTraceId: "local-opaque-trace",
    diff: {
      against: 1, protocol: "chat", model, systemBytes: 51946, toolsBytes: 13449,
      messagesBytes: 31020, totalBytes: 96415, systemFingerprint: "sha256:system",
      toolsFingerprint: "sha256:tools", messagesFingerprint: "sha256:messages",
      byteLcp: 88720, firstDifferenceByte: 88720, firstDifferenceField: "messages",
      firstDifferenceMessage: 4, promptCacheKeyPresent: true,
      promptCacheKeyFingerprint: "sha256:cache-key",
      encoding: "identity", byteLcpExact: true, structure: "compared",
    },
  },
]);
const legacy = route(3, 3, undefined);
legacy.usage = [{ provider: "relay", model, in: 28191, cache_read: 27488, out: 39 }];
legacy.prompt = prompt(3);
delete legacy.inferences;
const bounded = route(2, 2, [
  {
    index: 1, try: 1, role: "retry", protocol: "chat", model, provider: "relay",
    in: 0, out: 0, status: 529, priced: false,
  },
  {
    index: 2, try: 1, role: "final", protocol: "chat", model, provider: "relay",
    in: 500, cache_read: 500, out: 20, cost: 0.002, priced: true,
    diff: {
      against: 1, totalBytes: 2 * 1024 * 1024, byteLcp: 1024 * 1024,
      byteLcpExact: false, byteLcpLowerBound: true, firstDifferenceByte: -1,
      promptCacheKeyPresent: true, encoding: "identity", structure: "bounded",
    },
  },
]);
bounded.model = `relay/${model}-bounded`;
bounded.tries[0].model = `${model}-bounded`;
for (const inference of bounded.inferences) inference.model = `${model}-bounded`;

function serve(lang) {
  const state = {
    agents: [{ id: "codex", name: "Codex", icon: "openai", fields: [] }],
    profiles: [],
    settings: { lang, theme: "light" },
  };
  const routes = [search, legacy, bounded];
  return async (request) => {
    const url = new URL(request.request().url());
    const json = (data) => request.fulfill({ json: data });
    if (url.pathname === "/boot.js") return request.fulfill({ contentType: "text/javascript", body: `window.bootPrefs = {lang:"${lang}",theme:"light",web:true};` });
    if (url.pathname === "/wails/runtime.js") return request.fulfill({ contentType: "text/javascript", body: "export const Window = {};" });
    if (url.pathname === "/api/state") return json(state);
    if (url.pathname === "/api/gateway/trace") {
      if (url.searchParams.get("wait")) return;
      return json({ mine: true, now: new Date().toISOString(), seq: 4, totals: { requests: 2, rerouted: 0, errors: 0 }, routes });
    }
    if (url.pathname === "/api/gateway/history") return json({ cut: false, days: [], routes: [] });
    if (url.pathname === "/api/groups") return json({ groups: [], models: [], pools: [] });
    if (url.pathname === "/api/providers") return json({ providers: [], presets: [], excluded: [], gateway: { running: true, window: true, url: "http://127.0.0.1:3999" } });
    if (url.pathname.startsWith("/api/")) return json({});
    const file = path.join(assets, url.pathname === "/" ? "index.html" : url.pathname);
    const contentType = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".png": "image/png" }[path.extname(file)];
    return request.fulfill({ body: await fs.readFile(file).catch(() => ""), contentType });
  };
}

const texts = {
  en: { final: "Final inference cache", usage: "Final inference usage", total: "Client request total cache", continuation: "Search continuation", finalRole: "Final", retry: "Retry", cache: "Prompt cache · final inference" },
  zh: { final: "最终推理缓存", usage: "最终推理用量", total: "客户端请求总缓存", continuation: "搜索续答", finalRole: "最终", retry: "重试", cache: "提示词缓存 · 最终推理" },
  "zh-TW": { final: "最終推理快取", usage: "最終推理用量", total: "用戶端請求總快取", continuation: "搜尋續答", finalRole: "最終", retry: "重試", cache: "提示詞快取 · 最終推理" },
  ja: { final: "最終推論キャッシュ", usage: "最終推論の使用量", total: "クライアントリクエスト全体のキャッシュ", continuation: "検索の続き", finalRole: "最終", retry: "再試行", cache: "プロンプトキャッシュ · 最終推論" },
  de: { final: "Cache der letzten Inferenz", usage: "Nutzung der letzten Inferenz", total: "Cache der gesamten Client-Anfrage", continuation: "Suchfortsetzung", finalRole: "Letzte", retry: "Wiederholung", cache: "Prompt-Cache · letzte Inferenz" },
};

for (const engine of (process.env.BROWSER ? [process.env.BROWSER] : ["chromium", "webkit"])) {
  for (const lang of ["en", "zh", "zh-TW", "ja", "de"]) {
    test(`${engine} ${lang}: a search continuation has its own usage and final-vs-total cache`, async (t) => {
      const browser = await (engine === "webkit" ? webkit.launch() : chromium.launch({ channel: "chromium" }));
      const page = await browser.newPage({ viewport: { width: 1280, height: 900 }, reducedMotion: "reduce" });
      t.after(() => browser.close());
      page.setDefaultTimeout(7000);
      page.setDefaultNavigationTimeout(60000);
      const errors = [];
      page.on("pageerror", (e) => errors.push(e.message));
      await page.route("**/*", serve(lang));
      await page.goto("http://magpie.test/?view=routing");

      const selected = page.locator(".rt-req[aria-pressed='true']");
      await selected.waitFor();
      assert.match(await selected.locator(".cache-hit .v").textContent(), /45\.37%$/);
      const rowTip = await selected.locator(".cache-hit").getAttribute("title");
      assert.match(rowTip, /45\.369227%/);
      assert.match(rowTip, /88\.829787%/);
      assert.match(rowTip, /Client request total|客户端请求总计|用戶端請求總計|クライアントリクエスト合計|Client-Anfrage gesamt/);
      assert.match(rowTip, new RegExp(texts[lang].usage));

      const ledger = page.locator(".rt-inf-ledger");
      await ledger.waitFor();
      const rates = ledger.locator(".rt-inf-rate");
      assert.equal(await rates.count(), 2);
      assert.match(await rates.nth(0).textContent(), /88\.83%/);
      assert.match(await rates.nth(1).textContent(), /45\.37%/);
      assert.match(await rates.nth(0).textContent(), new RegExp(texts[lang].final));
      assert.match(await rates.nth(1).textContent(), new RegExp(texts[lang].total));

      const entries = ledger.locator(".rt-inf-row");
      assert.equal(await entries.count(), 2);
      assert.match(await entries.nth(0).textContent(), new RegExp(texts[lang].continuation));
      assert.match(await entries.nth(1).textContent(), new RegExp(texts[lang].finalRole));
      assert.doesNotMatch(await ledger.textContent(), /29,715.*Retry|Retry.*29,715|重试|重試|再試行|Wiederholung/i);
      assert.match(await entries.nth(0).textContent(), /29,715|29\.715|29 715/);
      assert.match(await entries.nth(1).textContent(), /27,555|27\.555|27 555/);
      assert.match(await entries.nth(1).textContent(), /\$0\.004|0,004/);
      assert.match(await entries.nth(1).textContent(), /88\.83%/);
      const diff = await entries.nth(1).locator(".rt-inf-diff").textContent();
      const diffBytes = await page.evaluate(() => t("{n} outbound bytes", { n: ledNum(96415) }));
      const diffPrefix = await page.evaluate(() => t("{n} byte common prefix", { n: ledNum(88720) }));
      const diffMessage = await page.evaluate(() => t(", message {n}", { n: ledNum(4) }));
      assert(diff.includes(diffBytes), diff);
      assert(diff.includes(diffPrefix), diff);
      assert(diff.includes(diffMessage), diff);
      assert.doesNotMatch(await ledger.textContent(), /billed|实际账单|實際帳單|請求額|実際の請求|abgerechnet/i);

      const ctxCache = page.locator(".rt-ctx .ctx-cache");
      await ctxCache.waitFor();
      assert.match(await ctxCache.locator(".ctx-k").textContent(), new RegExp(texts[lang].cache));
      assert.match(await ctxCache.locator(".ctx-big b").textContent(), /88\.83%/);

      for (const width of [1100, 480, 360]) {
        await page.setViewportSize({ width, height: 900 });
        await page.waitForTimeout(100);
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false, `horizontal overflow at ${width}px`);
        const outside = await ledger.locator(".rt-inf-row").evaluateAll((rows) => rows.some((row) => {
          const box = row.getBoundingClientRect();
          return [...row.querySelectorAll("*")].some((e) => {
            const r = e.getBoundingClientRect();
            return r.width > 0 && (r.left < box.left - 0.5 || r.right > box.right + 0.5);
          });
        }));
        assert.equal(outside, false, `inference row content outside its box at ${width}px`);
      }

      await page.setViewportSize({ width: 1280, height: 900 });
      await page.locator(".rt-req").filter({ hasText: `${model}-bounded` }).click();
      const lowerBound = await page.evaluate(() => t("At least {n} byte common prefix", { n: ledNum(1024 * 1024) }));
      const boundedLimit = await page.evaluate(() => t("The byte comparison is limited to the retained request prefix"));
      await page.waitForFunction(([a, b]) => {
        const text = document.querySelector(".rt-inf-diff")?.textContent || "";
        return text.includes(a) && text.includes(b);
      }, [lowerBound, boundedLimit]);
      const retry = page.locator(".rt-inf-row.retry");
      assert.equal(await retry.count(), 1);
      assert.match(await retry.textContent(), /HTTP 529/);
      assert.match(await retry.textContent(), new RegExp(texts[lang].retry));
      assert.deepEqual(errors, []);
    });
  }
}
