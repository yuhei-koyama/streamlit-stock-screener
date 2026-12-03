"use strict";

const modes = ["off", "threshold", "top100"];
const stateLabels = {
  match: "成立",
  miss: "不成立",
  unknown: "判定不可",
  excluded: "対象外",
};
const numberFormat = new Intl.NumberFormat("ja-JP", { maximumFractionDigits: 2 });
const timestampFormat = new Intl.DateTimeFormat("ja-JP", {
  dateStyle: "short",
  timeStyle: "short",
  timeZone: "Asia/Tokyo",
});
const pageSize = 100;
const markPrefix = "browser-screener:";
const elements = Object.fromEntries([
  "decision-date", "strategy-name", "search-input", "clear-search", "mode-fieldset",
  "results-region", "result-status", "mode-counts", "evaluated-count", "unknown-count",
  "excluded-count", "results-table-container", "results-body", "loading-state",
  "empty-state", "empty-title", "empty-detail", "snapshot-error", "retry-button",
  "more-state", "show-more", "snapshot-notes", "snapshot-meta",
].map((id) => [id, document.getElementById(id)]));

let universe = [];
let modeData = {};
let mode = "off";
let limit = pageSize;

function normalizeQuery(value) {
  return value.normalize("NFKC").toLocaleLowerCase("ja-JP").replace(/\s+/gu, "");
}

function formatValue(value, unit) {
  return Number.isFinite(value) ? `${numberFormat.format(value)} ${unit}` : "—";
}

function compareStocks(left, right) {
  const leftTurnover = left.turnover ?? -Infinity;
  const rightTurnover = right.turnover ?? -Infinity;
  if (leftTurnover !== rightTurnover) return rightTurnover - leftTurnover;
  return left.ticker.localeCompare(right.ticker, "ja-JP");
}

function validateSnapshot(snapshot) {
  if (snapshot?.schema_version !== 1 ||
      !/^\d{4}-\d{2}-\d{2}$/u.test(snapshot.decision_date) ||
      !Array.isArray(snapshot.rows)) {
    throw new Error("Unsupported snapshot format");
  }
  for (const row of snapshot.rows) {
    if (typeof row?.ticker !== "string" || typeof row.name !== "string" ||
        !modes.every((key) => Object.hasOwn(stateLabels, row.states?.[key])) ||
        ![row.close, row.turnover].every((value) => value === null || Number.isFinite(value))) {
      throw new Error("Invalid snapshot row");
    }
  }
  return snapshot;
}

function tableCell(className, label) {
  const cell = document.createElement("td");
  cell.className = className;
  cell.setAttribute("role", "cell");
  if (label) cell.dataset.label = label;
  return cell;
}

function stockRow(stock) {
  const state = stock.states[mode];
  const row = document.createElement("tr");
  row.setAttribute("role", "row");
  row.dataset.ticker = stock.ticker;
  row.dataset.state = state;

  const identity = tableCell("stock-cell");
  const name = document.createElement("span");
  name.className = "stock-name";
  name.textContent = stock.name || stock.ticker;
  const ticker = document.createElement("span");
  ticker.className = "stock-code";
  ticker.textContent = stock.ticker;
  identity.append(name, ticker);
  const reason = stock.reasons?.[mode] || stock.reason;
  if ((state === "unknown" || state === "excluded") && typeof reason === "string" && reason) {
    const note = document.createElement("span");
    note.className = "stock-reason";
    note.textContent = reason;
    identity.append(note);
  }

  const close = tableCell("close-cell number-cell", "終値");
  close.textContent = formatValue(stock.close, "円");
  const turnover = tableCell("turnover-cell number-cell", "平均売買代金");
  turnover.textContent = formatValue(stock.turnover === null ? null : stock.turnover / 100_000_000, "億円");
  const outcome = tableCell("state-cell");
  const indicator = document.createElement("span");
  indicator.className = "indicator";
  indicator.dataset.state = state;
  indicator.textContent = stateLabels[state];
  outcome.append(indicator);

  row.append(identity, close, turnover, outcome);
  return row;
}

function render(reason) {
  if (reason !== "initial") {
    performance.clearMarks(`${markPrefix}change-start`);
    performance.clearMarks(`${markPrefix}change-ready`);
    performance.mark(`${markPrefix}change-start`);
  }

  const counts = modeData[mode].counts;
  const query = normalizeQuery(elements["search-input"].value);
  let listed = modeData[mode].matches;
  let matches = counts.match;
  if (query) {
    listed = universe.filter((stock) => stock.searchKeys.some((key) => key.includes(query)));
    const matching = listed.filter((stock) => stock.states[mode] === "match");
    matches = matching.length;
    listed = matching.concat(listed.filter((stock) => stock.states[mode] !== "match"));
  }
  const visibleStocks = listed.slice(0, limit);
  const fragment = document.createDocumentFragment();
  for (const stock of visibleStocks) fragment.append(stockRow(stock));
  elements["results-body"].replaceChildren(fragment);

  const matchLabel = `条件成立 ${numberFormat.format(matches)}件`;
  let summary = query ? `検索 ${numberFormat.format(listed.length)}件 · ${matchLabel}` : matchLabel;
  if (listed.length > limit) summary += `（${numberFormat.format(visibleStocks.length)}件を表示）`;
  elements["result-status"].textContent = summary;
  elements["evaluated-count"].textContent = numberFormat.format(counts.match + counts.miss);
  elements["unknown-count"].textContent = numberFormat.format(counts.unknown);
  elements["excluded-count"].textContent = numberFormat.format(counts.excluded);
  elements["clear-search"].hidden = !elements["search-input"].value;
  elements["results-table-container"].hidden = listed.length === 0;
  elements["empty-state"].hidden = listed.length > 0;
  elements["more-state"].hidden = listed.length <= limit;

  if (listed.length === 0) {
    if (query) {
      elements["empty-title"].textContent = "該当する銘柄が見つかりませんでした";
      elements["empty-detail"].textContent = "銘柄コードか社名を確認してください。";
    } else {
      elements["empty-title"].textContent = "条件成立の銘柄はありません";
      elements["empty-detail"].textContent = counts.unknown > 0
        ? `${numberFormat.format(counts.unknown)}銘柄は必要なデータが揃わず判定できませんでした。`
        : "";
    }
  }

  const mark = reason === "initial" ? "results-ready" : "change-ready";
  performance.mark(`${markPrefix}${mark}`);
  document.dispatchEvent(new CustomEvent("screener:rendered", {
    detail: { mode, matches, visible: visibleStocks.length, reason },
  }));
}

async function loadSnapshot() {
  elements["results-region"].setAttribute("aria-busy", "true");
  elements["result-status"].textContent = "判定結果を読み込み中";
  elements["snapshot-error"].hidden = true;
  elements["loading-state"].hidden = false;

  let snapshot;
  try {
    const response = await fetch("./snapshot.json", { cache: "no-cache" });
    if (!response.ok) throw new Error("Snapshot request failed");
    snapshot = validateSnapshot(await response.json());
  } catch {
    elements["loading-state"].hidden = true;
    elements["snapshot-error"].hidden = false;
    elements["result-status"].textContent = "読み込みに失敗しました";
    elements["results-region"].setAttribute("aria-busy", "false");
    return;
  }

  performance.mark(`${markPrefix}snapshot-ready`);
  universe = snapshot.rows.map((stock) => ({
    ...stock,
    searchKeys: [normalizeQuery(stock.ticker), normalizeQuery(stock.name)],
  }));
  universe.sort(compareStocks);
  modeData = Object.fromEntries(modes.map((key) => {
    const counts = { match: 0, miss: 0, unknown: 0, excluded: 0 };
    const matches = [];
    for (const stock of universe) {
      const state = stock.states[key];
      counts[state] += 1;
      if (state === "match") matches.push(stock);
    }
    return [key, { counts, matches }];
  }));

  elements["decision-date"].dateTime = snapshot.decision_date;
  elements["decision-date"].textContent = snapshot.decision_date;
  if (typeof snapshot.strategy === "string" && snapshot.strategy) {
    elements["strategy-name"].textContent = snapshot.strategy;
  }
  const meta = [`全${numberFormat.format(universe.length)}銘柄`];
  const timestamp = Date.parse(snapshot.generated_at);
  if (Number.isFinite(timestamp)) meta.push(`データ作成 ${timestampFormat.format(timestamp)}（日本時間）`);
  elements["snapshot-meta"].textContent = meta.join(" · ");
  elements["snapshot-notes"].hidden = false;
  elements["mode-counts"].hidden = false;
  elements["loading-state"].hidden = true;
  elements["search-input"].disabled = false;
  elements["mode-fieldset"].disabled = false;
  elements["results-region"].setAttribute("aria-busy", "false");
  render("initial");
}

elements["search-input"].addEventListener("input", () => {
  limit = pageSize;
  render("query");
});
elements["clear-search"].addEventListener("click", () => {
  elements["search-input"].value = "";
  elements["search-input"].focus();
  limit = pageSize;
  render("query");
});
elements["mode-fieldset"].addEventListener("change", (event) => {
  if (event.target.name !== "liquidity-mode" || !modes.includes(event.target.value)) return;
  mode = event.target.value;
  limit = pageSize;
  render("mode");
});
elements["show-more"].addEventListener("click", () => {
  limit += pageSize;
  render("page");
});
elements["retry-button"].addEventListener("click", loadSnapshot);
loadSnapshot();
