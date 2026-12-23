"use strict";

/** Short names for the bar's legend; the parts themselves use PARTS. */
const TIERS = {
  system: "Instructions",
  memories: "Memories",
  facts: "Linked facts",
  summary: "Summary",
  earlier: "Older matches",
  recent: "Conversation",
};
const SIGNALS = { semantic: "meaning", keyword: "shared words", graph: "connections", temporal: "date" };
const TYPES = { semantic: "fact", episode: "event", viewpoint: "opinion" };
const EXAMPLES = [
  "I live in Pune and work at Acme.",
  "I moved to Bangalore last month and joined Globex.",
  "Where do I live now, and where did I live before?",
];

const $ = (id) => document.getElementById(id);
let session = null;
let turns = []; // {text, spans, answer, error, running, budget, sheet}
let selected = -1;
let memories = [];
let auth = null; // the Supabase client, if this server has login set up
let account = null; // the logged-in user, or null in demo mode
let siteKeys = false; // the server has its own API keys, so people don't need theirs

/** Text always goes in as text nodes, never as HTML. */
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.flat(2).filter((child) => child != null && child !== false));
  return node;
}

/** Redraws a part only when its data changed, so focus, scroll and animations survive polling. */
const drawn = {};
function draw(id, data, build) {
  const key = JSON.stringify(data);
  if (drawn[id] === key) return;
  drawn[id] = key;
  $(id).replaceChildren(...[build()].flat());
}

const note = (text) => el("p", { className: "note" }, text);
/** Three pulsing dots; screen readers hear "Loading". */
const dots = () => el("div", { className: "dots", role: "img", ariaLabel: "Loading" }, el("i"), el("i"), el("i"));
const typeLabel = (type) => el("span", { className: `type ${type}` }, TYPES[type]);
const plural = (n, one, many = one + "s") => `${n.toLocaleString("en")} ${n === 1 ? one : many}`;
const find = (turn, name) => turn?.spans.findLast((span) => span.span === name);
const total = (tiers) => Object.values(tiers).reduce((sum, n) => sum + n, 0);

/** Who is asking: the login token, or this browser's demo id. Supabase refreshes the token when it expires. */
async function identity() {
  const token = (await auth?.auth.getSession())?.data.session?.access_token;
  if (token) return { Authorization: `Bearer ${token}` };
  let demo = localStorage.getItem("demo-id");
  if (!demo) localStorage.setItem("demo-id", (demo = crypto.randomUUID().replaceAll("-", "")));
  return { "X-Demo-Id": demo };
}

const keys = () => ({ "X-Nvidia-Key": localStorage.getItem("nvidia-key") ?? "", "X-Gemini-Key": localStorage.getItem("gemini-key") ?? "" });

async function api(path, options = {}) {
  let response;
  options.headers = { ...options.headers, ...(await identity()) };
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The server isn't answering. Check your connection, then try again.");
  }
  // the host answers with its own HTML page while the server starts or restarts
  const body = await response.json().catch(() => null);
  if (!body) throw new Error("The server is starting up. Wait a minute, then try again.", { cause: response.status });
  if (!response.ok) throw new Error(body.error, { cause: response.status });
  return body;
}

const RESTORED = "Loaded from your account. The details of this message are only in the browser that sent it.";
const RESET = "This chat was no longer on the server (a demo resets when the server restarts, or after 24 hours), "
  + "so it was cleared and your message starts a new conversation.";

/** Shows a problem under the message box; a note (like a reset) isn't an error, so it isn't red. */
function problem(text, isNote = false) {
  $("problem").textContent = text;
  $("problem").classList.toggle("note-only", isNote);
}

/** Forgets the chat in this browser, so a new message can't look like it continues one the server has lost. */
function clearChat() {
  session = null;
  turns = [];
  selected = -1;
  save();
  render();
}

async function send(text, note = "") {
  problem(note, true);
  $("send").disabled = $("new").disabled = true;
  const turn = { text, spans: [], answer: null, error: null, running: true, budget: 0, max: 0, sheet: null };
  try {
    const started = await api("/message", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...keys() }, // keys go with messages only
      body: JSON.stringify({ text, session }),
    });
    session = started.session;
    turn.from = started.from;
    turns.push(turn);
    selected = turns.length - 1;
    $("text").value = "";
    save();
  } catch (error) {
    if (error.cause === 410 && session) {
      clearChat();
      return send(text, RESET); // once: with no session the server can't answer 410 again
    }
    problem(error.message);
    $("send").disabled = $("new").disabled = false;
    return;
  }
  await follow(turn);
}

/** Shows a turn as it happens, until it is finished. Also picks one up again after a refresh. */
async function follow(turn) {
  $("send").disabled = $("new").disabled = true;
  render();
  $("log").scrollTop = $("log").scrollHeight;
  document.querySelector(".canvas").scrollTop = 0;
  try {
    while (turn.running) {
      await new Promise((resolve) => setTimeout(resolve, 250));
      const { spans, ...rest } = await api(`/turn?session=${session}&from=${turn.from}`);
      turn.from += spans.length;
      turn.spans.push(...spans);
      const answered = !turn.answer && rest.answer;
      Object.assign(turn, rest);
      turn.sheet = sheetOf(turn);
      render();
      if (answered && selected === turns.length - 1) $("log").scrollTop = $("log").scrollHeight;
    }
    save();
    memories = await api("/memories");
  } catch (error) {
    turn.running = false;
    const restarted = error.cause === 404;
    problem(restarted ? "The server was restarted before this message was finished. Send it again." : error.message);
    if (restarted) save(); // not after a lost connection: a refresh looks like one, and must pick the turn up again
  }
  $("send").disabled = $("new").disabled = false;
  render();
}

// shortcut: one chat is kept for all tabs and the last one to save wins, store one per session if that matters
const storage = new Promise((resolve) => {
  const open = indexedDB.open("agent-memory", 1);
  open.onupgradeneeded = () => open.result.createObjectStore("chat");
  open.onsuccess = () => resolve(open.result);
  open.onerror = () => resolve(null); // the page still works, but forgets the chat on refresh
});

/** Keeps the chat in this browser. localStorage would be too small for long messages. */
async function save() {
  const db = await storage;
  db?.transaction("chat", "readwrite").objectStore("chat").put({ session, turns }, chatKey());
}

async function saved() {
  const db = await storage;
  if (!db) return null;
  return new Promise((resolve) => {
    const request = db.transaction("chat").objectStore("chat").get(chatKey());
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => resolve(null);
  });
}

/** Splits the messages that were sent into tiers. Every tier but the last is one message, or none if it is empty. */
function sheetOf(turn) {
  const sizes = find(turn, "context")?.data;
  if (!sizes || !turn.sent.length) return null;
  const rest = [...turn.sent];
  return Object.entries(sizes)
    .filter(([, tokens]) => tokens)
    .map(([tier, tokens]) => ({ tier, tokens, messages: tier === "recent" ? rest : [rest.shift()] }));
}

/** Shows another message on the right, and brings it into view in the chat. */
function choose(i) {
  selected = i;
  render();
  const message = $("log").querySelectorAll(".message")[i];
  $("log").scrollTop = message.offsetTop - 48;
}

function stage(turn) {
  if (!turn?.running) return null;
  if (!find(turn, "recall")) return "recall";
  return turn.answer || turn.error ? "saved" : "context";
}

function render() {
  const turn = turns[selected];
  const now = stage(turn);
  $("tag-recall").textContent = now === "recall" ? "Searching" : "";
  $("tag-context").textContent = now === "context" ? "Model is answering" : "";
  $("tag-saved").textContent = now === "saved" ? "Picking out facts" : "";
  draw("log", [turns.map((t) => [t.text, t.answer, t.error, t.running]), selected, siteKeys], chat);
  draw("pages", [turns.map((t) => find(t, "context")?.data), selected, turn?.text], pagesView);
  $("steps").hidden = turns.length < 2;
  $("slider").max = turns.length; // before value, which is limited by it
  $("slider").value = selected + 1;
  $("slider").setAttribute("aria-valuetext", `Message ${selected + 1} of ${turns.length}`);
  $("previous").disabled = selected <= 0;
  $("next").disabled = selected >= turns.length - 1;
  const strip = document.querySelector(".pages");
  if (strip) strip.scrollTop = strip.children[selected].offsetTop - strip.clientHeight / 2;
  const recall = find(turn, "recall");
  draw("recall", [recall, !!turn, selected], () => recallView(turn, recall));
  const isNew = turn?.running && turn.sheet && !turn.shown;
  if (isNew) turn.shown = true;
  draw("context", [turn?.sheet, turn?.text, selected, turn?.spans.filter((x) => x.span === "compact").length], () => sheetView(turn, isNew));
  drawLinks(isNew);
  const extract = find(turn, "extract");
  draw("saved", [extract, turn?.running, !!turn], () => savedView(turn, extract));
  const fresh = extract?.data.saved.map((m) => m.memory_id) ?? [];
  draw("all", [memories, fresh], () => allView(fresh));
}

function chat() {
  if (!turns.length) {
    const examples = EXAMPLES.map((text) => {
      const button = el("button", { type: "button" }, text);
      button.onclick = () => {
        $("text").value = text;
        $("text").focus();
      };
      return el("li", {}, button);
    });
    return el(
      "div",
      { className: "intro" },
      el("p", {}, "Tell it a fact, change that fact, then ask about it. Watch on the right what gets looked up, sent and saved."),
      el("p", {}, "Try these in order:"),
      el("ol", {}, examples),
      siteKeys ? el("p", {}, "Don't share anything private: messages are sent to NVIDIA and Google through this site's accounts, unless you add your own API keys in Config.") : "",
    );
  }
  return turns.flatMap((turn, i) => {
    const button = el("button", { type: "button", className: "message", title: "Show what memory did" }, turn.text);
    button.ariaPressed = String(i === selected);
    button.onclick = () => {
      choose(i);
      $("log").querySelectorAll(".message")[i].focus();
    };
    const reply = turn.error
      ? el("span", { className: "error" }, `No answer. ${turn.error}`)
      : turn.answer
        ? withBold(turn.answer)
        : turn.running ? dots() : el("span", { className: "wait" }, "No answer arrived.");
    return [
      el("p", { className: "who" }, "You"),
      button,
      el("div", { className: "answer" }, el("p", { className: "who" }, "Agent"), ...[reply].flat()),
    ];
  });
}

/** Rows slide in for the newest message only, not when looking back at older ones. */
const arriving = () => (selected === turns.length - 1 ? "fresh" : "");

/** The model writes **bold**; everything else stays as typed. */
const withBold = (text) => text.split(/\*\*(.+?)\*\*/).map((part, i) => (i % 2 ? el("strong", {}, part) : part));

function failed(span, text) {
  return [note(text), el("p", { className: "error" }, span.error)];
}

/** One small page per message, as tall as the text that was sent. */
function pagesView() {
  if (!turns.length) return note("Send a message. You'll see the exact text the model reads, and which memories went into it.");
  const sizes = turns.map((t) => find(t, "context")?.data);
  const largest = Math.max(1, ...sizes.filter(Boolean).map(total));
  return [
    el("p", { className: "which" }, `Message ${selected + 1} of ${turns.length}: `, el("q", {}, turns[selected].text)),
    el(
      "div",
      { className: "pages" },
      sizes.map((tiers, i) => {
        const sheet = el("span", { className: "mini" });
        for (const [tier, n] of Object.entries(tiers ?? {})) {
          if (!n) continue;
          const part = el("i");
          part.style.cssText = `height:${Math.max(2, (68 * n) / largest)}px;background:var(--${tier})`;
          sheet.append(part);
        }
        const size = tiers ? total(tiers).toLocaleString("en") : turns[i].restored ? "–" : "…";
        const page = el("button", { type: "button", className: "page", title: `Message ${i + 1}` }, sheet, size);
        page.ariaLabel = `Message ${i + 1}, ${size} tokens`;
        page.ariaPressed = String(i === selected);
        page.onclick = () => {
          choose(i);
          $("pages").querySelectorAll(".page")[i].focus();
        };
        return page;
      }),
    ),
    note("One page per message, with its size in tokens. The model rereads everything each time, so pages grow until older messages are summarized."),
  ];
}

/** Says that a memory, or the named parts of it, no longer holds. */
function outdatedBadge(memory) {
  const text = memory.outdated ? "outdated" : memory.ended.length > 0 && `outdated: ${memory.ended.join(", ")}`;
  return text && [" ", el("span", { className: "badge" }, text)];
}

function recallView(turn, span) {
  if (turn?.restored) return note(RESTORED);
  if (!turn) return note("Your message is compared with everything stored. The best matches appear here.");
  if (!span) return note("Comparing your message with everything stored.");
  if (span.error) return failed(span, "The lookup failed, so the agent answered without memories.");
  if (!span.data.length) return note("Memory was empty, so there was nothing to look up.");
  const aboutPast = span.data.some((memory) => memory.outdated && !memory.factors.outdated);
  const rows = span.data.map((memory, i) => {
    const { match, recency, persistence, outdated: penalty } = memory.factors;
    const found = Object.entries(memory.signals).map(([name, rank]) => `${SIGNALS[name]} #${rank}`);
    const summary = el(
      "summary",
      {},
      el("span", { className: "text" }, memory.content),
      el("span", { className: "mono" }, memory.score.toFixed(4), penalty && `, cut to ${penalty}×`),
      memory.ended.length > 0 && outdatedBadge(memory),
    );
    const row = el(
      "details",
      { className: memory.outdated ? "memory outdated" : "memory" },
      summary,
      el("p", {}, `Found by ${found.join(", ")}.`),
      el("p", { className: "mono" }, `${match.toFixed(4)} match`),
      el("p", { className: "mono" }, `× ${recency.toFixed(2)} recency`),
      el("p", { className: "mono" }, `× ${persistence.toFixed(2)} importance`),
      penalty && el("p", { className: "mono" }, `× ${penalty} outdated`),
    );
    row.dataset.i = i;
    row.ontoggle = () => drawLinks(false);
    row.onpointerenter = row.onfocusin = () => point(i);
    row.onpointerleave = row.onfocusout = () => point(null);
    return el("li", {}, row);
  });
  return [
    el("ol", { className: "memories" }, rows),
    note(
      (aboutPast ? "Your message mentions the past or a date, so outdated memories keep their full score. " : "") +
        "A thicker line means a stronger match. Open a memory to see how it was scored.",
    ),
  ];
}

/** Highlights one memory, its line and its place on the page. */
function point(i) {
  $("stage").classList.toggle("pointing", i !== null);
  for (const node of $("stage").querySelectorAll("[data-i]")) node.classList.toggle("on", node.dataset.i === String(i));
}

const WHO = { user: "You", assistant: "Agent", model: "Agent", tool: "Tool" };

/** Each part of what the model read, in plain words: a title and why it is there. */
const PARTS = {
  system: ["Its standing instructions", "The same every time."],
  memories: ["What it remembered about you", "Found in memory because they match your message."],
  facts: ["Facts linked to you", "Pulled in through connections between memories."],
  summary: ["Summary of the earlier chat", "Older messages, shortened to save space."],
  earlier: ["Older messages that match", "Exact words from earlier in this chat that match your message."],
  recent: ["The conversation", "The latest messages, word for word."],
};
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const month = (date) => `${MONTHS[+date.slice(5, 7) - 1]} ${date.slice(0, 4)}`; // "2026-12" → "Dec 2026"
const day = (date) => `${MONTHS[+date.slice(5, 7) - 1]} ${+date.slice(8, 10)}`; // "2026-12-21" → "Dec 21"
const capital = (text) => text.charAt(0).toUpperCase() + text.slice(1);
/** The lines of a part, without the header line written for the model and without the "- " bullets. */
const linesOf = (part) => part.messages[0].content.split("\n").slice(1).map((line) => line.replace(/^- /, ""));

function words(message) {
  const text = typeof message.content === "string" ? message.content : String(message.content?.error ?? message.content?.result ?? "");
  const calls = (message.tool_calls ?? []).map((call) => `${call.name} ${JSON.stringify(call.args)}`);
  return [text, ...calls].filter(Boolean).join(" ");
}

/** "[semantic, 2026-12-21] User lives in Oslo." → the sentence, with "fact · Dec 21" beside it. */
function memoryRow(line, recalled) {
  const i = recalled.findIndex((memory) => line.endsWith(`] ${memory.content}`));
  const [, type, date, extra = "", text] = line.match(/^\[(\w+), ([\d-]+)(?:, ([^\]]*))?\] (.*)$/) ?? [null, "", "", "", line];
  const state = extra.startsWith("outdated:") ? "partly outdated" : extra ? "outdated" : "";
  const row = el("li", { className: recalled[i]?.outdated ? "placed outdated" : "placed" },
    el("span", { className: "text" }, text),
    el("span", { className: "meta" }, [TYPES[type], date && day(date), state].filter(Boolean).join(" · ")));
  if (i >= 0) row.dataset.i = i;
  return row;
}

/** "User LIVES_IN Oslo (2026-12 →)" → "Lives in Oslo", "since Dec 2026". A fact with an end date has changed. */
function factRow(line) {
  const match = line.match(/^(.+?) ([A-Z][A-Z0-9_]*) (.+) \((\d{4}-\d{2}) →(?: (\d{4}-\d{2}|ended))?\)$/);
  if (!match) return el("li", {}, el("span", { className: "text" }, line));
  const [, src, relation, dst, from, to] = match;
  const verb = relation.toLowerCase().replaceAll("_", " ");
  const phrase = (src === "User" ? "" : `${src} `) + (relation.includes("_") ? verb : `${verb}:`); // "lives in", "name:"
  const span = !to ? `since ${month(from)}` : to === "ended" ? "ended" : `${month(from)} – ${month(to)}`;
  return el("li", { className: to ? "outdated" : "" },
    el("span", { className: "text" }, `${capital(phrase)} `, el("b", {}, dst)),
    el("span", { className: "meta" }, span));
}

function bubble(message, isNew) {
  const side = message.role === "user" ? "you" : "them";
  return el("div", { className: `msg ${side}${isNew === false ? " old" : ""}` },
    el("div", { className: "who" }, WHO[message.role] ?? message.role, isNew && el("span", { className: "tag-new" }, "new")),
    el("p", { className: "fold" }, words(message)));
}


/** The text that was sent, in plain words: what each part is, and its contents without the model's formatting. */
function sheetView(turn, isNew) {
  const sheet = el("div", { className: "sheet" });
  if (!turn || turn.restored) {
    sheet.classList.add("blank");
    sheet.append(el("p", { className: "note" }, turn ? RESTORED : "The page is blank until you send something."));
    return sheet;
  }
  if (!turn.sheet) {
    sheet.classList.add("blank");
    sheet.append(el("p", {}, el("b", {}, "You "), turn.text));
    return turn.error ? [sheet, el("p", { className: "error" }, turn.error)] : sheet;
  }
  const size = turn.sheet.reduce((sum, part) => sum + part.tokens, 0);
  const recalled = find(turn, "recall")?.data ?? [];
  if (isNew) sheet.classList.add("arriving");
  for (const part of turn.sheet) {
    const [title, why] = PARTS[part.tier] ?? [TIERS[part.tier] ?? part.tier, ""];
    const box = el("section", { className: `part t-${part.tier}` },
      el("header", {}, el("h3", {}, title), el("span", { className: "size" }, plural(part.tokens, "token"))),
      why && el("p", { className: "why" }, why));
    if (part.tier === "memories") box.append(el("ul", {}, linesOf(part).map((line) => memoryRow(line, recalled))));
    else if (part.tier === "facts") box.append(el("ul", {}, linesOf(part).map(factRow)));
    else if (part.tier === "earlier") box.append(...linesOf(part).map((line) => el("p", { className: "fold quote" }, line)));
    else if (part.tier === "summary") box.append(el("p", { className: "fold" }, linesOf(part).join("\n")));
    else if (part.tier === "recent") {
      // messages that weren't in the previous message's context are new
      const earlier = turns[selected - 1]?.sheet?.find((other) => other.tier === "recent")?.messages ?? [];
      const last = JSON.stringify(earlier.at(-1));
      const start = part.messages.findIndex((message) => JSON.stringify(message) === last) + 1;
      box.append(el("div", { className: "talk" }, part.messages.map((message, i) => bubble(message, start ? i >= start : null))));
    } else box.append(el("p", { className: "fold" }, part.messages[0].content));
    sheet.append(box);
  }
  const bar = el("div", { className: "bar", role: "img", ariaLabel: turn.sheet.map((p) => `${TIERS[p.tier]} ${p.tokens}`).join(", ") },
    turn.sheet.map((part) => el("i", { className: `t-${part.tier}`, style: `flex: ${part.tokens}` })));
  const legend = el("ul", { className: "legend" }, turn.sheet.map((part) => el("li", { className: `t-${part.tier}` }, `${TIERS[part.tier]} ${part.tokens.toLocaleString("en")}`)));
  const before = turns[selected - 1] && find(turns[selected - 1], "context")?.data;
  const change = before ? size - total(before) : 0;
  const compact = find(turn, "compact");
  const grew = !before ? "" : change < 0 ? `${(-change).toLocaleString("en")} fewer than the message before. ` : `${change.toLocaleString("en")} more than the message before. `;
  return [
    el("p", { className: "lead" }, "To answer, the model read ", el("b", {}, plural(size, "token")), ` in ${plural(turn.sheet.length, "part")}:`),
    bar,
    legend,
    sheet,
    note(`${grew}Older messages are summarized above ${turn.budget.toLocaleString("en")} tokens; a long message or file may use up to ${turn.max.toLocaleString("en")}.`),
    compact && !compact.error && note(`${plural(compact.data.dropped_messages, "older message")} were folded into the summary to save space.`),
  ].filter(Boolean);
}

/** Offers "Show all" on parts where some text is cut short. */
function foldParts() {
  for (const box of document.querySelectorAll(".part:not(.open)")) {
    const hidden = [...box.querySelectorAll(".fold")].some((p) => p.scrollHeight > p.clientHeight + 2);
    let button = box.querySelector("header button");
    if (hidden && !button) {
      button = el("button", { type: "button" }, "Show all");
      button.onclick = () => {
        const open = box.classList.toggle("open");
        button.textContent = open ? "Show less" : "Show all";
        drawLinks(false);
      };
      box.querySelector("header").insertBefore(button, box.querySelector("header .size"));
    } else if (!hidden) button?.remove();
  }
}

let arrivingUntil = 0; // resizing redraws the links, which must not cut their entrance short

function drawLinks(isNew) {
  if (isNew) arrivingUntil = performance.now() + 1500;
  if (!$("stage").querySelector(".memory:hover, .memory:focus-within")) point(null);
  foldParts();
  const origin = $("stage").getBoundingClientRect();
  const svg = $("links");
  const top = Math.max(0.0001, ...(find(turns[selected], "recall")?.data ?? []).map((memory) => memory.score));
  svg.replaceChildren();
  svg.classList.toggle("arriving", performance.now() < arrivingUntil);
  for (const from of document.querySelectorAll(".memory")) {
    const to = document.querySelector(`.placed[data-i="${from.dataset.i}"]`);
    if (!to) continue;
    const a = from.querySelector("summary").getBoundingClientRect();
    const b = to.getBoundingClientRect();
    const sheet = to.closest(".sheet").getBoundingClientRect();
    if (sheet.left < a.right) return; // stacked on narrow screens
    const [x1, y1, x2, y2] = [a.right + 6 - origin.left, a.top + 13 - origin.top, sheet.left - origin.left, b.top + b.height / 2 - origin.top];
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    const middle = (x1 + x2) / 2;
    path.setAttribute("d", `M${x1} ${y1}C${middle} ${y1} ${middle} ${y2} ${x2} ${y2}`);
    path.setAttribute("pathLength", 1);
    path.style.strokeWidth = 1.5 + (6.5 * find(turns[selected], "recall").data[from.dataset.i].score) / top;
    path.style.setProperty("--i", from.dataset.i);
    path.dataset.i = from.dataset.i;
    if (from.classList.contains("outdated")) path.classList.add("outdated");
    svg.append(path);
  }
}

function savedView(turn, span) {
  if (turn?.restored) return note(RESTORED);
  if (!turn) return note("Lasting facts are pulled out of your message and stored. Nothing is ever deleted: a changed fact is marked outdated.");
  if (!span) return turn.running ? dots() : note("Nothing was saved.");
  if (span.error) return failed(span, "Saving failed, so nothing from this message was stored.");
  const { saved, dropped } = span.data;
  const rows = saved.map((memory, i) => {
    const row = el(
      "li",
      {},
      typeLabel(memory.type),
      el(
        "div",
        {},
        el("p", { className: "fact" }, memory.content),
        memory.triples.map((t) =>
          el(
            "p",
            { className: "link" },
            `${t.src} ${t.relation.toLowerCase().replaceAll("_", " ")} `,
            t.replaced.length > 0 && [el("s", { title: "Now marked outdated" }, t.replaced.join(", ")), " → "],
            el("b", {}, t.dst),
          ),
        ),
      ),
    );
    row.style.setProperty("--i", i);
    return row;
  });
  return [
    saved.length ? el("ul", { className: `rows saved ${arriving()}` }, rows) : note("No lasting facts in this message, so nothing was saved."),
    dropped.length > 0 && note(`Rejected by the checks: ${dropped.join("; ")}`),
  ].filter(Boolean);
}

/** "User lives in": every value it ever had, outdated ones first. */
function allView(fresh) {
  if (!memories.length) return note("Nothing yet. Facts you share are listed here and kept between conversations.");
  const facts = new Map();
  for (const memory of [...memories].reverse()) {
    for (const edge of memory.edges) {
      const key = `${edge.src} ${edge.relation.toLowerCase().replaceAll("_", " ")}`;
      const values = facts.get(key) ?? facts.set(key, new Map()).get(key);
      const known = values.get(edge.dst) ?? { outdated: true, isNew: false };
      values.set(edge.dst, { outdated: known.outdated && !!edge.outdated, isNew: known.isNew || fresh.includes(memory.id) });
    }
  }
  const rows = [...facts].map(([name, values]) => {
    const sorted = [...values].sort(([, a], [, b]) => b.outdated - a.outdated);
    return el(
      "div",
      {},
      el("dt", {}, name),
      el("dd", {}, sorted.map(([value, { outdated, isNew }]) => el(outdated ? "s" : "span", { className: isNew ? "value new" : "value" }, value))),
    );
  });
  const loose = memories.filter((memory) => !memory.edges.length).reverse();
  const others = loose.map((memory) =>
    el("div", {}, el("dt", {}, TYPES[memory.type]), el("dd", {}, el("span", { className: fresh.includes(memory.id) ? "value new" : "value" }, memory.content))),
  );
  const sentences = memories.map((memory) =>
    el(
      "li",
      { className: memory.outdated ? "outdated" : "" },
      el(
        "div",
        { className: "line" },
        el("span", {}, el("span", { className: "text" }, memory.content), outdatedBadge(memory)),
        el("span", { className: "count" }, typeLabel(memory.type), ` recalled ${memory.hits}×`),
      ),
    ),
  );
  return [
    el("dl", { className: "facts" }, rows, others),
    note("Crossed out means it was true before. Nothing is deleted."),
    el("details", { className: "sentences" }, el("summary", {}, `Show all ${plural(memories.length, "stored memory", "stored memories")}`), el("ul", { className: "rows" }, sentences)),
  ];
}

$("form").onsubmit = (event) => {
  event.preventDefault();
  const text = $("text").value.trim();
  if (text && !$("send").disabled) send(text);
};
$("text").onkeydown = (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("form").requestSubmit();
  }
};
$("slider").oninput = () => choose($("slider").valueAsNumber - 1);
$("previous").onclick = () => choose(selected - 1);
$("next").onclick = () => choose(selected + 1);
$("new").onclick = () => {
  session = null;
  turns = [];
  selected = -1;
  save();
  render();
  $("text").focus();
};

const chatKey = () => (account ? `user-${account.id}` : "demo");

// --- config: keys, login, demo ---
function showAccount() {
  $("who").textContent = account ? account.email : "Demo · memory kept up to 24 hours";
  $("who").classList.toggle("signed-in", !!account);
  $("account-status").replaceChildren(
    ...(account
      ? ["Logged in as ", el("strong", {}, account.email), ". Your memory is kept on the server, apart from everyone else's."]
      : [
          el("strong", {}, "Demo. "),
          "Memory is kept for up to 24 hours. It can reset sooner if the server restarts or you clear this browser's data.",
          auth ? " Log in to keep it." : " Login isn't set up on this server.",
        ]),
  );
  if (siteKeys) {
    $("keys-hint").textContent = "Optional. Without them, messages use this site's keys and may have a daily limit. "
      + "Yours stay in this browser and are sent with each message. The server never saves them.";
  }
  $("login").hidden = !auth || !!account;
  $("log-out-row").hidden = !account;
}

function configProblem(text) {
  $("config-problem").textContent = text;
}

/** Login and sign-up messages, shown next to the login fields. A note isn't an error, so it isn't red. */
function accountProblem(text, isNote = false) {
  $("account-problem").textContent = text;
  $("account-problem").classList.toggle("note-only", isNote);
}

/** Disables the button while Supabase answers, so a slow network can't send the form twice. */
async function busy(button, label, work) {
  const idle = button.textContent;
  button.disabled = true;
  button.textContent = label;
  configProblem("");
  accountProblem("");
  try {
    await work();
  } finally {
    button.disabled = false;
    button.textContent = idle;
  }
}

const credentials = () => ({ email: $("email").value.trim(), password: $("password").value });

$("open-config").onclick = () => $("config").showModal();
for (const button of document.querySelectorAll("#config .close")) button.onclick = () => $("config").close();
$("nvidia-key").value = localStorage.getItem("nvidia-key") ?? "";
$("gemini-key").value = localStorage.getItem("gemini-key") ?? "";
$("save-keys").onclick = () => {
  if (missingKeys()) return;
  for (const name of ["nvidia-key", "gemini-key"]) localStorage.setItem(name, $(name).value.trim());
  configProblem("");
  $("save-keys").textContent = "Saved";
  setTimeout(() => ($("save-keys").textContent = "Save keys"), 1500);
};
$("log-in").onclick = () =>
  busy($("log-in"), "Logging in…", async () => {
    const { error } = await auth.auth.signInWithPassword(credentials());
    if (error) return accountProblem(error.message);
    location.reload(); // simplest way to load this account's chat and memory
  });
$("sign-up").onclick = () =>
  busy($("sign-up"), "Creating…", async () => {
    const { data, error } = await auth.auth.signUp({ ...credentials(), options: { emailRedirectTo: location.origin } });
    if (error) return accountProblem(error.message);
    if (data.session) return location.reload();
    // Supabase answers an existing address like a new one, but with no identities
    if (data.user?.identities?.length === 0) return accountProblem("That email already has an account. Log in instead.");
    accountProblem(`We sent a confirmation link to ${credentials().email}. Click it once, then come back and log in.`, true);
  });
/** Points at the empty key fields. Both may stay empty when the server has its own keys; one alone never works. */
function missingKeys() {
  const ids = ["nvidia-key", "gemini-key"];
  let missing = ids.filter((id) => !$(id).value.trim());
  if (siteKeys && missing.length === ids.length) missing = [];
  for (const id of ids) $(id).ariaInvalid = String(missing.includes(id));
  if (missing.length) {
    configProblem(`Add your ${missing.map((id) => (id === "nvidia-key" ? "NVIDIA" : "Gemini")).join(" and ")} API key${missing.length > 1 ? "s" : ""} to continue.`);
    $(missing[0]).scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    $(missing[0]).focus({ preventScroll: true });
  }
  return missing.length > 0;
}
$("demo").onclick = () => {
  if (missingKeys()) return;
  $("save-keys").click();
  $("config").close();
};
for (const id of ["nvidia-key", "gemini-key"]) $(id).addEventListener("input", () => ($(id).ariaInvalid = "false"));
$("log-out").onclick = async () => {
  await auth.auth.signOut();
  location.reload();
};
for (const id of ["email", "password"]) {
  $(id).onkeydown = (event) => {
    if (event.key === "Enter") $("log-in").click(); // a handler that returns false would cancel every other key
  };
}
for (const id of ["nvidia-key", "gemini-key"]) {
  $(id).onkeydown = (event) => {
    if (event.key === "Enter") $("save-keys").click(); // a handler that returns false would cancel every other key
  };
}

/** Shows a key as plain text, or masks it again. */
function reveal(id, visible) {
  $(id).type = visible ? "text" : "password";
  document.querySelector(`.reveal[data-for="${id}"]`).ariaPressed = String(visible);
}
for (const button of document.querySelectorAll(".reveal")) {
  button.onclick = () => reveal(button.dataset.for, $(button.dataset.for).type === "password");
}
// masked again whenever the dialog closes, so keys aren't left on screen
$("config").addEventListener("close", () => ["nvidia-key", "gemini-key"].forEach((id) => reveal(id, false)));

/** After an email link, Supabase puts the outcome in the address after "#". Reads an error in plain words and
 * cleans the address, so it isn't shown or reused. Must run before the Supabase client reads the address. */
function emailLinkProblem() {
  const hash = new URLSearchParams(location.hash.slice(1));
  if (!hash.has("error") && !hash.has("error_code")) return "";
  history.replaceState(null, "", location.pathname + location.search);
  if (hash.get("error_code") === "otp_expired") {
    return "That email link has expired or was already used. Some email apps open links to check them, which uses them up, "
      + "so your account may already be confirmed: try logging in. If that fails, create the account again for a new link.";
  }
  return `The email link didn't work: ${hash.get("error_description") ?? hash.get("error")}.`;
}

/** Loads Supabase only if the server has it set up. */
async function setUpLogin() {
  const config = await (await fetch("/config")).json();
  siteKeys = config.site_keys;
  if (!config.supabase_url || !config.supabase_key) return;
  // shortcut: loaded from a CDN without an integrity hash, self-host the file if the CDN can't be trusted with keys
  await new Promise((resolve, reject) => {
    const script = el("script", { src: "https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2/dist/umd/supabase.js" });
    script.onload = resolve;
    script.onerror = () => reject(new Error("Couldn't load the login library. Demo mode only for now."));
    document.head.append(script);
  });
  auth = window.supabase.createClient(config.supabase_url, config.supabase_key);
  account = (await auth.auth.getSession()).data.session?.user ?? null;
  if (location.hash.includes("access_token")) history.replaceState(null, "", location.pathname + location.search); // a confirm link that worked
}

new ResizeObserver(() => drawLinks(false)).observe($("stage"));
render();
const linkProblem = emailLinkProblem();
await setUpLogin().catch((error) => configProblem(error.message));
showAccount();
render(); // the start screen mentions the site's keys
accountProblem(linkProblem);
if (linkProblem || (!siteKeys && !(localStorage.getItem("nvidia-key") && localStorage.getItem("gemini-key")))) $("config").showModal();
/** This browser never had a chat for this account (another device, or site data cleared): shows the last one the
 * server keeps. Messages and answers only; each message's details stayed in the browser that sent it. */
async function fromAccount() {
  const last = account && (await api("/chat").catch(() => null));
  if (!last?.turns.length || turns.length) return;
  session = last.session;
  turns = last.turns.map((t) => ({ ...t, spans: [], error: null, running: false, restored: true, sheet: null, budget: 0, max: 0 }));
  selected = turns.length - 1;
  save();
  render();
  $("log").scrollTop = $("log").scrollHeight;
}

saved().then(async (chat) => {
  if (!chat) return fromAccount(); // an empty chat saved here means "New conversation": keep it empty
  if (!chat.turns.length || turns.length) return;
  // the server may have lost this chat while the page was closed; if we can't tell, keep it
  const { exists } = chat.session ? await api(`/session?session=${chat.session}`).catch(() => ({ exists: true })) : { exists: true };
  if (!exists) {
    clearChat();
    return problem("This chat was no longer on the server (a demo resets when the server restarts, or after 24 hours), so it was cleared.", true);
  }
  if (turns.length) return; // a message was sent while we asked
  ({ session, turns } = chat);
  selected = turns.length - 1;
  render();
  $("log").scrollTop = $("log").scrollHeight;
  if (turns.at(-1).running) follow(turns.at(-1));
});
api("/memories").then(
  (all) => {
    memories = all;
    render();
  },
  (error) => problem(error.message),
);
