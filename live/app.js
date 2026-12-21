"use strict";

const TIERS = {
  system: "Instructions",
  memories: "Memories",
  facts: "Connected facts",
  summary: "Summary of older messages",
  earlier: "Matching earlier messages",
  recent: "Recent messages",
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
    throw new Error("The server isn't answering. Check that python -m live.server is still running.");
  }
  const body = await response.json();
  if (!response.ok) throw new Error(body.error, { cause: response.status });
  return body;
}

async function send(text) {
  $("problem").textContent = "";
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
    $("problem").textContent = error.message;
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
    $("problem").textContent = restarted ? "The server was restarted before this message was finished. Send it again." : error.message;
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
  draw("log", [turns.map((t) => [t.text, t.answer, t.error, t.running]), selected], chat);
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
        const size = tiers ? total(tiers).toLocaleString("en") : "…";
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

function said(message) {
  const text = typeof message.content === "string" ? message.content : String(message.content?.error ?? message.content?.result ?? "");
  const calls = (message.tool_calls ?? []).map((call) => `${call.name} ${JSON.stringify(call.args)}`);
  return el("p", {}, el("b", {}, `${WHO[message.role] ?? message.role} `), [text, ...calls].filter(Boolean).join(" "));
}

/** The text that was sent, in order. Long messages are folded; the small pages above show true proportions. */
function sheetView(turn, isNew) {
  const sheet = el("div", { className: "sheet" });
  if (!turn) {
    sheet.classList.add("blank");
    sheet.append(el("p", { className: "note" }, "The page is blank until you send something."));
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
    const box = el("div", { className: `part ${part.tier}` });
    const body = el("div", { className: "body" });
    if (part.tier === "memories") {
      const [head, ...lines] = part.messages[0].content.split("\n");
      body.append(el("p", {}, head));
      for (const line of lines) {
        const i = recalled.findIndex((memory) => line.endsWith(`] ${memory.content}`));
        const row = el("p", { className: recalled[i]?.outdated ? "placed outdated" : "placed" }, el("span", { className: "text" }, line));
        if (i >= 0) row.dataset.i = i;
        body.append(row);
      }
    } else if (part.tier === "facts") {
      const [head, ...lines] = part.messages[0].content.split("\n");
      body.append(el("p", {}, head));
      // a fact with an end date has changed since: shown like an outdated memory
      for (const line of lines) body.append(el("p", { className: / → (\d{4}-\d{2}|ended)\)$/.test(line) ? "outdated" : "" }, el("span", { className: "text" }, line)));
    } else if (part.tier === "recent") {
      const earlier = turns[selected - 1]?.sheet?.find((other) => other.tier === "recent")?.messages ?? [];
      const last = JSON.stringify(earlier.at(-1));
      const start = part.messages.findIndex((message) => JSON.stringify(message) === last) + 1;
      part.messages.forEach((message, i) => {
        if (start && i === start) body.append(el("p", { className: "since" }, el("span", {}, `New since message ${selected}`)));
        body.append(said(message));
      });
    }
    else body.append(el("p", {}, part.messages[0].content));
    const label = el("div", { className: "label" }, el("b", {}, TIERS[part.tier]), el("span", {}, part.tokens.toLocaleString("en")));
    box.append(label, body);
    sheet.append(box);
  }
  const before = turns[selected - 1] && find(turns[selected - 1], "context")?.data;
  const change = before ? size - total(before) : 0;
  const compact = find(turn, "compact");
  const grew = !before ? "" : change < 0 ? ` ${(-change).toLocaleString("en")} fewer than the message before.` : ` ${change.toLocaleString("en")} more than the message before.`;
  return [
    sheet,
    note(`${size.toLocaleString("en")} tokens.${grew} Older messages are summarized above ${turn.budget.toLocaleString("en")}; a long message or file may use up to ${turn.max.toLocaleString("en")}.`),
    compact && !compact.error && note(`${plural(compact.data.dropped_messages, "older message")} were folded into the summary to save space.`),
  ].filter(Boolean);
}

/** Offers "Show all" on parts where some text is folded away. */
function foldParts() {
  for (const box of document.querySelectorAll(".part:not(.open)")) {
    const hidden = [...box.querySelectorAll(".body > p")].some((p) => p.scrollHeight > p.clientHeight + 2);
    let button = box.querySelector("button");
    if (hidden && !button) {
      button = el("button", { type: "button" }, "Show all");
      button.onclick = () => {
        const open = box.classList.toggle("open");
        button.textContent = open ? "Show less" : "Show all";
        drawLinks(false);
      };
      box.querySelector(".label").insertBefore(button, box.querySelector(".label span"));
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
  $("login").hidden = !auth || !!account;
  $("log-out-row").hidden = !account;
}

function configProblem(text) {
  $("config-problem").textContent = text;
}

/** Disables the button while Supabase answers, so a slow network can't send the form twice. */
async function busy(button, label, work) {
  const idle = button.textContent;
  button.disabled = true;
  button.textContent = label;
  configProblem("");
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
  for (const name of ["nvidia-key", "gemini-key"]) localStorage.setItem(name, $(name).value.trim());
  configProblem("");
  $("save-keys").textContent = "Saved";
  setTimeout(() => ($("save-keys").textContent = "Save keys"), 1500);
};
$("log-in").onclick = () =>
  busy($("log-in"), "Logging in…", async () => {
    const { error } = await auth.auth.signInWithPassword(credentials());
    if (error) return configProblem(error.message);
    location.reload(); // simplest way to load this account's chat and memory
  });
$("sign-up").onclick = () =>
  busy($("sign-up"), "Creating…", async () => {
    const { data, error } = await auth.auth.signUp({ ...credentials(), options: { emailRedirectTo: location.origin } });
    if (error) return configProblem(error.message);
    if (data.session) return location.reload();
    configProblem("Check your email to confirm the account, then log in.");
  });
/** Demo needs both keys: it saves them and goes to the chat, or points at the empty ones and stays here. */
$("demo").onclick = () => {
  const ids = ["nvidia-key", "gemini-key"];
  const missing = ids.filter((id) => !$(id).value.trim());
  for (const id of ids) $(id).ariaInvalid = String(missing.includes(id));
  if (missing.length) {
    configProblem(`Add your ${missing.map((id) => (id === "nvidia-key" ? "NVIDIA" : "Gemini")).join(" and ")} API key${missing.length > 1 ? "s" : ""} to continue.`);
    $(missing[0]).scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    return $(missing[0]).focus({ preventScroll: true });
  }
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

/** Loads Supabase only if the server has it set up. */
async function setUpLogin() {
  const config = await (await fetch("/config")).json();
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
}

new ResizeObserver(() => drawLinks(false)).observe($("stage"));
render();
await setUpLogin().catch((error) => configProblem(error.message));
showAccount();
if (!localStorage.getItem("nvidia-key") || !localStorage.getItem("gemini-key")) $("config").showModal();
saved().then((chat) => {
  if (!chat?.turns.length || turns.length) return;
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
  (error) => ($("problem").textContent = error.message),
);
