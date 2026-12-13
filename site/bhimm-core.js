// BHIMM in the browser: the same prompt, output parsing and deterministic verifier as the Python runtime
// (reverify/format.py, reverify/verifier.py, reverify/engine.py). Pure functions, no DOM: tested against the Python
// code by tests/test_site_core.py. Change both sides together.

export const LABELS = ["FOUNDER_OF", "EXECUTIVE_OF", "EMPLOYEE_OF", "OWNS", "PARENT_ORG_OF", "ACQUIRED",
  "INVESTED_IN", "PARTNERED_WITH", "DEVELOPER_OF", "MANUFACTURER_OF", "CREATOR_OF", "MEMBER_OF", "PART_OF",
  "HEADQUARTERED_IN", "EDUCATED_AT"];
const SYMMETRIC = new Set(["PARTNERED_WITH"]);

export const SYSTEM_PROMPT =
  "You are RE-Verify. Extract only relations that the text explicitly states, using the allowed " +
  "relation labels in their canonical direction. Cite evidence as sentence numbers. Do not output " +
  "speculative, planned, rumored, negated or merely implied relations. If none, return an empty list. " +
  "Output JSON only.\nLabels: " + LABELS.join(", ");

// ------------------------------------------------------------------ prompt (reverify/format.py, engine.chatml)
const ABBREV = new Set(["mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "inc", "ltd", "co", "corp", "no", "vs",
  "u.s", "u.k", "e.g", "i.e", "etc", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov",
  "dec"]);

const pyStrip = (s) => s.replace(/^\s+|\s+$/g, "");

export function splitSentences(text) {
  const out = [];
  for (let para of pyStrip(text).split(/\n\s*\n|\n/)) {
    para = pyStrip(para);
    let start = 0;
    const re = /[.!?]["')\]]?\s+(?=["'(\[]?[A-Z0-9])/g;
    let m;
    while ((m = re.exec(para)) !== null) {
      const prev = para.slice(start, m.index).split(/\s+/).filter(Boolean);
      const last = prev.length ? prev[prev.length - 1].toLowerCase().replace(/\.+$/, "") : "";
      if (ABBREV.has(last) || (last.length === 1 && /^\p{L}$/u.test(last))) continue;
      out.push(pyStrip(para.slice(start, m.index + m[0].length)));
      start = m.index + m[0].length;
    }
    if (pyStrip(para.slice(start))) out.push(pyStrip(para.slice(start)));
  }
  return out;
}

export const userPrompt = (sents) => "Text:\n" + sents.map((s, i) => `[${i}] ${s}`).join("\n");

export const chatml = (sents) =>
  `<|im_start|>system\n${SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n${userPrompt(sents)}<|im_end|>\n` +
  "<|im_start|>assistant\n<think>\n\n</think>\n\n";

// ------------------------------------------------------------------ output parsing (format.parse_output)
function clean(r) {
  if (r === null || typeof r !== "object" || Array.isArray(r)) return null;
  const out = {};
  for (const k of ["s", "r", "o"]) {
    let v = r[k];
    if (typeof v === "number") v = String(v);
    if (typeof v !== "string" || !pyStrip(v)) return null;
    out[k] = pyStrip(v);
  }
  let ev = r.ev ?? [];
  if (typeof ev === "number" || typeof ev === "string") ev = [ev];
  if (!Array.isArray(ev)) ev = [];
  const ids = [];
  for (const x of ev) {
    if (typeof x === "boolean") continue;
    if (typeof x === "number" && Number.isInteger(x)) ids.push(x);
    else if (typeof x === "string") for (const t of x.match(/\d+/g) || []) ids.push(parseInt(t, 10));
  }
  out.ev = ids;
  return out;
}

export function parseOutput(text) {
  text = pyStrip(text);
  const start = text.indexOf("{");
  if (start >= 0) {
    let depth = 0;
    for (let i = start; i < text.length; i++) {
      if (text[i] === "{") depth++;
      else if (text[i] === "}" && --depth === 0) {
        let obj;
        try { obj = JSON.parse(text.slice(start, i + 1)); } catch { break; }
        const rels = obj && typeof obj === "object" && !Array.isArray(obj) ? (obj.relations ?? []) : [];
        if (!Array.isArray(rels)) return [[], false];
        return [rels.map(clean).filter(Boolean), true];
      }
    }
  }
  const rels = [];
  for (const m of text.matchAll(/\{[^{}]*\}/g)) {
    try { const c = clean(JSON.parse(m[0])); if (c) rels.push(c); } catch { /* skip */ }
  }
  return [rels, false];
}

// ------------------------------------------------------------------ verifier (reverify/verifier.py)
const HEDGE_CUES = new RegExp(
  "\\b(plans? to|planned|considering|consider(s|ed)? (buying|acquiring|purchasing)|might|could|" +
  "rumou?red|reportedly|in talks|talks (to|with|about)|proposed|bid for|offer(ed)? to|" +
  "expected to|would|intends? to|seeking to|denied|not|never|no longer|failed to|collapsed|" +
  "called off|abandoned|rejected)\\b", "i");
const hedged = (s) => HEDGE_CUES.test(s) || /\bmay\b/.test(s);

const PRONOUNS = new Set(["we", "us", "our", "i", "me", "he", "him", "his", "she", "her", "it", "its", "they", "them",
  "their", "company", "firm", "group", "corporation", "registrant", "this company", "our company"]);

export function norm(s) {
  s = s.toLowerCase().replace(/’/g, "'");
  s = s.replace(/[^\p{L}\p{N}_\s']/gu, " ");
  s = pyStrip(s.replace(/\s+/g, " "));
  return s.replace(/^the /, "");
}
const contains = (hay, needle) => Boolean(needle) && ` ${hay} `.includes(` ${needle} `);
const pyLess = (a, b) => { // Python str comparison: by code point
  const A = Array.from(a), B = Array.from(b);
  for (let i = 0; i < Math.min(A.length, B.length); i++) {
    if (A[i] !== B[i]) return A[i].codePointAt(0) < B[i].codePointAt(0);
  }
  return A.length < B.length;
};

export function verify(rels, sents, { hedgeFilter = false, repairEvidence = true } = {}) {
  const textN = norm(sents.join(" "));
  const sentsN = sents.map(norm);
  const kept = [], dropped = [], seen = new Set();
  for (const r of rels) {
    let s = pyStrip(String(r.s ?? "")), rel = pyStrip(String(r.r ?? "")), o = pyStrip(String(r.o ?? ""));
    const drop = (why) => dropped.push([r, why]);
    if (!LABELS.includes(rel)) { drop("invalid_relation"); continue; }
    if (!s || !o) { drop("missing_field"); continue; }
    if (norm(s) === norm(o)) { drop("self_relation"); continue; }
    if (PRONOUNS.has(norm(s)) || PRONOUNS.has(norm(o))) { drop("pronoun_argument"); continue; }
    if (!contains(textN, norm(s)) || !contains(textN, norm(o))) { drop("entity_not_in_text"); continue; }
    let ev = Array.isArray(r.ev) ? r.ev.filter((i) => Number.isInteger(i) && i >= 0 && i < sents.length) : [];
    if (ev.length && !ev.some((i) => contains(sentsN[i], norm(s)) || contains(sentsN[i], norm(o)))) ev = [];
    if (!ev.length && repairEvidence) {
      ev = sentsN.map((sn, i) => (contains(sn, norm(s)) && contains(sn, norm(o)) ? i : -1)).filter((i) => i >= 0);
    }
    if (!ev.length) { drop("no_valid_evidence"); continue; }
    if (hedgeFilter && ev.every((i) => hedged(sents[i]))) { drop("hedged_evidence"); continue; }
    if (SYMMETRIC.has(rel) && pyLess(norm(o), norm(s))) [s, o] = [o, s];
    const key = JSON.stringify([norm(s), rel, norm(o)]);
    if (seen.has(key)) { drop("duplicate"); continue; }
    seen.add(key);
    kept.push({ s, r: rel, o, ev: [...new Set(ev)].sort((a, b) => a - b) });
  }
  return { kept, dropped };
}

export function toPublic(rels, sents) {
  const out = rels.map((r) => {
    const ev = (r.ev || []).filter((i) => Number.isInteger(i) && i >= 0 && i < sents.length);
    return { subject: r.s, relation: r.r, object: r.o, evidence: ev.map((i) => sents[i]).join(" "),
      evidence_sentence_ids: ev, status: r.status || "VERIFIED" };
  });
  return { relations: out, abstain: out.length === 0 };
}

// ------------------------------------------------------------------ sentence windows (engine.spans, `auto` mode)
// The browser runtime has no tokenizer call, so "fits the context" uses a conservative estimate of 3 characters
// per token (English BPE averages about 4). Documents that fit and finish give the plain-mode answer.
export const estTokens = (text) => Math.ceil(text.length / 3);

export function spans(n, fits, window = 8, overlap = 2) {
  overlap = Math.min(overlap, window - 1);
  const out = [];
  let st = 0;
  while (st < n) {
    let size = Math.min(window, n - st);
    while (size > 1 && !fits(st, st + size)) size--;
    out.push([st, st + size]);
    if (st + size >= n) break;
    st += Math.max(1, size - overlap);
  }
  return out;
}

export function mergeWindow(merged, seen, rels, st, en) {
  for (const r of rels) {
    const ev = (r.ev || []).filter((i) => Number.isInteger(i) && i >= 0 && i < en - st).map((i) => st + i);
    const key = JSON.stringify([norm(r.s), r.r, norm(r.o)]);
    if (seen.has(key)) continue;
    seen.add(key);
    merged.push({ ...r, ev });
  }
}
