# ChartVision AI — Code Review, Efficiency Audit & Implementation Plan

**Reviewed:** 2026-07-26
**Project:** ChartVision AI — AI technical-chart vision analyzer, breakout pattern scanner, and risk-managed trade-setup engine.
**Source:** `trading-analyzer-&-ai-chart-scanner.zip` (from `ferre2050/chartvision-ai`)
**Stack:** React 19 + TypeScript + Vite 6 + Tailwind v4 · Express `server.ts` proxying Google Gemini (`@google/genai`) · ~9,955 LOC across 24 source files. Originally scaffolded in Google AI Studio (Cloud Run target).

---

## 1. Executive summary

ChartVision AI is a genuinely polished single-page app: upload/paste a chart screenshot, Gemini Vision extracts ticker + timeframe and returns a structured multi-strategy analysis (pattern, signal, confidence, entry/SL/TP targets, R:R, action plan), rendered as an annotated image with a position calculator and an AI chat assistant. The UI is sophisticated and the API design is clean (structured JSON schema output, retry/fallback wrapper). The API key is correctly kept server-side.

But there are **release-blocking issues** that likely break it in production today, a meaningful amount of **dead code (~15%)**, **no persistence / tests / error handling**, and several **efficiency wins** worth low effort. The two things most likely to make it "not work" right now: **invalid Gemini model IDs** and a **hardcoded port** that breaks the Cloud Run deployment.

**Severity tally:** 2 Blocker · 4 High · 7 Medium · several Low/quality.

---

## 2. Blocker issues (app likely broken in prod)

### B1 — Gemini model IDs appear invalid → every AI call fails
`server.ts` calls these models:
```
primary:   gemini-3.1-flash-lite
fallbacks: gemini-3.6-flash, gemini-3.1-pro-preview
```
These are not valid Google GenAI model identifiers (real ones follow `gemini-2.5-flash`, `gemini-2.0-flash`, `gemini-1.5-pro`, etc.). An invalid model returns `400 INVALID_ARGUMENT` — and critically, `generateContentWithRetry` treats non-`429/503` errors as *non-transient* and **rethrows immediately without trying the fallback models** (server.ts:70-73). So a wrong primary ID means **100% failure on every endpoint** with no fallback. **Verify the exact IDs against the live Google GenAI model list and pin known-good values** (e.g. a current `gemini-*-flash` for vision + a `-pro` for deep analysis).

### B2 — Server ignores `$PORT` (breaks Cloud Run / most PaaS)
`const PORT = 3000;` (server.ts:8) is hardcoded; Cloud Run (this app's stated target) injects the required listen port via `process.env.PORT` (usually 8080) and fails the container health check if the app listens elsewhere.
**Fix:** `const PORT = Number(process.env.PORT) || 3000;`

---

## 3. High-severity issues

### H1 — No auth or rate limiting → cost-DoS on a paid API
Every `/api/*` route is public and calls Gemini Vision with up to a **25 MB** body. Anyone who finds the deployed URL can run unlimited vision/chat/search calls and burn your quota and money. There is no auth, no per-IP throttle, no abuse guard.
**Fix:** Add a lightweight auth gate (shared token / session) and per-IP rate limiting (`express-rate-limit`), plus a server-side max image-byte guard.

### H2 — Fabricated fallback data presented as real analysis (trust hazard)
When the AI response is missing fields, `handleAnalyzeChart` fills in **hardcoded plausible numbers** — `entryTarget: 101, stopLoss: 97, takeProfit1: 105 …`, R:R `1 : 2.5`, and canned "key observations" (ImageScanner.tsx:556-580). For a *trading* tool, silently rendering invented entry/stop/target prices as if they were AI-derived is dangerous and erodes trust. Same pattern server-side where errors are swallowed into 500s.
**Fix:** Treat missing/invalid AI fields as an error state ("analysis incomplete — retry"), never as fake numbers. Validate the parsed JSON (e.g. with Zod) before rendering.

### H3 — Entire source code is publicly downloadable
`public/project_source.zip` (279 KB) is a **duplicate** of the root `project_source.zip` and is served as a static asset — so `https://<app>/project_source.zip` hands anyone your full source. Both copies are also committed into the repo, bloating it.
**Fix:** Delete both zips from the repo and from `public/`; add `*.zip` to `.gitignore`.

### H4 — ~15% dead code shipped in the bundle
- `CandlestickChart.tsx` (**897 LOC**) — imported nowhere.
- `BreakoutScanner.tsx` (**254 LOC**) — imported nowhere.
- `technicalIndicators.ts` (**369 LOC** of real RSI/MACD/Bollinger/pivot/trendline math) — used **only** by the dead `CandlestickChart`, so effectively dead too.

That's **~1,520 LOC (~15%)** of unused code. Ironically the app computes *no* indicators at runtime — all analysis is delegated to Gemini Vision — yet ships a full TA engine that nothing calls.
**Fix:** Delete the dead components, or wire the real indicator engine back in (see §6). Decide intentionally which.

---

## 4. Medium-severity issues

- **M1 — No persistence.** Saved analyses, active alerts, and chat history live only in React state (`App.tsx`), so a refresh wipes everything. Only the theme is persisted (localStorage). Persist analyses/alerts to localStorage or IndexedDB.
- **M2 — Wasted tokens: `imageOverlayAnnotations` are requested but never used.** The analyze schema *requires* the model to produce an `imageOverlayAnnotations` array, but the UI ignores it and recomputes overlay line positions locally via `getTargetOverlayPositions()`. You pay latency + tokens for output you discard. Drop it from the schema (or actually use it).
- **M3 — "Paste image URL" feature is broken.** Pasting an `https://….png` URL stores the URL string as `selectedImage`, then sends it to the server as `imageBase64`; the server passes it to Gemini as `inlineData.data`, which expects base64, not a URL → the model receives garbage. Either fetch+encode the URL server-side or remove the feature.
- **M4 — No request timeout / abort on Gemini calls.** A hung upstream call has no server-side deadline and the client cannot cancel an in-flight analysis. Add an `AbortController`/timeout server-side and a cancel button client-side.
- **M5 — No error boundary.** Zero React error boundaries; any render throw (e.g. malformed analysis) blanks the whole app. Add a top-level `<ErrorBoundary>`.
- **M6 — No streaming for chat.** `/api/chat` awaits the full response; a streamed response (SSE) would make the assistant feel far more responsive.
- **M7 — Confidence is heavily overridden client-side.** `parseAndNormalizeConfidence` clamps and rewrites the model's score to 50–98 based on strategy-bias agreement. Defensible, but it means the displayed "confidence" is partly synthetic; document it or simplify.

---

## 5. Low-severity / quality issues

- **Localization leak:** the drag-drop/paste zone is in **Swedish** ("Släpp din skärmdump här", "Klistra in skärmdump", "Dra & släpp…") while the rest of the app is English (ImageScanner.tsx:677-792). Pick one language / add i18n.
- **No tests, no CI, no linting config.** `npm run lint` is just `tsc --noEmit`. No ESLint/Prettier, no unit tests for the indicator math or the confidence/overlay logic (which are the most test-worthy pure functions).
- **README is the default AI Studio template** ("Run and deploy your AI Studio app") — doesn't describe ChartVision, its endpoints, or deployment.
- **`package.json` name is `react-example`**, version `0.0.0`.
- **Accessibility:** many icon-only buttons lack `aria-label`; no focus management on modals (`PatternLibraryModal`, glossary) or the alerts drawer.
- **Repo hygiene:** committing `bun.lock` while README says npm — pick one package manager. `.env.example` documents secrets well (good), but confirm `.env*` is git-ignored (it is).

---

## 6. Efficiency & performance wins (high value / low effort)

1. **Code-split the giant modal.** `PatternLibraryModal.tsx` is **3,178 LOC** (a large inline static pattern database) bundled into the main chunk even though it renders only when the modal opens. `React.lazy()` it — likely the single biggest first-load win. Better still, move the pattern data to a JSON/`.ts` data module and lazy-import it.
2. **Lazy-load heavy libs by feature.** `jspdf` (export only), `d3` (`PatternD3BarChart` only), and `recharts` (`PositionCalculator` only) are all pulled into the main bundle. Lazy-load each behind the feature that needs it. No `React.lazy`/`Suspense` exists anywhere today.
3. **Delete dead code (§H4)** — removes ~1,520 LOC from the build.
4. **Stop requesting unused `imageOverlayAnnotations` (§M2)** — smaller/faster/cheaper Gemini responses.
5. **Fix the retry wrapper's fallback logic (§B1)** so transient failures actually cascade to fallback models instead of being no-ops.
6. **Cache identical analyses.** Hash the (image + strategies) and short-circuit repeat calls to avoid paying twice for the same screenshot.

---

## 7. Prioritized implementation plan

### Phase 0 — Make it run (½ day) — **do first**
1. **Fix/verify Gemini model IDs (B1)** against the live model list; pin good values.
2. **Read `$PORT` (B2).**
3. **Fix the retry→fallback bug** so a bad primary model degrades gracefully.
4. Smoke-test all four endpoints (`extract-ticker`, `analyze-chart`, `chat`, `market-news`) end-to-end.

### Phase 1 — Safety & trust (1 day)
5. **Auth + rate limiting + image-size guard (H1).**
6. **Remove fabricated fallback numbers; validate AI JSON with Zod (H2).**
7. **Delete both `project_source.zip` copies; `.gitignore` `*.zip` (H3).**
8. Add a top-level **error boundary (M5)**.

### Phase 2 — Correctness & UX (1–2 days)
9. **Persist analyses/alerts/chat (M1).**
10. Fix or remove **paste-image-URL (M3)**; add **cancel + server timeout (M4)**.
11. Resolve the **Swedish/English localization leak**.
12. **Decide on the TA engine (H4):** delete `CandlestickChart`/`BreakoutScanner`/`technicalIndicators`, *or* reintroduce a live candlestick view that uses the existing indicator math + `calculateAITrendAnalysis`.

### Phase 3 — Performance (1 day)
13. `React.lazy` the **PatternLibraryModal** and **lazy-load jspdf/d3/recharts** (§6).
14. Drop unused `imageOverlayAnnotations` from the schema; add **analysis caching**.
15. (Optional) **Stream chat responses (M6).**

### Phase 4 — Engineering hygiene (ongoing)
16. ESLint + Prettier; unit tests for `technicalIndicators`, `parseAndNormalizeConfidence`, `getTargetOverlayPositions`, `probabilityCalculator`.
17. GitHub Actions CI (typecheck + lint + test + build).
18. Real README + rename package; document endpoints and deploy steps.

---

## 8. Quick-wins table (highest impact per effort)

| # | Change | Effort | Impact |
|---|--------|--------|--------|
| 1 | Verify/pin Gemini model IDs + fix fallback logic | S | Unblocks the entire app |
| 2 | Read `$PORT` from env | XS | Unblocks Cloud Run deploy |
| 3 | Delete public `project_source.zip` | XS | Closes source-disclosure |
| 4 | Remove fabricated fallback trade numbers | S | Removes dangerous fake targets |
| 5 | Add auth + rate limit | S | Stops cost-DoS |
| 6 | `React.lazy` the 3,178-LOC modal | S | Big first-load speedup |
| 7 | Delete ~1,520 LOC dead code | S | Smaller, clearer build |

---

## 9. What's genuinely good (keep)
- Server-side API key handling; the client never sees the Gemini key.
- Clean structured-output schema design for `analyze-chart`.
- Client-side image downscaling to 1600 px / JPEG 0.85 before upload — sensible bandwidth control.
- Thoughtful UX: clipboard paste, drag-drop, strategy toggles, annotated overlays, PDF export, position calculator, glossary.
- A retry/fallback wrapper exists at all (just needs the logic fix in B1).
