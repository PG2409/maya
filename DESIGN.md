# Maya Design System

## 1. Visual Philosophy & Tokens

Dark, calm, high-contrast workspace built for long reading, code review, and local AI execution. Every color, spacing step, type size, and radius comes from the token set below.

### Color Tokens

| Token | Value | Role |
|---|---|---|
| `--bg` | `#000000` | Root canvas |
| `--surface-1` | `#0D1117` | Sidebar rail, cards, editors, secondary panes |
| `--surface-2` | `#161B22` | Inputs, hover states, prompt bar |
| `--surface-3` | `#21262D` | Active selection, pressed states |
| `--border` | `#30363D` | Hairline 1px borders and dividers |
| `--text` | `#E6EDF3` | Primary copy |
| `--muted` | `#8B949E` | Secondary copy, timestamps, subtle labels |
| `--accent` | `#58A6FF` | Primary actions, active focus rings, links |
| `--ok` | `#3FB950` | Success, ready, verified |
| `--warn` | `#D29922` | Waiting, caution, reconnecting |
| `--danger` | `#F85149` | Errors, stop, destructive actions |

Do not use `#6E7681` or other low-contrast grays; `--muted` (`#8B949E`) is the floor for readable secondary text on `--bg` and `--surface-1`.

---

## 2. Typography

- **UI font:** `"Segoe UI Variable", "Segoe UI", system-ui, -apple-system, sans-serif`
- **Monospace font:** `"Cascadia Code", ui-monospace, SFMono-Regular, Consolas, monospace`
- **Scale:** `12px`, `14px`, `16px`, `20px`, `28px` (body default `14px`, line-height `1.5`, prose max-width `68ch`).
- **Casing:** Sentence case everywhere. Never use `text-transform: uppercase`.

---

## 3. Spacing, Radii & Motion

- **Spacing scale:** `4px`, `8px`, `12px`, `16px`, `24px`, `32px`.
- **Border radius:** `6px` for controls, inputs, buttons, and tabs; `10px` for cards, panels, and message containers. Only the circular Send/Stop and voice buttons use `999px` / `50%`.
- **Borders:** `1px solid var(--border)` dividers; no heavy drop shadows.
- **Transitions:** `120ms–160ms ease` for rail collapse, hover, and focus states, disabled when `@media (prefers-reduced-motion: reduce)` matches.

---

## 4. Shell, Layout & Scrolling Rule

The application is a fixed-viewport desktop shell at **all** window sizes (including narrow viewports `<= 860px`):

- `.shell` is `height: 100dvh; overflow: hidden;` — the document body (`html, body`) never scrolls (`height: 100dvh; overflow: hidden;`).
- Every flex/grid column and pane that contains scrollable content **must** set `min-height: 0; overflow: auto; overscroll-behavior: contain;`.
- No inner container uses `max-height: 52vh` or `min-height: 70vh` hacks; panes flex to fill the remaining `100dvh` height and scroll independently.

### Sidebar (`#rail`) State

- Pre-paint `/init.js` reads `localStorage.getItem("maya_rail")` and viewport width, setting `data-rail="open|closed|overlay"` on `<html>` before first paint to prevent layout flicker.
- Desktop (`> 860px`): `open` (`240px` rail) or `closed` (`0px` collapsed).
- Narrow (`<= 860px`): `closed` by default, or `overlay` (`position: fixed` drawer with backdrop) when opened.

---

## 5. Word List & UI Copy Rules

1. **Plain language:** Write for a non-technical user. Never show internal model names, token speeds (`tok/s`), `"Reply shaped by"`, `"agents have moods, emotion steering on"`, or internal `[MOOD]`, `[COACHING]`, `[INDEXER]` trace lines.
2. **Status line:** Use `"On this laptop"`, `"Waiting, N ahead"`, `"Waiting for your OK"`, or `"Reconnecting"`.
3. **Rename map (applied across server, UI, and tests as each step lands):**
   - `/api/neel`, `neel-*` → `/api/team-status`, `team-*`
   - `/api/vak`, `vak-*` → `/api/rules`, `rules-*`
   - `"Invalid vak.json"` → `"The company rules file is damaged"`
   - `bhav`, `varuna`, `indra`, `verified_emotions` → `read_mood`, `balance`, `match` (drop `verified_emotions`)
   - `chat-bhav`, `insp-bhav` → `chat-mood`, `details-mood`
   - `Inspector` (side panel) → `Details` (the Inspector agent keeps its name)
   - `"OLMoE on this laptop"`, `"Auto-route…"` → `"On this laptop"`
4. **Clean empty states:** Omit unimplemented sections (such as History) until built; never show placeholder or sample content.
