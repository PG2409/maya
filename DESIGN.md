# Maya Design System

## 1. Design Idea & Tokens

**A black desk with one blue light.** Blue marks only the main action, keyboard focus, and whatever is working right now.

### Color Tokens

| Token | Value | Use |
|---|---|---|
| `--bg` | `#000000` | Canvas, rail, chat, editor |
| `--surface-1` | `#0D1117` | Prompt bar, side panels |
| `--surface-2` | `#161B22` | Selected row, the user's messages, menus |
| `--surface-3` | `#21262D` | Hover on raised items, dialogs |
| `--line` | `#21262D` | Dividers |
| `--line-strong` | `#30363D` | Input borders |
| `--ink` | `#E6EDF3` | Primary text |
| `--muted` | `#8B949E` | Secondary text |
| `--accent` | `#58A6FF` | Main action, focus, live |
| `--ok` | `#3FB950` | Passed, always with a word |
| `--warn` | `#D29922` | Needs you, always with a word |
| `--bad` | `#F85149` | Failed, stop, always with a word |

Do not use `#6E7681` for text; it is too faint on selected rows.

---

## 2. Typography, Spacing, Radii & Motion

- **Type:** `"Segoe UI Variable", "Segoe UI", system-ui, -apple-system, sans-serif` at `12`, `14`, `16`, `20`, and `28 px` (body `14 px`). `"Cascadia Code", ui-monospace, SFMono-Regular, Consolas, monospace` for code only.
- **Spacing:** `4`, `8`, `12`, `16`, `24`, `32 px`. Rows are `36 px`, or `28 px` in the file tree.
- **Corners:** `6 px` for controls, `10 px` for panels. Only Send/Stop and voice are round.
- **Sentence case everywhere:** Never use `text-transform: uppercase`.
- **Dividers & motion:** Use dividers for lists, not cards. Motion is `120` to `160 ms`, only when something opens or changes, and none under `prefers-reduced-motion`.

---

## 3. Shell & Scrolling Rule

- **Rail:** `252 px` wide (`--bg: #000000` background). Pre-paint `/init.js` sets `data-rail="open|closed|overlay"` on `<html>` (accepting legacy `"collapsed"` as `"closed"`).
- **Scrolling:** The shell is `height: 100dvh; overflow: hidden`. Each scrollable pane uses `min-height: 0; overflow: auto; overscroll-behavior: contain`. The page itself never scrolls (`100dvh`).
  - **Drive:** Only the file list table scrolls; the toolbar (`Upload`) and column headings stay visible.
  - **Hub:** Only the message list scrolls; the message box stays at the bottom and opens at the newest message.
  - **Narrow (`<= 860 px`):** Sidebar starts `"closed"`, opens as `"overlay"`, and closes on `Escape`, outside click, or choosing a page.

---

## 4. Word List & Copy Rules (Section 8)

1. Remove `/api/leaderboard` and `done["leaderboard"]` (keep `leaderboard.json` and its Rust code).
2. Remove Standing and Friction columns in Team mood; show only conflicts that need a person.
3. Remove the `"Privacy preview"` heading in Details; content becomes `"What would be sent"` beside a working cloud option.
4. Remove `tok/s`, `"Reply shaped by"`, `"agents have moods, emotion steering on"`, and `[MOOD]`, `[COACHING]`, `[INDEXER]` log lines.
5. Remove `"for example"` hints and the coding style tip; move `Alt+number` shortcuts into tooltips.
6. Rename across server, UI, and tests (keeping on-disk filenames):
   - `/api/neel`, `neel-*` -> `/api/team-status`, `team-*`
   - `/api/vak`, `vak-*` -> `/api/rules`, `rules-*`
   - `"Invalid vak.json"` -> `"The company rules file is damaged"`
   - `bhav`, `varuna`, `indra`, `verified_emotions` -> `read_mood`, `balance`, `match` (drop `verified_emotions`)
   - `chat-bhav`, `insp-bhav` -> `chat-mood`, `details-mood`
   - `Inspector` (side panel) -> `Details` (the Inspector agent keeps its name)
   - `"OLMoE on this laptop"`, `"Auto-route…"` -> `"On this laptop"`
