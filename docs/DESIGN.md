# Maya design tokens (proposal, awaiting approval)

Status: **approved with three adjustments (below), being applied.** Contrast figures below were computed (WCAG 2.x relative luminance), not estimated.

Mode: **operate**. Maya is a tool people use all day. Calm by default, frequent actions where the hand expects them, no decoration that carries no information.

## Colour

| Token | Value | Use | Contrast on canvas / panel / hover |
|---|---|---|---|
| `--canvas` | `#000000` | page, rail, composer | n/a |
| `--panel` | `#0D1117` | raised surface (one level only) | n/a |
| `--hover` | `#161B22` | hover, selected row, user bubble | n/a |
| `--hairline` | `rgba(255,255,255,.08)` | decorative dividers only (not a control edge) | 1.14 / 1.2 (exempt: decorative) |
| `--edge` | `#586069` | the resting border of inputs, toggles and the composer | 3.2 on canvas (needs 3.0) |
| `--edge-hover` | `#6E7681` | the same border on `:hover` | 4.57 / 4.12 / 3.77 |
| secondary button | fill `#161B22`, border `--hairline`, hover border `--edge-hover`, `:focus-visible` border and ring `--accent` | | |
| `--ink` | `#E6EDF3` | primary text | 17.8 / 16.0 / 14.6 |
| `--muted` | `#8B949E` | secondary text and labels | 6.8 / 6.2 / 5.6 |
| `--accent` | `#58A6FF` | the one primary action, links, focus ring, active tick | 8.3 / 7.5 / 6.8 |
| `--on-accent` | `#000000` | text on a filled accent button | 8.3 (white would be 2.5: never) |
| `--ok` | `#3FB950` | success, running dot | 8.3 / 7.4 / 6.8 |
| `--warn` | `#D29922` | needs a person, held, expiring | 8.3 / 7.5 / 6.9 |
| `--bad` | `#F85149` | failed, refused, stop | 6.3 / 5.6 / 5.2 |

Removed: `--mood` (`#BC8CFF`, purple, used by one trace line), the undefined `--danger` fallback, the extra `--surface-3`/`--line-strong` greys, and every raw `#fff` / `rgba(...)` colour outside this table. A status is always colour **plus** a word or shape, never colour alone.

## Type

- Sans: Segoe UI Variable Text, Segoe UI, system-ui. Mono: Cascadia Code, Cascadia Mono, Consolas (`ui-monospace` last). Mono with `font-variant-numeric: tabular-nums` for code, paths, sizes, tokens, times and counts.
- Scale (px / line-height): 12 / 16 meta and chips; 14 / 20 body and controls; 16 / 24 composer and section titles; 20 / 28 view title; 28 / 36 empty-state greeting only. Nothing below 12 (today 10 and 11 exist).
- Weights: 400 body, 600 titles and the primary action. No all-caps labels, no letter-spaced eyebrows.
- Reading width: chat text at most 72ch; log and diff lines are mono and may be wider.

## Space, shape, layers

- Spacing: 4 · 8 · 12 · 16 · 24 · 32. Everything else is a bug.
- Radius: 6 (chips, small buttons) · 10 (controls, cards) · 16 (message bubbles, composer) · 999 (dots, pills only). Today there are 10 different values.
- Elevation: flat. A raised surface is `--panel` with `--hairline`; no shadow except the floating `∞` window and overlays (one shadow token). No card inside a card: a card holds rows divided by hairlines.
- Layers (`z-index`): 0 content · 10 sticky headers · 20 composer menus · 30 drawers and inspector · 40 rail overlay · 50 dialogs and toasts. Today: 1, 2, 10, 30, 35, 40 ad hoc.

## Motion (pure CSS, no JS runtime)

- Allowed properties: `transform`, `opacity`, `color`, `background-color`, `border-color`. Never `width`, `height`, `top`, `left`, `grid-template-columns` or `box-shadow` as an animation target.
- Durations: `--t-fast: 120ms` (hover, press), `--t-base: 180ms` (open, fold), `--t-slow: 220ms` (the `∞` fold). 
- Curve: `--spring: linear(0, 0.18 7%, 0.56 18%, 0.86 29%, 1.03 40%, 1.04 48%, 1.01 62%, 1)`, used for fold/unfold and drawers; `ease-out` for hover.
- Status dots are static. Only a live step shows one slow `opacity` pulse (1.6 s), never more than one at a time on screen.
- `@media (prefers-reduced-motion: reduce)`: all transitions and animations off, the fold becomes an instant swap.

## Hard floor (a change that breaks one is not shipped)

1. Text at least 4.5:1; control edges and focus rings at least 3:1.
2. `:focus-visible` ring on every interactive element (2px `--accent`, 2px offset), full keyboard path, no keyboard trap.
3. Reduced motion respected.
4. No demo or placeholder data. Every empty state says what the place is for in one line and offers one next action.
5. No overlap, no clipped text, no page scroll; each pane scrolls itself.
6. `textContent` only, no `eval` / `new Function`, strict CSP unchanged, no internal codenames in any text, tooltip or aria-label.

## Open questions for you

- The brief names a voice selector (`Off` / `Push-to-Talk F8` / `Live`) and a `Guide/Act` switch. Today there is a **Mic on/off switch**, F8 as a key, a **See screen** toggle and the **Offline Lock** toggle; I found no Live mode selector and no Guide/Act switch in `ui/`. I will restyle what exists. Adding new controls is a feature change; say so if you want it.

## Adjustments approved with Phase 1

1. Control borders: `--edge #586069` at rest (not `#6E7681` everywhere); secondary buttons are a `#161B22` fill with a hairline, `#6E7681` on hover, `#58A6FF` on focus.
2. Sidebar: no `grid-template-columns` transition. At 960px and wider the rail pushes the content instantly (0 ms) and never covers chat or code. Below 960px (and in the 440x620 window) it is a `transform` drawer.
3. The `∞` window: `linear()` spring only on things inside the page (header and panel reveal, orb hover and press). Nothing animates the size of the window or of the page against the native window resize.
4. Only existing controls are restyled (Mic on/off, F8, See screen, Offline Lock). No new voice-mode or Guide/Act switch.
