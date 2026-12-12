# LogiPredict design system

An operations tool for dispatchers. The look is a freight dispatch board: neutral graphite surfaces, hairline rules and
dense tables. Color is kept for meaning. Precision and restraint, no decoration.

## Principles

- **Risk is the only loud color.** Surfaces stay neutral; one harbor-blue accent marks actions and focus.
- **Never color alone.** Risk bands show a four-segment meter plus a label; outcomes show an icon plus text.
- **Flat and ruled.** 1px hairlines, small radii (4–6px), no glows, gradients, blur or icon chips.
- **Plain words.** Sentence case, short labels ("Late", "On time", "Re-score"), no jargon headers.

## Tokens

All colors are CSS variables holding `R G B` channels (`src/index.css`), exposed to Tailwind in `tailwind.config.js`.
Light is the default; dark follows the system or the theme switch in the sidebar (`src/services/theme.ts`).

| Token | Use |
|---|---|
| `canvas`, `surface`, `sunken` | Page, panels, inset areas and table heads |
| `line`, `line-strong` | Hairlines; input borders |
| `ink`, `ink-muted`, `ink-faint` | Primary, secondary and tertiary text (all AA) |
| `accent`, `accent-strong`, `accent-soft`, `on-accent` | Primary buttons, links, focus, selection |
| `risk-low/moderate/high/critical` | Marks: bars, dots, meters. Validated with the dataviz palette checker for color-blind separation |
| `text-risk-*` | Same hues stepped darker (light) or lighter (dark) to meet 4.5:1 for text |

Risk bands match the backend: Low < 35%, Moderate 35–50%, High 50–75%, Critical ≥ 75%. `rateColor()` uses the same
cut-offs for charts.

## Type

IBM Plex Sans for UI, IBM Plex Mono for IDs, numbers, table heads and labels (`.eyebrow`). Tabular numbers everywhere
figures line up.

## Components (in `src/index.css`)

`.surface-card`, `.surface-elevated`, `.panel-header`, `.panel-title`, `.eyebrow`, `.stat-grid` (KPI strip with shared
dividers), `.data-table`, `.input-saas`, `.btn` + `.btn-primary | .btn-secondary | .btn-ghost` (+ `.btn-sm`), `.link`.

Shared React pieces: `StatCard` (one cell of a `.stat-grid`), `RiskBadge` (meter + label, optional probability),
`ModelLimitationBanner`.

## Charts

Recharts reads colors from `chartColor` in `src/services/theme.ts`, so charts follow the theme. Thin marks, recessive
grid, direct value labels, a dashed 50% reference where rates are shown, and animation off.
