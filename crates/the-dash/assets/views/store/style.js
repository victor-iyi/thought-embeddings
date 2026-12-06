// The styles of the Store page, adopted once when it first opens: the overview (total, capacity bar, tiles), the
// explorer (toolbar, breadcrumb, columns, rows, inspector), the quick look sheet and the housekeeping panel. Colours
// are the theme's tokens; a namespace's colour arrives as `--tone`.

import { adopt } from '../../parts/gl/overlay.js';

const CSS = `
.sx-overview { display: grid; gap: var(--space-4); padding: var(--space-5); border: 1px solid var(--rule); border-radius: var(--radius);
  background: radial-gradient(140% 120% at 0% 0%, color-mix(in srgb, var(--accent) 7%, var(--surface)), var(--surface) 55%); box-shadow: var(--shadow-card); }
.sx-overview-head { display: flex; align-items: flex-end; justify-content: space-between; gap: var(--space-3); flex-wrap: wrap; }
.sx-total { display: grid; gap: 2px; }
.sx-total-value { font-size: 34px; line-height: 1.05; font-weight: var(--weight-strong); letter-spacing: -0.025em; font-variant-numeric: tabular-nums; }
.sx-total-label { color: var(--text-muted); font-size: var(--text-sm); }
.sx-capacity { display: grid; gap: var(--space-2); }
.sx-capacity-bar { display: flex; gap: 2px; height: 14px; padding: 2px; border-radius: var(--radius-pill); background: var(--surface-sunk); border: 1px solid var(--rule); overflow: hidden; }
.sx-capacity-bar > span { min-width: 3px; border-radius: var(--radius-pill); background: linear-gradient(180deg, color-mix(in srgb, var(--tone) 82%, #fff 18%), var(--tone)); }
.sx-legend { display: flex; flex-wrap: wrap; gap: 4px var(--space-4); margin: 0; padding: 0; list-style: none; font-size: var(--text-sm); }
.sx-legend li { display: inline-flex; align-items: center; gap: 6px; }
.sx-dot { width: 9px; height: 9px; border-radius: 3px; background: var(--tone); flex: none; }
.sx-tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: var(--space-3); }
.sx-tile { display: grid; gap: 2px; padding: var(--space-3) var(--space-4); border-radius: var(--radius-small); background: color-mix(in srgb, var(--surface-sunk) 70%, transparent);
  border: 1px solid var(--rule); position: relative; overflow: hidden; }
.sx-tile::before { content: ''; position: absolute; inset: 0 auto 0 0; width: 3px; background: var(--tile-tone, var(--rule-strong)); }
.sx-tile[data-accent='model'] { --tile-tone: var(--role-model); }
.sx-tile[data-accent='caution'] { --tile-tone: var(--role-caution); }
.sx-tile[data-accent='danger'] { --tile-tone: var(--danger); }
.sx-tile-label { font-size: var(--text-xs); letter-spacing: var(--tracking-caps); text-transform: uppercase; color: var(--text-muted); font-weight: var(--weight-medium); }
.sx-tile-value { font-size: var(--text-xl); font-weight: var(--weight-strong); font-variant-numeric: tabular-nums; }
.sx-tile-note { font-size: var(--text-xs); color: var(--text-muted); }

.sx-explorer { display: grid; border: 1px solid var(--rule); border-radius: var(--radius); background: var(--surface); box-shadow: var(--shadow-card); overflow: hidden; }
.sx-toolbar { display: flex; align-items: center; gap: var(--space-3); flex-wrap: wrap; padding: var(--space-2) var(--space-3); border-bottom: 1px solid var(--rule);
  background: linear-gradient(180deg, var(--surface-raised), var(--surface)); }
.sx-crumbs { display: flex; align-items: center; gap: 2px; flex: 1 1 280px; min-width: 0; overflow-x: auto; }
.sx-crumb { display: inline-flex; align-items: center; gap: 6px; min-height: 28px; padding: 2px 8px; border: 0; border-radius: var(--radius-small); background: transparent;
  color: var(--text-muted); font-size: var(--text-sm); white-space: nowrap; cursor: pointer; }
.sx-crumb:hover { background: var(--surface-hover); color: var(--text); }
.sx-crumb[aria-current] { color: var(--text); font-weight: var(--weight-strong); }
span.sx-crumb { cursor: default; background: var(--tint-model); }
.sx-sep { display: inline-grid; color: var(--rule-strong); }
.sx-sep .icon { width: 12px; height: 12px; }
.sx-find-box { flex: 0 1 320px; min-width: 200px; }
.sx-find { display: flex; align-items: center; gap: 6px; padding: 0 10px; height: 30px; border: 1px solid var(--rule); border-radius: var(--radius-pill); background: var(--surface-sunk); color: var(--text-muted); }
.sx-find:focus-within { border-color: var(--focus); box-shadow: var(--ring); }
.sx-find .icon { width: 14px; height: 14px; flex: none; }
.sx-find-input, .sx-find-input:focus { flex: 1; min-width: 0; height: 28px; border: 0 !important; background: transparent !important; box-shadow: none !important; padding: 0; font-size: var(--text-sm); }
.sx-views button { display: inline-flex; align-items: center; gap: 6px; }
.sx-views .icon { width: 13px; height: 13px; }

.sx-columns { display: grid; grid-template-columns: minmax(170px, .9fr) minmax(190px, 1fr) minmax(230px, 1.25fr) minmax(320px, 1.7fr); min-height: 540px; }
.sx-col { display: grid; grid-template-rows: auto minmax(0, 1fr); min-width: 0; border-right: 1px solid var(--rule); }
.sx-col:last-child { border-right: 0; }
.sx-col-head { display: flex; justify-content: space-between; gap: var(--space-2); padding: var(--space-2) var(--space-3); border-bottom: 1px solid var(--rule);
  font-size: var(--text-xs); letter-spacing: var(--tracking-caps); text-transform: uppercase; color: var(--text-muted); font-weight: var(--weight-medium); background: var(--surface-sunk); }
.sx-col-sum { text-transform: none; letter-spacing: 0; font-variant-numeric: tabular-nums; }
.sx-list { display: grid; align-content: start; gap: 1px; padding: 6px; max-height: 620px; overflow: auto; scrollbar-width: thin; }
.sx-empty { margin: 0; padding: var(--space-3); color: var(--text-muted); font-size: var(--text-sm); }
.sx-row { display: grid; grid-template-columns: 26px minmax(0, 1fr) auto 14px; grid-template-areas: 'g n m c' 'g s s c' 'g b b c'; column-gap: 8px; row-gap: 2px; align-items: center;
  width: 100%; padding: 7px 8px; border: 1px solid transparent; border-radius: var(--radius-small); background: transparent; color: var(--text); text-align: left; cursor: pointer;
  transition: background var(--ease), border-color var(--ease); }
.sx-row:hover { background: var(--surface-hover); }
.sx-row:focus-visible { outline: none; box-shadow: var(--ring); }
.sx-row[aria-selected='true'] { background: color-mix(in srgb, var(--tone) 13%, var(--surface)); border-color: color-mix(in srgb, var(--tone) 40%, transparent); }
.sx-glyph { grid-area: g; display: grid; place-items: center; width: 26px; height: 26px; border-radius: 7px; color: var(--tone); background: color-mix(in srgb, var(--tone) 14%, transparent); }
.sx-glyph .icon { width: 15px; height: 15px; }
.sx-row[aria-selected='true'] .sx-glyph { background: var(--tone); color: var(--surface); }
.sx-name { grid-area: n; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: var(--text-sm); font-weight: var(--weight-medium); }
.sx-meta { grid-area: m; font-size: var(--text-xs); color: var(--text-muted); font-variant-numeric: tabular-nums; white-space: nowrap; }
.sx-sub { grid-area: s; display: flex; flex-wrap: wrap; gap: 0 6px; align-items: center; min-width: 0; font-size: var(--text-xs); color: var(--text-muted); }
.sx-chevron { grid-area: c; display: grid; color: var(--text-muted); opacity: .55; }
.sx-chevron .icon { width: 12px; height: 12px; }
.sx-row[aria-selected='true'] .sx-chevron { opacity: 1; color: var(--tone); }
.sx-share { grid-area: b; display: block; height: 3px; border-radius: 2px; background: var(--surface-sunk); overflow: hidden; }
.sx-share > span { display: block; height: 100%; border-radius: 2px; background: color-mix(in srgb, var(--tone, var(--role-model)) 75%, transparent); }
.sx-pin { display: inline-flex; align-items: center; gap: 3px; min-width: 0; max-width: 100%; padding: 0 6px; border-radius: var(--radius-pill); background: var(--tint-model); color: var(--role-model); font-weight: var(--weight-medium); }
.sx-pin .icon { flex: none; width: 10px; height: 10px; }
.sx-pin > span { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

.sx-inspector-col { background: linear-gradient(180deg, color-mix(in srgb, var(--surface-sunk) 55%, var(--surface)), var(--surface)); grid-template-rows: minmax(0, 1fr); }
.sx-inspector, .sx-inspector-empty { display: grid; align-content: start; gap: var(--space-4); padding: var(--space-4); max-height: 660px; overflow: auto; scrollbar-width: thin; }
.sx-inspector-empty { place-items: center; align-content: center; min-height: 420px; text-align: center; color: var(--text-muted); --tone: var(--rule-strong); }
.sx-inspector-empty p { max-width: 30ch; margin: 0; }
.sx-hero { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: var(--space-3); align-items: center; }
.sx-hero-glyph { display: grid; place-items: center; width: 52px; height: 52px; border-radius: 14px; color: var(--tone);
  background: linear-gradient(145deg, color-mix(in srgb, var(--tone) 24%, transparent), color-mix(in srgb, var(--tone) 8%, transparent)); border: 1px solid color-mix(in srgb, var(--tone) 35%, transparent); }
.sx-hero-icon { width: 28px; height: 28px; }
.sx-hero-text { display: grid; gap: 4px; min-width: 0; }
.sx-kind-chip { justify-self: start; padding: 1px 9px; border-radius: var(--radius-pill); font-size: var(--text-xs); font-weight: var(--weight-strong); color: var(--tone); background: color-mix(in srgb, var(--tone) 14%, transparent); }
.sx-key { display: flex; align-items: center; gap: 6px; min-width: 0; }
.sx-key code { min-width: 0; overflow-wrap: anywhere; font-size: var(--text-xs); line-height: 1.35; color: var(--text); }
.sx-icon-button { display: inline-grid; place-items: center; flex: none; width: 26px; height: 26px; border: 1px solid var(--rule); border-radius: 7px; background: var(--surface); color: var(--text-muted); cursor: pointer; }
.sx-icon-button:hover { color: var(--text); border-color: var(--rule-strong); }
.sx-icon-button[data-done='true'] { color: var(--role-model); border-color: var(--role-model); }
.sx-icon-button .icon { width: 13px; height: 13px; }
.sx-stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1px; border-radius: var(--radius-small); overflow: hidden; background: var(--rule); border: 1px solid var(--rule); }
.sx-stat { display: grid; gap: 1px; padding: var(--space-2) var(--space-3); background: var(--surface); }
.sx-stat-value { font-size: var(--text-lg); font-weight: var(--weight-strong); font-variant-numeric: tabular-nums; white-space: nowrap; }
.sx-stat-label { font-size: var(--text-xs); color: var(--text-muted); }
.sx-badges { gap: 6px; }
.sx-block { display: grid; gap: var(--space-2); }
.sx-block-title { margin: 0; font-size: var(--text-xs); letter-spacing: var(--tracking-caps); text-transform: uppercase; color: var(--text-muted); font-weight: var(--weight-medium); }
.sx-producer { display: flex; align-items: baseline; gap: var(--space-2); }
.sx-version { padding: 0 7px; border-radius: var(--radius-pill); background: var(--surface-sunk); border: 1px solid var(--rule); font-size: var(--text-xs); font-variant-numeric: tabular-nums; }
.sx-wrap { margin: 0; overflow-wrap: anywhere; }
.sx-inputs { display: grid; grid-template-columns: 3px minmax(0, 1fr); gap: var(--space-2); }
.sx-input-line { border-radius: 2px; background: linear-gradient(180deg, var(--tone), transparent); }
.sx-kvs { display: grid; grid-template-columns: minmax(90px, auto) minmax(0, 1fr); gap: 3px var(--space-3); margin: 0; font-size: var(--text-xs); }
.sx-kv { display: contents; }
.sx-kvs dt { color: var(--text-muted); }
.sx-kvs dd { margin: 0; overflow-wrap: anywhere; }
.sx-more summary { cursor: pointer; font-size: var(--text-xs); color: var(--accent); margin: 4px 0; }
.sx-files, .sx-pins, .sx-areas { display: grid; gap: 2px; margin: 0; padding: 0; list-style: none; }
.sx-file { display: grid; grid-template-columns: 24px minmax(0, 1fr) auto 18px; grid-template-areas: 'g n s p' 'g b b p'; gap: 2px 8px; align-items: center; width: 100%;
  padding: 6px 8px; border: 1px solid transparent; border-radius: var(--radius-small); background: transparent; color: var(--text); text-align: left; cursor: pointer; }
.sx-file:hover { background: var(--surface-hover); border-color: var(--rule); }
.sx-file:focus-visible { outline: none; box-shadow: var(--ring); }
.sx-file-glyph { grid-area: g; display: grid; place-items: center; width: 24px; height: 24px; border-radius: 6px; color: var(--text-muted); background: var(--surface-sunk); }
.sx-file-glyph[data-kind='array'] { color: var(--role-evaluation); background: var(--tint-evaluation); }
.sx-file-glyph[data-kind='text'] { color: var(--role-content); background: color-mix(in srgb, var(--role-content) 12%, transparent); }
.sx-file-glyph .icon { width: 14px; height: 14px; }
.sx-file-name { grid-area: n; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-size: var(--text-xs); }
.sx-file-size { grid-area: s; font-size: var(--text-xs); color: var(--text-muted); font-variant-numeric: tabular-nums; }
.sx-file-peek { grid-area: p; display: grid; color: var(--text-muted); opacity: 0; transition: opacity var(--ease); }
.sx-file:hover .sx-file-peek, .sx-file:focus-visible .sx-file-peek { opacity: 1; color: var(--accent); }
.sx-file-peek .icon { width: 14px; height: 14px; }
.sx-file .sx-share { --tone: var(--rule-strong); }
.sx-pins li { display: flex; flex-wrap: wrap; align-items: center; gap: 4px var(--space-2); padding: 4px 0; }
.sx-pin-name { display: inline-flex; align-items: center; gap: 5px; min-width: 0; max-width: 100%; color: var(--role-model); font-size: var(--text-sm); }
.sx-pin-name > span { min-width: 0; overflow-wrap: anywhere; }
.sx-pin-name .icon { flex: none; width: 12px; height: 12px; }
.sx-loose { display: flex; gap: 6px; align-items: center; margin: 0; padding: var(--space-2) var(--space-3); border-radius: var(--radius-small); background: var(--tint-caution);
  color: var(--text); font-size: var(--text-sm); }
.sx-loose .icon { width: 13px; height: 13px; color: var(--role-caution); }

.sx-space { display: grid; gap: var(--space-4); padding: var(--space-4); }
.sx-trail { display: flex; flex-wrap: wrap; gap: 4px; align-items: center; }
.sx-trail-step { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border: 1px solid var(--rule); border-radius: 999px; background: var(--surface);
  color: var(--text-muted); cursor: pointer; font: inherit; font-size: var(--text-sm); }
.sx-trail-step + .sx-trail-step::before { content: '›'; margin-right: 6px; color: var(--text-muted); }
.sx-trail-step[aria-current] { color: var(--text); border-color: var(--text-muted); font-weight: var(--weight-medium); }
.sx-trail-step .icon { width: 13px; height: 13px; }
.sx-space-main { display: grid; grid-template-columns: minmax(280px, 420px) minmax(0, 1fr) minmax(0, 1fr); gap: var(--space-5); align-items: start; }
.sx-sun-wrap { display: grid; gap: var(--space-2); justify-items: center; }
.sx-sun { width: 100%; max-width: 420px; aspect-ratio: 1; overflow: visible; }
.sx-arc { fill: var(--tone); stroke: var(--surface); stroke-width: 1; cursor: pointer; transition: opacity 140ms ease, transform 160ms ease; transform-origin: 0 0; outline: none; }
.sx-arc[data-ring='1'] { fill: color-mix(in srgb, var(--tone) 78%, var(--surface)); }
.sx-arc[data-ring='2'] { fill: color-mix(in srgb, var(--tone) 62%, var(--surface)); }
.sx-arc[data-faint='true'] { fill: color-mix(in srgb, var(--tone) 26%, var(--surface)); }
.sx-sun:has(.sx-arc:hover) .sx-arc:not(:hover) { opacity: 0.55; }
.sx-arc:hover, .sx-arc:focus-visible { opacity: 1; stroke: var(--text); stroke-width: 1.5; }
.sx-arc:focus-visible { stroke: var(--text); stroke-width: 2; }
.sx-sun-hole { fill: var(--surface-sunk); stroke: var(--rule); }
.sx-sun-hole.is-up { cursor: pointer; }
.sx-sun-hole.is-up:hover { fill: color-mix(in srgb, var(--text) 8%, var(--surface-sunk)); }
.sx-sun-centre text { text-anchor: middle; pointer-events: none; fill: var(--text); }
.sx-sun-big { font-size: 22px; font-weight: 700; font-variant-numeric: tabular-nums; }
.sx-sun-name { font-size: 11.5px; fill: var(--text-muted) !important; font-family: var(--font-mono); }
.sx-sun-share { font-size: 10.5px; fill: var(--text-muted) !important; }
.sx-sun-up { font-size: 10.5px; fill: var(--role-model) !important; font-weight: 600; }
.sx-sun-key { display: flex; flex-wrap: wrap; gap: var(--space-3); justify-content: center; font-size: var(--text-xs); color: var(--text-muted); }
.sx-sun-key > span { display: inline-flex; align-items: center; gap: 5px; }
.sx-key-solid, .sx-key-faint { width: 12px; height: 12px; border-radius: 3px; background: var(--series-2); }
.sx-key-faint { background: color-mix(in srgb, var(--series-2) 26%, var(--surface)); }
.sx-side { display: grid; gap: var(--space-2); min-width: 0; }
.sx-side-head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); padding-bottom: 6px; border-bottom: 1px solid var(--rule); }
.sx-open-cols { display: inline-flex; align-items: center; gap: 4px; border: 0; background: none; color: var(--role-model); cursor: pointer; font: inherit; font-size: var(--text-xs); }
.sx-open-cols .icon { width: 12px; height: 12px; }
.sx-parts, .sx-biggest { display: grid; gap: 2px; margin: 0; padding: 0; list-style: none; max-height: 430px; overflow: auto; }
.sx-part, .sx-big { display: grid; align-items: center; width: 100%; padding: 6px 8px; border: 0; border-radius: 8px; background: transparent; color: var(--text);
  cursor: pointer; font: inherit; font-size: var(--text-sm); text-align: left; }
.sx-part:hover:not(:disabled), .sx-big:hover { background: var(--surface-sunk); }
.sx-part:disabled { cursor: default; color: var(--text-muted); }
.sx-part { grid-template-columns: 12px minmax(0, 1fr) auto auto; grid-template-areas: 'dot name size count' '. bar bar bar'; gap: 3px 8px; }
.sx-part-dot { grid-area: dot; width: 10px; height: 10px; border-radius: 3px; background: var(--tone); }
.sx-part-name { grid-area: name; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.sx-part-size { grid-area: size; font-variant-numeric: tabular-nums; color: var(--text-muted); font-size: var(--text-xs); }
.sx-part-count .icon { width: 11px; height: 11px; vertical-align: -1px; margin-right: 2px; }
.sx-part-count { grid-area: count; white-space: nowrap; font-size: var(--text-xs); color: var(--text-muted); min-width: 2.5em; text-align: right; }
.sx-part-bar, .sx-big-bar { grid-area: bar; height: 4px; border-radius: 2px; background: var(--surface-sunk); overflow: hidden; }
.sx-part-bar i, .sx-big-bar i { display: block; height: 100%; border-radius: 2px; background: var(--tone); }
.sx-big { grid-template-columns: 22px minmax(0, 1fr) auto; grid-template-areas: 'rank name size' '. bar bar' '. meta meta'; gap: 3px 8px; }
.sx-big-rank { grid-area: rank; display: grid; place-items: center; width: 20px; height: 20px; border-radius: 6px; font-size: var(--text-xs); font-weight: 700;
  color: var(--tone); background: color-mix(in srgb, var(--tone) 16%, transparent); }
.sx-big-name { grid-area: name; display: flex; gap: 6px; min-width: 0; overflow: hidden; white-space: nowrap; }
.sx-big-name b { font-weight: var(--weight-medium); overflow: hidden; text-overflow: ellipsis; }
.sx-big-name .mono { color: var(--text-muted); font-size: var(--text-xs); }
.sx-big-size { grid-area: size; font-variant-numeric: tabular-nums; font-weight: var(--weight-medium); }
.sx-big-meta { grid-area: meta; display: flex; align-items: center; gap: 6px; font-size: var(--text-xs); color: var(--text-muted); }
svg.sx-pin { width: 11px; height: 11px; color: var(--role-model); }
.sx-growth { display: grid; gap: 6px; margin: 0; padding-top: var(--space-3); border-top: 1px solid var(--rule); }
.sx-growth figcaption { display: flex; flex-wrap: wrap; align-items: baseline; gap: var(--space-3); }
.sx-growth-plot { width: 100%; height: 150px; border-radius: 8px; background: var(--surface-sunk); }
.sx-growth-band { fill: color-mix(in srgb, var(--tone) 70%, transparent); stroke: var(--tone); stroke-width: 1; vector-effect: non-scaling-stroke; }
.sx-growth-band:hover { fill: var(--tone); }
.sx-growth-axis { display: flex; justify-content: space-between; font-size: var(--text-xs); color: var(--text-muted); font-family: var(--font-mono); }

.sx-look { width: min(980px, 94vw); max-height: 86vh; padding: 0; border: 1px solid var(--rule-strong); border-radius: var(--radius); background: var(--surface); color: var(--text); box-shadow: var(--shadow); }
.sx-look::backdrop { background: color-mix(in srgb, #000 42%, transparent); backdrop-filter: blur(3px); }
.sx-look[open] { animation: sx-rise var(--enter); }
.sx-look-head { position: sticky; top: 0; z-index: 1; display: flex; justify-content: space-between; align-items: center; gap: var(--space-3); padding: var(--space-3) var(--space-4);
  border-bottom: 1px solid var(--rule); background: color-mix(in srgb, var(--surface-raised) 92%, transparent); backdrop-filter: blur(8px); }
.sx-look-title { font-weight: var(--weight-strong); overflow-wrap: anywhere; }
.sx-look-body { padding: var(--space-4); }
.sx-text { max-height: 60vh; overflow: auto; white-space: pre-wrap; margin: 0; padding: var(--space-3); border-radius: var(--radius-small); background: var(--surface-sunk); }
@keyframes sx-rise { from { opacity: 0; transform: translateY(8px) scale(.985); } to { opacity: 1; transform: none; } }

.sx-house-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: var(--space-5); }
.sx-ring { display: flex; align-items: center; gap: var(--space-4); flex-wrap: wrap; }
.sx-ring-value { font-size: 15px; font-weight: var(--weight-strong); fill: var(--text); }
.sx-ring-label { font-size: 10px; fill: var(--text-muted); }
.sx-ring-key { display: grid; gap: 6px; margin: 0; padding: 0; list-style: none; font-size: var(--text-sm); }
.sx-ring-key li { display: grid; grid-template-columns: 10px auto minmax(0, 1fr); gap: 8px; align-items: center; }
.sx-areas li { display: grid; grid-template-columns: minmax(0, 1fr) auto; grid-template-areas: 'n s' 'b b'; gap: 2px var(--space-2); padding: 4px 0; font-size: var(--text-sm); --tone: var(--role-evaluation); }
.sx-areas .sx-share { grid-area: b; }

@media (max-width: 1180px) { .sx-space-main { grid-template-columns: minmax(260px, 360px) minmax(0, 1fr); } .sx-space-main > :last-child { grid-column: 1 / -1; }
  .sx-columns { grid-template-columns: repeat(3, minmax(0, 1fr)); } .sx-inspector-col { grid-column: 1 / -1; border-top: 1px solid var(--rule); } }
@media (max-width: 760px) { .sx-space-main { grid-template-columns: minmax(0, 1fr); } .sx-columns { grid-template-columns: minmax(0, 1fr); } .sx-col { border-right: 0; border-bottom: 1px solid var(--rule); } .sx-list { max-height: 300px; }
  .sx-house-grid { grid-template-columns: minmax(0, 1fr); } .sx-total-value { font-size: 28px; } }
@media (prefers-reduced-motion: reduce) { .sx-look[open] { animation: none; } .sx-arc { transition: none; } }
`;

/** Adopts the Store page's styles. */
export function adoptStoreStyles() {
  adopt('store', CSS);
}
