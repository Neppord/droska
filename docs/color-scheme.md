# droska Color Scheme — Twilight Darcula

The canonical color palette for `droska-web` is **Twilight Darcula**, defined in [crates/droska-web/styles.css](../crates/droska-web/styles.css). It combines warm plum-charcoal neutrals (`OKLCH` hue ~308°), a Darcula warm orange primary accent, an amethyst purple secondary accent, and Solarized-inspired equiluminant semantic and syntax accents.

## Inverted IDE Luminance Elevation

Surfaces follow an inverted elevation model in `+0.03L` steps (sunken chrome rails and inputs sit darkest, recessed side drawers sit in the middle, and the active center workspace sits brightest so focus stays on code and logs):

| Token | Value | Role |
| --- | --- | --- |
| `--bg-inset` | `#141117` | Sunken gutter rails, inputs, code/thinking insets |
| `--bg-panel` | `#1a161e` | Recessed side/perimeter drawers and secondary panels |
| `--bg-canvas` | `#221e26` | Lifted center workspace background (`html`, `body`, main view) |
| `--bg-elevated` | `#2b2630` | Buttons, raised cards, user messages, popovers |
| `--bg-hover` | `#342e3b` | Interactive hover states |
| `--bg-active` | `var(--p-plum)` (`#3e2b4b`) | Active drawer tab and selected state background |

## Base & Accent Swatches

| Token | Value | Role |
| --- | --- | --- |
| `--p-plum` | `#3e2b4b` | Active surface tint and plum accent base |
| `--p-purple` | `#b68cd9` | Amethyst purple secondary accent |
| `--p-orange` | `#e08c48` | Darcula warm orange primary accent |
| `--p-rose` | `#d96b7c` | Error and revert accent |
| `--p-emerald` | `#3a7d5c` | Success fill base |
| `--p-sky` | `#7ab0d6` | Function names and cool informational accent |
| `--p-olive` | `#848078` | Muted warm olive-gray (comments, subdued text) |
| `--p-amber` | `#e2b963` | Warnings, types, and headings |
| `--p-cream` | `#dfd8d2` | Halation-safe warm off-white primary text |

## Typography, Borders & Semantic Tokens

| Token | Value | Role |
| --- | --- | --- |
| `--text-primary` | `var(--p-cream)` (`#dfd8d2`) | Primary foreground text |
| `--text-secondary` | `#aba1a9` | Secondary labels and inactive content |
| `--text-muted` | `#8f848f` | Quiet metadata, inactive gutter tabs, placeholders |
| `--accent` | `var(--p-orange)` (`#e08c48`) | Active border indicators, focus rings, language badges |
| `--accent-soft` | `rgba(224, 140, 72, 0.16)` | Soft orange selection/hover wash |
| `--purple-soft` | `rgba(182, 140, 217, 0.16)` | Soft amethyst highlight wash |
| `--folder-color` | `#9a86ab` | Directory icons in the `Files` drawer |
| `--success` | `var(--p-emerald)` (`#3a7d5c`) | Success indicator fill |
| `--success-text` | `#7db882` | Success foreground text and syntax strings |
| `--warn-text` | `var(--p-amber)` (`#e2b963`) | Warning foreground text |
| `--warn-bg` | `rgba(226, 185, 99, 0.14)` | Warning background tint |
| `--error-text` | `var(--p-rose)` (`#d96b7c`) | Error foreground text |
| `--error-bg` | `rgba(217, 107, 124, 0.14)` | Error background tint |
| `--error-border` | `rgba(217, 107, 124, 0.42)` | Error border stroke |

Border tokens use warm plum-gray (`rgba(171, 161, 169, alpha)`) across four contrast tiers:

| Token | Value | Role |
| --- | --- | --- |
| `--border-hairline` | `rgba(171, 161, 169, 0.12)` | Quiet structural dividers between panes and rows |
| `--border-subtle` | `rgba(171, 161, 169, 0.20)` | Subtle internal rules and dashed insets |
| `--border-control` | `rgba(171, 161, 169, 0.30)` | Interactive control outlines (inputs, buttons) |
| `--border-strong` | `rgba(171, 161, 169, 0.48)` | Emphasized hover/focus control borders |

## Syntax Highlighting Roles

| Class | Color |
| --- | --- |
| `.tok-kw`, `.tok-tag` | `var(--p-orange)` (`#e08c48`) |
| `.tok-type`, `.tok-heading` | `var(--p-amber)` (`#e2b963`, `.tok-heading` weight `600`) |
| `.tok-fn` | `var(--p-sky)` (`#7ab0d6`) |
| `.tok-str` | `var(--success-text)` (`#7db882`) |
| `.tok-num`, `.tok-macro`, `.tok-attr`, `.tok-key` | `var(--p-purple)` (`#b68cd9`) |
| `.tok-comment` | `var(--p-olive)` (`#848078`, italic) |
| `.tok-op` | `rgba(223, 216, 210, 0.72)` |
| `.tok-punct` | `rgba(223, 216, 210, 0.56)` |

## Surface Texture & Geometry Grammar

- **`--chrome-grain`**: an ultra-damped `48×48` monochrome PNG noise pattern (`<= 2%` alpha) applied exclusively to **static chrome** (perimeter gutters and drawer surfaces) to soften flat dark fills. It must not be applied to scrolling code, transcript, or log surfaces.
- **Border-radius scale**:

| Token | Value | Usage |
| --- | --- | --- |
| `--radius-none` | `0px` | Structural panes, gutters, flush tabs, dividers |
| `--radius-tag` | `2px` | Inline status badges and tool pills |
| `--radius-ctrl` | `4px` | Push buttons, inputs, form controls |
| `--radius-float` | `6px` | Floating cards, message boxes, overlays |
