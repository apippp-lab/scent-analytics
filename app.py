"""
Streamlit App — Fragrance Note Similarity & Clustering
FYP - Muhammad Afif Akmal bin Nasruddin (2025385601)

Features:
  1. Dupe Finder      — find the most similar fragrances by scent DNA
  2. Scent Journey    — step-by-step path between two fragrances or two scent families
  3. Scent Map        — interactive 2D UMAP visualisation of all 24,063 fragrances
  4. Discover         — recommendation rows built from liked fragrances (likes stay in the browser)
"""

import datetime
import hashlib
import html
import inspect
import math
import re
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st
import streamlit.components.v1 as components
import numpy as np
import scipy.sparse as sp
import pandas as pd
from sklearn.preprocessing import normalize
import plotly.graph_objects as go

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title='Scent Analytics · Fragrance Matcher',
    page_icon='🧴',
    layout='wide',
)

# ─────────────────────────────────────────────
# DESIGN TOKENS
# ─────────────────────────────────────────────
BG, PANEL, RAISED = '#13100e', '#1b1714', '#231e1a'
LINE, LINE_SOFT = '#332b25', '#272019'
INK, MUTED, FAINT = '#f1e8dc', '#a39483', '#9a8c7c'
GOLD = '#d9b46c'
SANS = '-apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, Arial, sans-serif'

# One colour per K-Means scent family (8 clusters from step5_clustering.py)
FAMILY_COLORS = {
    'Citrus A': '#e8c15a',
    'Citrus B': '#6fb9b1',
    'Floral A': '#e28ba8',
    'Floral B': '#b48ae0',
    'Floral C': '#f2b38b',
    'Fruity'  : '#9fd36b',
    'Spicy'   : '#d8694a',
    'Woody'   : '#bf8a57',
}

# Radar axes: each Fragrantica main accord is grouped into one of six broad axes
ACCORD_AXES = {
    'Fresh' : ['citrus', 'fresh', 'green', 'aquatic', 'marine', 'ozonic', 'aromatic', 'herbal',
               'lavender', 'salty', 'mineral', 'camphor', 'conifer', 'anis', 'metallic', 'soapy'],
    'Floral': ['floral', 'white floral', 'rose', 'yellow floral', 'iris', 'violet', 'tuberose',
               'powdery', 'aldehydic'],
    'Fruity': ['fruity', 'tropical', 'cherry', 'champagne', 'wine'],
    'Sweet' : ['sweet', 'vanilla', 'caramel', 'honey', 'almond', 'cacao', 'coffee', 'chocolate',
               'nutty', 'lactonic', 'coconut', 'rum', 'gourmand', 'creamy', 'beeswax', 'coca-cola'],
    'Woody' : ['woody', 'earthy', 'mossy', 'oud', 'patchouli', 'leather', 'smoky', 'tobacco',
               'whiskey', 'cannabis', 'clay', 'sand'],
    'Warm'  : ['warm spicy', 'fresh spicy', 'soft spicy', 'spicy', 'cinnamon', 'amber', 'balsamic',
               'musky', 'animalic', 'oriental'],
}
ACCORD_TO_AXIS = {a: axis for axis, accs in ACCORD_AXES.items() for a in accs}
AXES = list(ACCORD_AXES)

# CSS selectors for the floating navigation bar: the radio itself, and the page-level slot that holds it
NAV = '[role="radiogroup"][aria-label="Navigate"]'
NAV_SLOT = f'[data-testid="stVerticalBlock"] > :has({NAV}):not([data-testid="stElementContainer"])'

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;1,500;1,600&family=JetBrains+Mono:wght@400;500&display=swap');

/* Dark liquid glass: frosted translucent panels over a slow warm glow; gold accent, serif display */
:root {{
  --bg:{BG}; --panel:{PANEL}; --raised:{RAISED}; --line:{LINE}; --line-soft:{LINE_SOFT};
  --ink:{INK}; --muted:{MUTED}; --faint:{FAINT}; --gold:{GOLD};
  --gold-soft:rgba(217,180,108,.13); --gold-line:rgba(217,180,108,.34);
  --f-display:"Cormorant Garamond",Georgia,serif;
  --f-body:-apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",system-ui,Roboto,"Helvetica Neue",Arial,sans-serif;
  --f-mono:"JetBrains Mono",ui-monospace,"SF Mono",Menlo,Consolas,monospace;

  /* Glass: dark enough that gold and white text stay well above WCAG AA */
  --glass:rgba(32,26,22,.62);
  --glass-strong:rgba(26,21,18,.74);
  --glass-hover:rgba(40,33,27,.70);
  --glass-chip:rgba(255,240,220,.06);
  --edge:rgba(255,240,220,.08);
  --edge-hi:inset 0 1px 0 rgba(255,244,230,.09);
  --shadow:0 18px 40px -18px rgba(0,0,0,.65), 0 2px 8px rgba(0,0,0,.18);
  --shadow-lift:0 26px 50px -20px rgba(0,0,0,.75), 0 4px 12px rgba(0,0,0,.22);
  --blur:blur(22px) saturate(150%);
  --r-lg:20px; --r-md:16px; --r-sm:12px;
  --ease:cubic-bezier(.2,.7,.2,1);
}}

/* App shell + ambient background (one fixed layer, so the glass has something to frost) */
.stApp {{
  color:var(--ink);
  background:
    radial-gradient(1100px 700px at 12% -10%, rgba(217,180,108,.13), transparent 60%),
    radial-gradient(900px 700px at 100% 35%, rgba(150,72,48,.12), transparent 60%),
    radial-gradient(800px 600px at 40% 110%, rgba(120,92,60,.12), transparent 60%),
    var(--bg);
  background-attachment:fixed;
}}
.stApp::before {{
  content:""; position:fixed; inset:-15%; z-index:0; pointer-events:none;
  background:
    radial-gradient(520px 420px at 30% 30%, rgba(217,180,108,.07), transparent 70%),
    radial-gradient(600px 480px at 75% 70%, rgba(190,110,70,.06), transparent 70%);
  animation:sa-drift 60s ease-in-out infinite alternate;
}}
@keyframes sa-drift {{ from {{ transform:translate3d(-3%,-2%,0) }} to {{ transform:translate3d(3%,2%,0) }} }}
[data-testid="stAppViewContainer"] {{ position:relative; z-index:1; background:transparent; }}
[data-testid="stMain"], [data-testid="stBottomBlockContainer"] {{ background:transparent; }}

html, body, .stApp, .stMarkdown, p, label, input, textarea, button {{ font-family:var(--f-body); -webkit-font-smoothing:antialiased; }}
#MainMenu, footer, [data-testid="stDecoration"] {{ display:none; }}
header[data-testid="stHeader"] {{ background:transparent; }}
.block-container {{ padding-top:3rem; padding-bottom:5rem; max-width:1240px; }}
h1, h2, h3, h4 {{ font-family:var(--f-display) !important; color:var(--ink) !important; }}
hr {{ border-color:var(--edge) !important; }}
code {{ color:var(--gold); background:var(--glass-chip); }}

/* Navigation: a floating frosted bar (blurred surface 1 of 3). The slot is fixed; the bar inside it sets the width.
   Desktop: docked left, collapsed to short labels; hovering widens it over the content.
   Mobile: docked to the bottom, icon above short label.
   Labels are "icon, words", with the words only shown when expanded in <em>. */
.stApp {{ --nav-x:20px; --nav-w:126px; --nav-open:236px; --nav-gap:4px; --nav-t:.28s; }}
{NAV_SLOT} {{ position:fixed; z-index:100; min-width:0; }}
{NAV_SLOT} :is([data-testid="stVerticalBlock"], [data-testid="stElementContainer"], [data-testid="stRadio"]) {{
  width:100% !important; max-width:none; animation:none !important; opacity:1 !important;   /* a fading or moving ancestor would break the blur */
}}
{NAV_SLOT} [data-testid="stWidgetLabel"] {{ display:none; }}
{NAV} {{
  --i:0; position:relative; display:flex; flex-wrap:nowrap; gap:var(--nav-gap); width:100%; padding:8px; box-sizing:border-box;
  background:var(--glass-strong); border:1px solid var(--edge); border-radius:26px;
  -webkit-backdrop-filter:blur(22px) saturate(180%); backdrop-filter:blur(22px) saturate(180%);
  box-shadow:inset 0 1px 0 rgba(255,244,230,.16), var(--shadow-lift);
  overflow:hidden;   /* the pill's overshoot presses against the edge instead of leaving the bar */
}}
{NAV}:has(> :nth-child(2) input:checked) {{ --i:1; }}
{NAV}:has(> :nth-child(3) input:checked) {{ --i:2; }}
{NAV}:has(> :nth-child(4) input:checked) {{ --i:3; }}
{NAV}:has(> :nth-child(5) input:checked) {{ --i:4; }}
/* The gold pill: one item in size, moved by whole items, so it tracks the bar at any width. It springs a
   little past its target, and is lit like glass: a bright sheen across the top and a soft inner glow. */
{NAV}::before {{
  content:""; position:absolute; border-radius:18px; pointer-events:none;
  background:
    linear-gradient(180deg,rgba(255,255,255,.58),rgba(255,255,255,.16) 46%,transparent 54%),
    radial-gradient(90% 70% at 50% 108%,rgba(255,236,190,.55),transparent 72%),
    linear-gradient(180deg,#e2c07c,var(--gold) 50%,#c89f52);
  box-shadow:inset 0 1px 0 rgba(255,255,255,.75), inset 0 0 10px rgba(255,243,214,.5), inset 0 -1px 1px rgba(110,74,20,.35),
    0 6px 16px -8px rgba(217,180,108,.6);
  transition:transform .42s cubic-bezier(.34,1.45,.5,1);
}}
{NAV} > * {{ position:relative; margin:0; padding:0; }}
{NAV} label {{
  display:flex; align-items:center; width:100%; margin:0; padding:0 12px; box-sizing:border-box;
  border-radius:18px; cursor:pointer; transition:background .2s var(--ease);
}}
{NAV} label > div {{ margin:0; padding:0; }}
{NAV} label > div:first-child:not(:has([data-testid="stMarkdownContainer"])),
{NAV} label > div > div:first-child:not([data-testid]) {{ display:none; }}
{NAV} label p {{
  display:flex; align-items:center; margin:0; white-space:nowrap; line-height:1.2;
  font-size:14px; font-weight:500; color:var(--muted); transition:color .2s var(--ease);
}}
{NAV} label p strong {{ flex:none; width:20px; font-size:17px; font-weight:400; line-height:1; text-align:center; }}
{NAV} label p em {{ font-style:normal; }}
{NAV} label:not(:has(input:checked)):hover {{ background:var(--glass-chip); }}
{NAV} label:hover p {{ color:var(--ink); }}
{NAV} label:has(input:checked) p {{ color:#1c140b; }}
{NAV} label[data-focus-visible] {{ outline:2px solid var(--ink); outline-offset:-3px; }}

@media (min-width:821px) {{
  [data-testid="stMain"] {{ padding-left:calc(var(--nav-x) + var(--nav-w) + 10px); }}   /* +10px: the wordmark is wider than the bar */
  .block-container {{ padding-left:2.25rem; }}
  {NAV_SLOT} {{ left:var(--nav-x); top:88px; width:fit-content !important; }}
  {NAV} {{ flex-direction:column; width:var(--nav-w); padding:7px; transition:width var(--nav-t) ease; }}
  {NAV} > * {{ flex:none; width:100%; }}
  {NAV} label {{ height:46px; padding:0 7px; }}
  {NAV} label p {{ font-size:15px; }}
  {NAV}::before {{ inset:7px 7px auto; height:46px; transform:translateY(calc(var(--i) * (100% + var(--nav-gap)))); }}
  {NAV} label p strong {{ margin-right:8px; }}
  {NAV} label p em {{
    display:block; overflow:hidden; max-width:0; opacity:0;
    transition:max-width var(--nav-t) ease, opacity var(--nav-t) ease, margin var(--nav-t) ease;
  }}
}}
@media (min-width:821px) and (hover:hover) and (pointer:fine) {{
  {NAV}:hover {{ width:var(--nav-open); }}
  {NAV}:hover label p em {{ max-width:9.5em; opacity:1; margin-left:.28em; }}
  {NAV}:hover > :nth-child(n+3) p strong + em {{ margin:0 .28em 0 0; }}
}}
@media (max-width:820px) {{
  .block-container {{ padding-bottom:calc(7.5rem + env(safe-area-inset-bottom, 0px)); }}
  {NAV_SLOT} {{ left:12px; right:12px; bottom:calc(12px + env(safe-area-inset-bottom, 0px)); width:auto !important; max-width:460px; margin-inline:auto; }}
  {NAV} {{ flex-direction:row; padding:6px; }}
  {NAV} > * {{ flex:1 1 0; min-width:0; }}
  {NAV}::before {{
    left:6px; top:6px; height:54px; width:calc((100% - 12px - 4 * var(--nav-gap)) / 5);
    transform:translateX(calc(var(--i) * (100% + var(--nav-gap))));
  }}
  {NAV} label {{ height:54px; justify-content:center; padding:0 4px; }}
  {NAV} label p {{ flex-direction:column; gap:5px; font-size:11.5px; }}
  {NAV} label p strong {{ font-size:19px; }}
  {NAV} label p em {{ display:none; }}
}}

/* Widgets */
[data-baseweb="select"] > div, [data-baseweb="input"] > div, .stTextInput input {{
  background:rgba(255,240,220,.045) !important; border-color:var(--edge) !important; border-radius:var(--r-sm) !important;
  transition:border-color .2s var(--ease), box-shadow .2s var(--ease);
}}
[data-baseweb="select"] > div:focus-within {{ border-color:var(--gold-line) !important; box-shadow:0 0 0 3px var(--gold-soft); }}
/* Open dropdown menus: Streamlit renders them in a portal as fixed panels, one per widget type.
   Same glass as the navigation bar (blurred surface; only one menu is ever open at a time).
   Streamlit places the panel with an inline transform: translate(x, y), so the panel must never
   get a transform animation or transition (it would draw at the window's corner until it ended).
   It opens instantly. */
[data-testid="stSelectboxDropdown"], [data-testid="stSelectboxVirtualDropdown"],
[data-testid="stMultiSelectDropdown"], [data-testid="stMultiSelectVirtualDropdown"] {{
  background:var(--glass-strong) !important;
  -webkit-backdrop-filter:var(--blur); backdrop-filter:var(--blur);
  border:1px solid var(--edge) !important; border-radius:var(--r-lg) !important;
  box-shadow:var(--edge-hi), var(--shadow-lift) !important;
  padding-block:6px; animation:none !important; transition:none !important;
}}
[data-testid$="Dropdown"] [role="listbox"] {{ scrollbar-width:thin; scrollbar-color:rgba(255,240,220,.18) transparent; }}
[data-testid$="Dropdown"] [role="option"] {{ padding:0 8px !important; }}
[data-testid$="Dropdown"] [role="option"] > [data-item-hl] {{
  border-radius:var(--r-sm); color:var(--ink); transition:background .15s var(--ease), color .15s var(--ease);
}}
[data-testid$="Dropdown"] [role="option"][data-focused] > [data-item-hl],
[data-testid$="Dropdown"] [role="option"][data-hovered] > [data-item-hl] {{
  background:linear-gradient(180deg,rgba(217,180,108,.17),rgba(217,180,108,.09)) !important;
  box-shadow:inset 0 0 0 1px rgba(217,180,108,.22);
}}
[data-testid$="Dropdown"] [role="option"][aria-selected="true"] > [data-item-hl] {{ color:var(--gold); }}
[data-baseweb="tag"] {{ background:var(--gold-soft) !important; border:1px solid var(--gold-line); border-radius:999px !important; }}
[data-baseweb="tag"] span {{ color:var(--gold) !important; }}
.stButton > button, .stDownloadButton > button {{
  background:var(--glass); border:1px solid var(--edge); color:var(--ink); border-radius:var(--r-sm);
  box-shadow:var(--edge-hi); font-weight:450;
  transition:transform .18s var(--ease), border-color .18s var(--ease), color .18s var(--ease), background .18s var(--ease);
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
  border-color:var(--gold-line); color:var(--gold); background:var(--glass-hover); transform:translateY(-1px);
}}

/* Search settings panel: frosted glass (blurred surface 2 of 3) */
[data-testid="stExpander"] details {{
  background:var(--glass); border:1px solid var(--edge); border-radius:var(--r-lg);
  -webkit-backdrop-filter:var(--blur); backdrop-filter:var(--blur);
  box-shadow:var(--edge-hi), var(--shadow); overflow:hidden;
  transition:border-color .2s var(--ease), box-shadow .2s var(--ease);
}}
[data-testid="stExpander"] details:hover {{ border-color:rgba(255,240,220,.13); }}
[data-testid="stExpander"] summary {{ padding:14px 20px; transition:color .2s var(--ease); }}
[data-testid="stExpander"] summary:hover {{ color:var(--gold); }}
[data-testid="stExpander"] details[open] > summary ~ * {{ animation:sa-reveal .22s var(--ease); }}
@keyframes sa-reveal {{ from {{ opacity:0; transform:translateY(-4px) }} to {{ opacity:1; transform:none }} }}
[data-testid="stWidgetLabel"] p {{ font-size:11px; letter-spacing:.12em; text-transform:uppercase; color:var(--faint); font-weight:550; }}

/* Charts sit in glass (no backdrop blur: keeps thousands of map points smooth) */
[data-testid="stPlotlyChart"] {{
  background:var(--glass); border:1px solid var(--edge); border-radius:var(--r-lg); padding:10px;
  box-shadow:var(--edge-hi), var(--shadow);
}}

/* ── Custom components ── */
.sa-brand {{ display:flex; align-items:center; gap:9px; }}
.sa-brand svg {{ flex:none; }}
.sa-brand h1 {{ margin:0 !important; padding:0 !important; font-size:20px !important; font-weight:500; color:var(--gold) !important; line-height:1; white-space:nowrap; }}
.sa-brand-sub {{ margin-top:7px; font-size:9.5px; letter-spacing:.18em; text-transform:uppercase; color:var(--faint); white-space:nowrap; }}
[data-testid="stElementContainer"]:has(.sa-brand, .sa-foot) {{ animation:none !important; }}   /* outside the page transitions */
@media (min-width:821px) {{
  [data-testid="stElementContainer"]:has(.sa-brand) {{ position:fixed; left:calc(var(--nav-x) + 4px); top:24px; width:auto !important; z-index:1; }}
}}
/* Stats footer: rendered before the page (so st.stop() cannot drop it) and ordered last */
[data-testid="stElementContainer"]:has(.sa-foot) {{ order:99; }}
.sa-foot {{ font-size:11.5px; color:var(--faint); line-height:1.7; padding-top:14px; margin-top:28px; border-top:1px solid var(--edge); }}
@media (max-width:820px) {{
  .sa-brand-sub {{ margin-bottom:24px; }}
  [data-testid="stElementContainer"]:has(.sa-foot) {{ display:none; }}
}}
.sa-foot b {{ color:var(--muted); font-weight:500; }}

.sa-head {{ display:flex; flex-direction:column; gap:10px; margin-bottom:30px; }}
.sa-eyebrow {{ font-size:11px; letter-spacing:.2em; text-transform:uppercase; color:var(--gold); font-weight:600; }}
.sa-title {{ margin:0; font-family:var(--f-display); font-weight:500; font-size:clamp(34px,4.2vw,50px); line-height:1.04; color:var(--ink); letter-spacing:-.005em; }}
.sa-sub {{ margin:0; color:var(--muted); max-width:64ch; font-size:15px; line-height:1.6; font-weight:400; }}
.sa-label {{ font-size:11px; letter-spacing:.14em; text-transform:uppercase; color:var(--faint); font-weight:600; }}
.sa-section {{ display:flex; justify-content:space-between; align-items:baseline; gap:12px; flex-wrap:wrap; margin:10px 0 16px; }}
.sa-section h3 {{ margin:0; font-family:var(--f-body) !important; font-size:11.5px; letter-spacing:.16em; text-transform:uppercase; color:var(--muted) !important; font-weight:600; }}
.sa-section span {{ font-size:12px; color:var(--faint); }}

/* Selection / summary card: frosted glass (blurred surface 3 of 3) */
.sa-card {{
  background:var(--glass); border:1px solid var(--edge); border-radius:var(--r-lg); padding:28px;
  -webkit-backdrop-filter:var(--blur); backdrop-filter:var(--blur);
  box-shadow:var(--edge-hi), var(--shadow);
}}
.sa-chips {{ display:flex; flex-wrap:wrap; gap:6px; }}
.sa-chip {{ display:inline-flex; align-items:center; padding:4px 11px; border-radius:999px; font-size:12px; border:1px solid var(--edge); background:var(--glass-chip); color:var(--ink); white-space:nowrap; }}
.sa-chip.shared {{ border-color:var(--gold-line); background:var(--gold-soft); color:var(--gold); }}
.sa-chip.dim {{ color:var(--faint); }}
.sa-tag {{ display:inline-flex; align-items:center; gap:5px; padding:3px 9px; border-radius:8px; font-family:var(--f-mono); font-size:11px; border:1px solid var(--edge); background:var(--glass-chip); color:var(--muted); white-space:nowrap; }}
.sa-tag.gold {{ color:var(--gold); border-color:var(--gold-line); background:var(--gold-soft); }}
.sa-fam {{ display:inline-flex; align-items:center; gap:7px; font-size:12.5px; color:var(--muted); white-space:nowrap; }}
.sa-dot {{ width:8px; height:8px; border-radius:50%; flex:none; display:inline-block; box-shadow:0 0 0 3px rgba(255,255,255,.04); }}

.sa-sel {{ display:flex; flex-direction:column; gap:24px; }}
.sa-sel-head {{ display:flex; justify-content:space-between; gap:16px; align-items:flex-start; }}
.sa-sel-brand {{ font-size:11.5px; letter-spacing:.18em; text-transform:uppercase; color:var(--muted); font-weight:500; }}
.sa-sel-name {{ margin:8px 0 0; font-family:var(--f-display); font-style:italic; font-weight:500; font-size:clamp(34px,3.8vw,44px); line-height:1.02; color:var(--ink); }}
.sa-meta {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-top:14px; }}
.sa-tier {{ display:grid; grid-template-columns:76px minmax(0,1fr); gap:14px; align-items:start; padding:10px 0; }}
.sa-tier:first-child {{ padding-top:0; }}
.sa-tier b {{ display:block; font-size:12px; color:var(--ink); font-weight:600; }}
.sa-tier small {{ font-size:11px; color:var(--faint); }}

/* Match cards: same glass look, no blur (many per page), gentle hover lift */
.sa-match {{
  display:grid; grid-template-columns:64px minmax(0,1fr); gap:20px; padding:22px 24px; margin-bottom:14px;
  background:var(--glass); border:1px solid var(--edge); border-radius:var(--r-lg);
  box-shadow:var(--edge-hi), var(--shadow);
  transition:transform .22s var(--ease), box-shadow .22s var(--ease), border-color .22s var(--ease), background .22s var(--ease);
}}
.sa-match:hover {{ transform:translateY(-2px); box-shadow:var(--edge-hi), var(--shadow-lift); border-color:rgba(255,240,220,.14); background:var(--glass-hover); }}
.sa-match.top {{ border-color:var(--gold-line); background:linear-gradient(135deg,rgba(217,180,108,.12),transparent 55%),var(--glass); }}
.sa-ring {{ position:relative; width:64px; height:64px; }}
.sa-ring svg {{ display:block; transform:rotate(-90deg); }}
.sa-ring span {{ position:absolute; inset:0; display:flex; align-items:center; justify-content:center; font-family:var(--f-mono); font-size:15px; font-weight:500; color:var(--ink); }}
.sa-ring small {{ font-size:9px; color:var(--faint); margin-left:1px; }}
.sa-m-body {{ min-width:0; display:flex; flex-direction:column; gap:9px; }}
.sa-m-top {{ display:flex; justify-content:space-between; gap:12px; align-items:flex-start; flex-wrap:wrap; }}
.sa-m-name {{ font-family:var(--f-display); font-weight:500; font-size:24px; line-height:1.05; color:var(--ink); }}
.sa-m-brand {{ font-size:12.5px; color:var(--muted); margin-top:2px; }}
.sa-m-why {{ font-size:12px; color:var(--faint); display:flex; flex-wrap:wrap; gap:6px 14px; align-items:center; }}
.sa-m-why b {{ color:var(--muted); font-weight:500; }}
.sa-rank {{ font-family:var(--f-mono); font-size:11px; color:var(--faint); }}

/* "Why this match?" inside result cards only */
.sa-match .sa-why-text {{ display:flex; flex-direction:column; gap:5px; margin-top:6px; padding-top:12px; border-top:1px solid var(--edge); }}
.sa-match .sa-why-text p {{ margin:0; font-size:13px; line-height:1.55; color:var(--muted); max-width:62ch; }}
.sa-match .sa-why {{ margin-top:4px; }}
.sa-match .sa-why summary {{
  display:inline-flex; align-items:center; gap:7px; cursor:pointer; list-style:none; user-select:none;
  font-size:12px; font-weight:500; color:var(--muted); padding:5px 12px 5px 10px; border-radius:999px;
  border:1px solid var(--edge); background:var(--glass-chip);
  transition:color .18s var(--ease), border-color .18s var(--ease), background .18s var(--ease);
}}
.sa-match .sa-why summary::-webkit-details-marker {{ display:none; }}
.sa-match .sa-why summary::before {{
  content:""; width:6px; height:6px; border-right:1.5px solid currentColor; border-bottom:1.5px solid currentColor;
  transform:rotate(-45deg); transition:transform .2s var(--ease); margin-right:1px;
}}
.sa-match .sa-why summary:hover {{ color:var(--gold); border-color:var(--gold-line); }}
.sa-match .sa-why summary:focus-visible {{ outline:2px solid var(--gold); outline-offset:2px; }}
.sa-match .sa-why[open] summary {{ color:var(--gold); border-color:var(--gold-line); background:var(--gold-soft); }}
.sa-match .sa-why[open] summary::before {{ transform:rotate(45deg) translate(-1px,-1px); }}
.sa-match .sa-why-body {{
  display:flex; flex-direction:column; gap:12px; margin-top:12px; padding:14px 16px;
  border-radius:var(--r-md); background:rgba(255,240,220,.03); border:1px solid var(--edge);
  animation:sa-reveal .2s var(--ease);
}}
.sa-match .sa-why-row {{ display:flex; flex-direction:column; align-items:flex-start; gap:7px; }}
.sa-match .sa-why-label {{ font-size:10.5px; letter-spacing:.14em; text-transform:uppercase; color:var(--faint); font-weight:600; }}
.sa-match .sa-why-label em {{ font-style:normal; font-family:var(--f-mono); letter-spacing:0; color:var(--muted); margin-left:4px; }}
.sa-match .sa-chip.only {{ background:transparent; color:var(--muted); border-color:rgba(255,240,220,.12); }}
.sa-match .sa-chip.only.theirs {{ border-style:dashed; }}

/* Journey */
.sa-bridge {{
  display:flex; flex-wrap:wrap; gap:12px 18px; align-items:center; padding:18px 22px; margin:6px 0 28px;
  border:1px solid var(--gold-line); border-radius:var(--r-lg);
  background:linear-gradient(90deg,rgba(217,180,108,.14),rgba(32,26,22,.55) 70%);
  box-shadow:var(--edge-hi), var(--shadow);
}}
.sa-bridge-text {{ display:flex; flex-direction:column; gap:3px; flex:1 1 240px; }}
.sa-bridge-text b {{ color:var(--gold); font-size:13px; font-weight:600; }}
.sa-bridge-text span {{ font-size:12.5px; color:var(--muted); }}
.sa-path-scroll {{ overflow-x:auto; padding:4px 2px 14px; margin-bottom:22px; }}
.sa-path {{ display:grid; grid-auto-flow:column; grid-auto-columns:minmax(200px,1fr); }}
.sa-step {{ display:flex; flex-direction:column; min-width:0; }}
.sa-node {{ position:relative; display:flex; align-items:center; justify-content:center; height:44px; }}
.sa-node::before {{ content:""; position:absolute; left:0; right:0; top:50%; height:2px; border-radius:2px; opacity:.85; background:linear-gradient(90deg,var(--from),var(--to)); }}
.sa-step:first-child .sa-node::before {{ left:50%; }}
.sa-step:last-child .sa-node::before {{ right:50%; }}
.sa-node span {{ position:relative; z-index:1; width:30px; height:30px; border-radius:50%; display:grid; place-items:center; font-family:var(--f-mono); font-size:12px; font-weight:500; background:var(--bg); border:2px solid var(--c); color:var(--ink); box-shadow:0 0 0 4px rgba(19,16,14,.6); }}
.sa-hop {{ position:absolute; right:-20px; top:2px; z-index:2; font-family:var(--f-mono); font-size:10px; color:var(--faint); background:var(--bg); padding:1px 6px; border-radius:999px; }}
.sa-step-card {{
  margin:12px 7px 0; padding:18px; display:flex; flex-direction:column; gap:12px; flex:1;
  background:var(--glass); border:1px solid var(--edge); border-radius:var(--r-md);
  box-shadow:var(--edge-hi), var(--shadow);
  transition:transform .22s var(--ease), box-shadow .22s var(--ease);
}}
.sa-step-card:hover {{ transform:translateY(-2px); box-shadow:var(--edge-hi), var(--shadow-lift); }}
.sa-step-card.ends {{ border-color:color-mix(in srgb, var(--c) 55%, transparent); }}
.sa-step-kind {{ font-size:10.5px; letter-spacing:.16em; text-transform:uppercase; color:var(--faint); font-weight:600; }}
.sa-step-name {{ font-family:var(--f-display); font-weight:500; font-size:22px; line-height:1.05; color:var(--ink); }}
.sa-step-brand {{ font-size:12px; color:var(--muted); margin-top:3px; }}

/* Map / families */
.sa-fam-grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(250px,1fr)); gap:14px; }}
.sa-fam-card {{
  background:var(--glass); border:1px solid var(--edge); border-radius:var(--r-md); padding:18px;
  display:flex; flex-direction:column; gap:11px; box-shadow:var(--edge-hi), var(--shadow);
  transition:transform .22s var(--ease), box-shadow .22s var(--ease);
}}
.sa-fam-card:hover {{ transform:translateY(-2px); box-shadow:var(--edge-hi), var(--shadow-lift); }}
.sa-fam-card .top {{ display:flex; justify-content:space-between; align-items:baseline; gap:8px; }}
.sa-fam-card b {{ font-size:14px; color:var(--ink); display:flex; align-items:center; gap:8px; font-weight:600; }}
.sa-fam-card .n {{ font-family:var(--f-mono); font-size:12px; color:var(--muted); }}
.sa-share {{ height:4px; border-radius:2px; background:rgba(255,240,220,.06); overflow:hidden; }}
.sa-share i {{ display:block; height:100%; border-radius:2px; }}
.sa-fam-card .eg {{ font-size:12px; color:var(--faint); }}
.sa-fam-card .eg em {{ color:var(--muted); font-style:normal; }}
.sa-stats {{ display:flex; justify-content:space-between; font-family:var(--f-mono); font-size:12px; color:var(--faint); padding-top:14px; margin-top:6px; }}

/* Like / save heart. The likes bridge sets aria-pressed from this browser's saved likes. */
.sa-like {{
  position:relative; z-index:2; flex:none; display:inline-grid; place-items:center; width:34px; height:34px; padding:0; cursor:pointer;
  border-radius:50%; border:1px solid var(--edge); background:var(--glass-chip); color:var(--muted);
  transition:color .18s var(--ease), border-color .18s var(--ease), background .18s var(--ease), transform .18s var(--ease);
}}
.sa-like::after {{ content:""; position:absolute; inset:-5px; border-radius:50%; }}   /* 44px touch target */
.sa-like svg {{ width:16px; height:16px; fill:none; stroke:currentColor; stroke-width:1.8; stroke-linejoin:round; pointer-events:none; }}
.sa-like:hover {{ color:var(--gold); border-color:var(--gold-line); }}
.sa-like:active {{ transform:scale(.88); }}
.sa-like[aria-pressed="true"] {{ color:var(--gold); border-color:var(--gold-line); background:var(--gold-soft); }}
.sa-like[aria-pressed="true"] svg {{ fill:currentColor; }}
.sa-like:focus-visible, .sa-btn:focus-visible, .sa-arrow:focus-visible {{ outline:2px solid var(--gold); outline-offset:2px; }}
.sa-like-line {{ display:flex; justify-content:space-between; align-items:flex-start; gap:8px; }}
.sa-like-line > :first-child {{ min-width:0; }}
[data-testid="stElementContainer"]:has(iframe[title$="sa_likes"]) {{ display:none; }}

/* Discover: scent of the day, Scent DNA, and horizontally swiped rows */
.sa-btn {{
  position:relative; padding:10px 18px; white-space:nowrap; border-radius:var(--r-sm); border:1px solid var(--gold-line); background:var(--gold-soft);
  color:var(--gold); font-size:14px; font-weight:550; cursor:pointer; transition:background .18s var(--ease), transform .18s var(--ease);
}}
.sa-btn:hover {{ background:rgba(217,180,108,.22); transform:translateY(-1px); }}
.sa-day {{ display:grid; grid-template-columns:minmax(0,190px) minmax(0,1fr); gap:32px; align-items:center; margin-bottom:22px; }}
.sa-day-art svg {{ display:block; width:100%; height:auto; border-radius:18px; box-shadow:var(--shadow); }}
.sa-day-info {{ display:flex; flex-direction:column; align-items:flex-start; gap:14px; min-width:0; }}
.sa-day-info .sa-sel-name {{ margin:6px 0 0; overflow-wrap:anywhere; }}
.sa-day-info p {{ margin:0; font-size:15px; line-height:1.6; color:var(--muted); max-width:56ch; }}
.sa-day-acts {{ display:flex; align-items:center; gap:14px; }}
.sa-dna {{ display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:28px 40px; margin-bottom:34px; }}
.sa-dna-head {{ grid-column:1 / -1; display:flex; flex-direction:column; gap:8px; }}
.sa-dna-head b {{ font-family:var(--f-display); font-weight:500; font-size:30px; line-height:1.1; color:var(--ink); }}
.sa-dna-head p {{ margin:0; font-size:14px; line-height:1.6; color:var(--muted); }}
.sa-dna-col {{ display:flex; flex-direction:column; gap:12px; min-width:0; }}
.sa-dna-bar {{ display:grid; grid-template-columns:56px minmax(0,1fr) 40px; gap:12px; align-items:center; font-size:13px; color:var(--ink); }}
.sa-dna-bar .sa-share {{ height:8px; border-radius:4px; }}
.sa-dna-bar .sa-share i {{ border-radius:4px; }}
.sa-dna-bar em {{ font-style:normal; font-family:var(--f-mono); font-size:12px; color:var(--muted); text-align:right; }}
.sa-row {{ min-width:0; margin-bottom:26px; }}
.sa-row-head {{ display:flex; justify-content:space-between; align-items:flex-end; gap:16px; margin-bottom:12px; }}
.sa-row-head > div:first-child {{ min-width:0; }}
.sa-row-head h3 {{ margin:0; padding:0; font-size:27px; font-weight:500; line-height:1.12; overflow-wrap:anywhere; }}
.sa-row-head h3 em {{ color:var(--gold); }}
.sa-row-head p {{ margin:4px 0 0; font-size:12.5px; color:var(--faint); }}
.sa-arrows {{ display:flex; align-items:center; gap:8px; flex:none; }}
.sa-arrow {{
  width:36px; height:36px; padding:0; display:grid; place-items:center; border-radius:50%; cursor:pointer;
  border:1px solid var(--edge); background:var(--glass); color:var(--ink); box-shadow:var(--edge-hi);
  transition:color .18s var(--ease), border-color .18s var(--ease), opacity .18s var(--ease);
}}
.sa-arrow svg {{ width:16px; height:16px; fill:none; stroke:currentColor; stroke-width:1.8; stroke-linecap:round; stroke-linejoin:round; }}
.sa-arrow:hover {{ color:var(--gold); border-color:var(--gold-line); }}
.sa-arrow:disabled {{ opacity:.35; cursor:default; color:var(--ink); border-color:var(--edge); }}
.sa-scroller {{
  display:flex; gap:14px; overflow-x:auto; overscroll-behavior-x:contain; scroll-snap-type:x mandatory; scroll-padding-left:4px;
  padding:4px 4px 16px; border-radius:var(--r-md); scrollbar-width:thin; scrollbar-color:rgba(255,240,220,.18) transparent;
}}
.sa-scroller:focus-visible {{ outline:2px solid var(--gold); outline-offset:2px; }}
.sa-rc {{
  position:relative; flex:0 0 176px; min-width:0; scroll-snap-align:start; box-sizing:border-box; padding:10px 10px 14px;
  display:flex; flex-direction:column; gap:10px;
  background:var(--glass); border:1px solid var(--edge); border-radius:var(--r-md); box-shadow:var(--edge-hi), var(--shadow);
  transition:transform .22s var(--ease), border-color .22s var(--ease), background .22s var(--ease);
}}
.sa-rc:hover {{ transform:translateY(-2px); border-color:var(--gold-line); background:var(--glass-hover); }}
.sa-rc:has(.sa-rc-open:focus-visible) {{ outline:2px solid var(--gold); outline-offset:2px; }}
.sa-rc-art svg {{ display:block; width:100%; height:auto; border-radius:12px; }}
.sa-rc .sa-like {{ position:absolute; top:16px; right:16px; background:rgba(19,16,14,.62); border-color:rgba(255,240,220,.16); color:var(--ink); }}
.sa-rc .sa-like[aria-pressed="true"] {{ color:var(--gold); border-color:var(--gold-line); }}
.sa-rc-open {{ padding:0; border:0; background:none; text-align:left; cursor:pointer; outline:none; color:var(--ink);
              font-family:var(--f-display); font-weight:500; font-size:20px; line-height:1.08; }}
.sa-rc-open span {{ display:-webkit-box; -webkit-box-orient:vertical; -webkit-line-clamp:2; overflow:hidden; overflow-wrap:anywhere; }}
.sa-rc-open::after {{ content:""; position:absolute; inset:0; border-radius:inherit; }}   /* the whole card opens its matches */
.sa-rc-brand {{ font-size:12px; color:var(--muted); margin-top:4px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.sa-rc .sa-tag {{ align-self:flex-start; margin-top:auto; }}
@media (max-width:760px) {{
  .sa-day {{ grid-template-columns:minmax(0,104px) minmax(0,1fr); gap:18px; padding:20px; align-items:start; }}
  .sa-day-info .sa-sel-name {{ font-size:30px; }}
  .sa-dna {{ grid-template-columns:minmax(0,1fr); padding:22px; }}
  .sa-row-head h3 {{ font-size:24px; }}
  .sa-rc {{ flex-basis:152px; }}
}}

/* ── Motion & polish (all of it is switched off under prefers-reduced-motion, below) ── */
@property --n {{ syntax:'<integer>'; inherits:false; initial-value:0; }}
:root {{ interpolate-size:allow-keywords; --enter:.28s; --stagger:50ms; }}
@keyframes sa-enter {{ from {{ opacity:0; transform:translateY(8px) }} to {{ opacity:1; transform:none }} }}
@keyframes sa-fade  {{ from {{ opacity:0 }} to {{ opacity:1 }} }}
@keyframes sa-arc   {{ from {{ stroke-dasharray:0 999 }} }}
@keyframes sa-count {{ from {{ --n:0 }} }}
@keyframes sa-shimmer {{ from {{ background-position:150% 0 }} to {{ background-position:-50% 0 }} }}

/* Page switch: header, panels and charts fade in as each page mounts (backwards fill keeps hover working afterwards) */
.sa-head {{ animation:sa-fade .3s var(--ease) backwards; }}
/* (Charts are deliberately not animated: every Plotly panel here plots thousands of map points.) */
.sa-card, .sa-bridge, .sa-empty {{ animation:sa-enter var(--enter) var(--ease) backwards; }}

/* Result cards: staggered entrance; --i is the card's position in the list */
.sa-match {{ position:relative; animation:sa-enter var(--enter) var(--ease) backwards;
            animation-delay:calc(min(var(--i, 0), 9) * var(--stagger)); }}
.sa-step-card, .sa-fam-card {{ animation:sa-enter var(--enter) var(--ease) backwards; }}
.sa-step:nth-child(2) .sa-step-card, .sa-fam-card:nth-child(2) {{ animation-delay:50ms; }}
.sa-step:nth-child(3) .sa-step-card, .sa-fam-card:nth-child(3) {{ animation-delay:100ms; }}
.sa-step:nth-child(4) .sa-step-card, .sa-fam-card:nth-child(4) {{ animation-delay:150ms; }}
.sa-step:nth-child(5) .sa-step-card, .sa-fam-card:nth-child(5) {{ animation-delay:200ms; }}
.sa-step:nth-child(n+6) .sa-step-card, .sa-fam-card:nth-child(n+6) {{ animation-delay:250ms; }}

/* Match % gauge: ring draws and number counts up from 0, starting as its card lands.
   A gentler ease-out than --ease, so the whole numbers tick up evenly (at most +3 or +4 a frame)
   instead of racing at the start and stalling on the last few digits. Ring and number share it. */
.sa-ring {{ --count-ease:cubic-bezier(.5,1,.89,1); }}
.sa-ring .sa-arc {{ animation:sa-arc .8s var(--count-ease) backwards; animation-delay:calc(min(var(--i, 0), 9) * var(--stagger) + 120ms); }}
.sa-ring .sa-num {{ font-style:normal; font-size:0; --n:var(--to); counter-reset:n var(--n);
                   animation:sa-count .8s var(--count-ease) backwards; animation-delay:calc(min(var(--i, 0), 9) * var(--stagger) + 120ms); }}
.sa-ring .sa-num::before {{ content:counter(n); content:counter(n) / ""; font-size:15px; }}

/* Note pills: soft glow on hover */
.sa-chip {{ transition:border-color .18s var(--ease), color .18s var(--ease), background .18s var(--ease), box-shadow .18s var(--ease); }}
.sa-chip:not(.dim):hover {{ border-color:var(--gold-line); color:var(--ink); box-shadow:0 0 14px -2px rgba(217,180,108,.28); }}
.sa-chip.shared:hover {{ background:rgba(217,180,108,.22); color:#f3d79c; }}

/* Generated scent visual: card toggle + detail panel */
.sa-match .sa-visual {{ margin-top:2px; }}
.sa-match .sa-visual summary {{
  display:inline-flex; align-items:center; gap:8px; cursor:pointer; list-style:none; user-select:none;
  font-size:12px; font-weight:500; color:var(--muted); padding:5px 12px 5px 6px; border-radius:999px;
  border:1px solid var(--edge); background:var(--glass-chip);
  transition:color .18s var(--ease), border-color .18s var(--ease), background .18s var(--ease);
}}
.sa-match .sa-visual summary::-webkit-details-marker {{ display:none; }}
.sa-match .sa-visual summary:hover, .sa-match .sa-visual[open] summary {{ color:var(--gold); border-color:var(--gold-line); }}
.sa-match .sa-visual[open] summary {{ background:var(--gold-soft); }}
.sa-match .sa-visual summary:focus-visible {{ outline:2px solid var(--gold); outline-offset:2px; }}
.sa-swatch {{ display:inline-flex; }}
.sa-swatch i {{ width:14px; height:14px; border-radius:50%; border:1.5px solid rgba(20,16,13,.9); margin-left:-5px; }}
.sa-swatch i:first-child {{ margin-left:0; }}
.sa-match .sa-visual .sa-vis {{ margin-top:12px; padding:16px; border-radius:var(--r-md); background:rgba(255,240,220,.03); border:1px solid var(--edge); }}
.sa-vis {{ display:grid; grid-template-columns:minmax(160px,220px) minmax(0,1fr); gap:22px; align-items:start; }}
.sa-vis-art .sa-vis-svg {{ display:block; width:100%; height:auto; border-radius:18px; box-shadow:var(--shadow); }}
.sa-vis-info {{ display:flex; flex-direction:column; gap:14px; min-width:0; }}
.sa-vis-name {{ font-family:var(--f-display); font-style:italic; font-weight:500; font-size:30px; line-height:1.05; color:var(--ink); margin-top:-6px; }}
.sa-vis-info .sa-meta {{ margin-top:-4px; }}
.sa-chip.sa-acc {{ gap:7px; }}
.sa-vis-label {{ font-size:10.5px; letter-spacing:.14em; text-transform:uppercase; color:var(--faint); font-weight:600; }}
.sa-vis-note {{ font-size:11.5px; color:var(--faint); }}
/* Inside a result card the panel is narrower: smaller picture, smaller name */
.sa-match .sa-vis {{ grid-template-columns:132px minmax(0,1fr); gap:16px; }}
.sa-match .sa-vis-name {{ font-size:23px; margin-top:-4px; }}
.sa-match .sa-vis .sa-tier {{ grid-template-columns:52px minmax(0,1fr); gap:10px; }}
/* Stacked: visual on top, details below. The map's detail follows the screen; inside a match card it follows
   the card's own width (cards are also narrow beside another column) and spans the space under the score ring. */
@media (max-width:760px) {{ .sa-vis {{ grid-template-columns:minmax(0,1fr); }} .sa-vis-art {{ width:100%; max-width:320px; margin-inline:auto; }} }}
.sa-m-body:has(> .sa-visual) {{ container:sa-m-body / inline-size; }}
@container sa-m-body (max-width:400px) {{
  .sa-match .sa-visual {{ margin-left:-84px; }}   /* ring 64px + gap 20px */
  .sa-match .sa-visual summary {{ margin-left:84px; }}
  .sa-match .sa-vis {{ grid-template-columns:minmax(0,1fr); gap:20px; }}
  .sa-match .sa-vis-art {{ width:100%; max-width:320px; margin-inline:auto; }}
}}

/* Smooth expand / collapse (Search settings, layer panel, note breakdown); instant where unsupported */
[data-testid="stExpander"] details::details-content, .sa-match .sa-why::details-content, .sa-match .sa-visual::details-content {{
  block-size:0; overflow:clip;
  transition:block-size .26s var(--ease), content-visibility .26s var(--ease) allow-discrete;
}}
[data-testid="stExpander"] details[open]::details-content, .sa-match .sa-why[open]::details-content,
.sa-match .sa-visual[open]::details-content {{ block-size:auto; }}

/* Loading: skeleton cards while a search computes, and a shimmer over results that are being replaced */
.sa-skel {{ display:grid; grid-template-columns:minmax(0,5fr) minmax(0,6fr); gap:2rem; }}
.sa-skel-col {{ display:flex; flex-direction:column; gap:14px; }}
.sa-skel-card {{ display:grid; grid-template-columns:64px minmax(0,1fr); gap:20px; padding:22px 24px; border-radius:var(--r-lg);
                background:var(--glass); border:1px solid var(--edge); box-shadow:var(--edge-hi), var(--shadow); }}
.sa-skel-card.tall {{ grid-template-columns:minmax(0,1fr); min-height:300px; align-content:start; }}
.sa-skel-lines {{ display:flex; flex-direction:column; gap:10px; }}
.sa-skel i {{ display:block; height:12px; border-radius:999px; }}
.sa-skel i, .sa-skel .disc {{
  background:linear-gradient(90deg, rgba(255,240,220,.05) 25%, rgba(255,240,220,.12) 50%, rgba(255,240,220,.05) 75%);
  background-size:200% 100%; animation:sa-shimmer 1.3s linear infinite;
}}
.sa-skel .disc {{ width:64px; height:64px; border-radius:50%; }}
[data-stale="true"] .sa-match::after {{
  content:""; position:absolute; inset:0; border-radius:inherit; pointer-events:none;
  background:linear-gradient(100deg, transparent 30%, rgba(255,240,220,.07) 50%, transparent 70%);
  background-size:200% 100%; animation:sa-shimmer 1.2s linear infinite;
}}

/* Empty state */
.sa-empty {{ display:flex; align-items:center; gap:18px; padding:22px 24px; border-radius:var(--r-lg);
            background:var(--glass); border:1px dashed rgba(217,180,108,.28); box-shadow:var(--edge-hi); max-width:640px; }}
.sa-empty svg {{ flex:none; }}
.sa-empty b {{ display:block; font-family:var(--f-display); font-weight:500; font-size:22px; color:var(--ink); line-height:1.1; }}
.sa-empty span {{ display:block; margin-top:4px; font-size:13.5px; color:var(--gold); }}
@media (max-width:760px) {{ .sa-skel {{ grid-template-columns:minmax(0,1fr); }} .sa-skel-col:first-child {{ display:none; }} }}

/* ── Page & view transitions (CSS only: Streamlit strips scripts, so no View Transitions API) ──
   Each page header carries data-page. Every element on the page gets a page-specific animation
   name, so when the new header arrives the name changes and the content cross-fades in, even
   where Streamlit reuses the old element. Reruns inside a page keep the name: nothing replays.
   Elements that hold a Plotly chart (the scent maps) are excluded, panel and points alike.
   Frosted surfaces (.sa-card, the expanders) fade themselves rather than their wrapper: a fading
   ancestor would switch their backdrop blur off until the fade ended. */
@keyframes sa-page-fys     {{ from {{ opacity:0; transform:translateY(6px) scale(.992) }} to {{ opacity:1; transform:none }} }}
@keyframes sa-page-dupe    {{ from {{ opacity:0; transform:translateY(6px) scale(.992) }} to {{ opacity:1; transform:none }} }}
@keyframes sa-page-journey {{ from {{ opacity:0; transform:translateY(6px) scale(.992) }} to {{ opacity:1; transform:none }} }}
@keyframes sa-page-map     {{ from {{ opacity:0; transform:translateY(6px) scale(.992) }} to {{ opacity:1; transform:none }} }}
@keyframes sa-page-discover {{ from {{ opacity:0; transform:translateY(6px) scale(.992) }} to {{ opacity:1; transform:none }} }}
[data-testid="stMain"] :is([data-testid="stElementContainer"]:not(:has([data-testid="stPlotlyChart"], .sa-card)):not([data-testid="stExpander"] *), [data-testid="stExpander"] details, .sa-card:not(:has(> .sa-vis))) {{
  animation-duration:.3s; animation-timing-function:var(--ease); animation-fill-mode:backwards;
}}
[data-testid="stMain"]:has(.sa-head[data-page="fys"]) :is([data-testid="stElementContainer"]:not(:has([data-testid="stPlotlyChart"], .sa-card)):not([data-testid="stExpander"] *), [data-testid="stExpander"] details, .sa-card:not(:has(> .sa-vis))) {{ animation-name:sa-page-fys; }}
[data-testid="stMain"]:has(.sa-head[data-page="dupe"]) :is([data-testid="stElementContainer"]:not(:has([data-testid="stPlotlyChart"], .sa-card)):not([data-testid="stExpander"] *), [data-testid="stExpander"] details, .sa-card:not(:has(> .sa-vis))) {{ animation-name:sa-page-dupe; }}
[data-testid="stMain"]:has(.sa-head[data-page="journey"]) :is([data-testid="stElementContainer"]:not(:has([data-testid="stPlotlyChart"], .sa-card)):not([data-testid="stExpander"] *), [data-testid="stExpander"] details, .sa-card:not(:has(> .sa-vis))) {{ animation-name:sa-page-journey; }}
[data-testid="stMain"]:has(.sa-head[data-page="map"]) :is([data-testid="stElementContainer"]:not(:has([data-testid="stPlotlyChart"], .sa-card)):not([data-testid="stExpander"] *), [data-testid="stExpander"] details, .sa-card:not(:has(> .sa-vis))) {{ animation-name:sa-page-map; }}
[data-testid="stMain"]:has(.sa-head[data-page="discover"]) :is([data-testid="stElementContainer"]:not(:has([data-testid="stPlotlyChart"], .sa-card)):not([data-testid="stExpander"] *), [data-testid="stExpander"] details, .sa-card:not(:has(> .sa-vis))) {{ animation-name:sa-page-discover; }}

/* Sub-tabs (the mode radio on Find Your Scent and Scent Journey): the header carries the chosen mode,
   so switching it cross-fades everything below the radio while the header and radio stay put */
@keyframes sa-sub-0 {{ from {{ opacity:0; transform:translateY(4px) }} to {{ opacity:1; transform:none }} }}
@keyframes sa-sub-1 {{ from {{ opacity:0; transform:translateY(4px) }} to {{ opacity:1; transform:none }} }}
[data-testid="stMain"]:has(.sa-head[data-mode="0"]) [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(> [data-testid="stRadio"]) ~ :is([data-testid="stElementContainer"]:not(:has([data-testid="stPlotlyChart"], .sa-card)):not([data-testid="stExpander"] *), [data-testid="stExpander"] details, .sa-card:not(:has(> .sa-vis))),
[data-testid="stMain"]:has(.sa-head[data-mode="0"]) [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(> [data-testid="stRadio"]) ~ * :is([data-testid="stElementContainer"]:not(:has([data-testid="stPlotlyChart"], .sa-card)):not([data-testid="stExpander"] *), [data-testid="stExpander"] details, .sa-card:not(:has(> .sa-vis))) {{ animation-name:sa-sub-0; }}
[data-testid="stMain"]:has(.sa-head[data-mode="1"]) [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(> [data-testid="stRadio"]) ~ :is([data-testid="stElementContainer"]:not(:has([data-testid="stPlotlyChart"], .sa-card)):not([data-testid="stExpander"] *), [data-testid="stExpander"] details, .sa-card:not(:has(> .sa-vis))),
[data-testid="stMain"]:has(.sa-head[data-mode="1"]) [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(> [data-testid="stRadio"]) ~ * :is([data-testid="stElementContainer"]:not(:has([data-testid="stPlotlyChart"], .sa-card)):not([data-testid="stExpander"] *), [data-testid="stExpander"] details, .sa-card:not(:has(> .sa-vis))) {{ animation-name:sa-sub-1; }}

/* Opening a fragrance's detail (scent visual in a card, or a clicked map dot): fade + slight scale-in,
   with the generated artwork settling in just after */
@keyframes sa-detail {{ from {{ opacity:0; transform:translateY(6px) scale(.985) }} to {{ opacity:1; transform:none }} }}
@keyframes sa-art    {{ from {{ opacity:0; transform:scale(.97) }} to {{ opacity:1; transform:none }} }}
.sa-match .sa-visual[open] .sa-vis {{ animation:sa-detail .3s var(--ease) backwards; }}
.sa-card:has(> .sa-vis) {{ animation-name:sa-detail; animation-duration:.32s; }}
.sa-visual[open] .sa-vis-art, .sa-card > .sa-vis .sa-vis-art {{ animation:sa-art .35s var(--ease) backwards; animation-delay:80ms; }}

/* Radar gauges: the profile inflates from a small shape at the centre out to its real vertices, its fill and
   glow fading in on the way, and the vertices pop in as the outline settles. About 0.75s in all. */
@keyframes sa-radar {{ from {{ opacity:0; transform:scale(.06) }} 50% {{ opacity:1 }} to {{ opacity:1; transform:none }} }}
.sa-radar-shape {{ transform-box:view-box; transform-origin:50% 50%; vector-effect:non-scaling-stroke;
                  animation:sa-radar .7s cubic-bezier(.25,.6,.3,1) backwards; animation-delay:var(--d, 0ms); }}
@keyframes sa-pop {{ from {{ opacity:0; transform:scale(0) }} to {{ opacity:1; transform:none }} }}
.sa-radar-pt {{ transform-box:fill-box; transform-origin:50% 50%; animation:sa-pop .24s var(--ease) backwards;
               animation-delay:calc(var(--d, 0ms) + 380ms + var(--k, 0) * 26ms); }}
.sa-radar-glow {{ opacity:.3; transition:opacity .35s var(--ease); }}
/* Faux 3D: a slight perspective lean. On phones that allow it without a prompt, the scroll script nudges
   --rx / --ry a few degrees with the device's tilt. Hovering brightens and lifts the chart a touch.
   .calm (the small Scent Journey charts) only gets the entrance. */
.sa-radar {{ --rx:7deg; --ry:0deg; transform:perspective(640px) rotateX(var(--rx)) rotateY(var(--ry));
            transition:transform .4s var(--ease); }}
@media (hover:hover) and (pointer:fine) {{
  .sa-radar:not(.calm):hover {{ transform:perspective(640px) rotateX(var(--rx)) rotateY(var(--ry)) scale(1.04); }}
  .sa-radar:not(.calm):hover .sa-radar-glow {{ opacity:.6; }}
}}

/* Bars: family share bars fill from 0 to their value, after their card lands */
@keyframes sa-bar {{ from {{ clip-path:inset(0 100% 0 0) }} to {{ clip-path:inset(0 0 0 0) }} }}
.sa-share i {{ animation:sa-bar .6s var(--ease) backwards; animation-delay:calc(var(--d, 0ms) + 120ms); }}
.sa-step:nth-child(2), .sa-fam-card:nth-child(2) {{ --d:50ms; }}
.sa-step:nth-child(3), .sa-fam-card:nth-child(3) {{ --d:100ms; }}
.sa-step:nth-child(4), .sa-fam-card:nth-child(4) {{ --d:150ms; }}
.sa-step:nth-child(5), .sa-fam-card:nth-child(5) {{ --d:200ms; }}
.sa-step:nth-child(n+6), .sa-fam-card:nth-child(n+6) {{ --d:250ms; }}

/* Scent-map clustering switch: the legend cross-fades to the new groups (the plotted points never animate).
   .sa-stats carries the chosen algorithm, so switching changes the animation name and replays it. */
@keyframes sa-legend-a {{ from {{ opacity:0 }} to {{ opacity:1 }} }}
@keyframes sa-legend-b {{ from {{ opacity:0 }} to {{ opacity:1 }} }}
.js-plotly-plot .legend .traces {{ animation:sa-fade .3s var(--ease) backwards; }}
[data-testid="stMain"]:has(.sa-stats[data-color="family"]) .js-plotly-plot .legend .traces {{ animation-name:sa-legend-a; animation-delay:60ms; }}
[data-testid="stMain"]:has(.sa-stats[data-color="dbscan"]) .js-plotly-plot .legend .traces {{ animation-name:sa-legend-b; animation-delay:60ms; }}

/* Scroll-triggered gauges: once the scroll script below is running (it adds .sa-io to <html>), each
   match-% ring, radar and share bar holds its animation paused at the start (empty / 0) and only
   plays, with its usual delay and easing, when the script marks it data-seen on entering the
   viewport. Without the script nothing is paused and they animate on load as before. */
.sa-io :is(.sa-ring .sa-arc, .sa-ring .sa-num, .sa-radar-shape, .sa-radar-pt, .sa-share i) {{ animation-play-state:paused; }}
.sa-io :is(.sa-ring[data-seen] .sa-arc, .sa-ring[data-seen] .sa-num, svg[data-seen] .sa-radar-shape, svg[data-seen] .sa-radar-pt,
           .sa-share[data-seen] i) {{ animation-play-state:running; }}
/* The script's own element takes no space */
[data-testid="stElementContainer"]:has(.sa-js) {{ display:none; }}

/* Fallbacks: no backdrop-filter support, or the viewer asked for less transparency / motion */
@supports not ((backdrop-filter:blur(1px)) or (-webkit-backdrop-filter:blur(1px))) {{
  {NAV}, [data-testid="stExpander"] details, .sa-card {{ background:#1d1815; }}
  [data-testid$="Dropdown"] {{ background:#1d1815 !important; }}
}}
@media (prefers-reduced-transparency: reduce) {{
  :root {{ --glass:#1f1a16; --glass-strong:#1a1613; --glass-hover:#252019; }}
  {NAV}, [data-testid="stExpander"] details, .sa-card,
  [data-testid$="Dropdown"] {{ -webkit-backdrop-filter:none; backdrop-filter:none; }}
}}
@media (prefers-reduced-motion: reduce) {{
  .stApp::before {{ animation:none; }}
  *, *::before, *::after {{ transition:none !important; animation:none !important; }}
  [data-stale="true"] .sa-match::after {{ display:none; }}
}}
</style>
""", unsafe_allow_html=True)


# Starts the gauge animations as each gauge scrolls into view (see .sa-io in the CSS above).
# Each ring, radar and bar is observed once and marked data-seen the first time half of it is
# visible. New gauges from reruns and page switches are picked up by a MutationObserver that
# ignores changes inside Plotly charts, so the scent map's hover updates cost nothing.
# Keep '<' followed by a letter or digit out of the script, comments included: st.html would drop it.
SCROLL_GAUGES_JS = """
<span class="sa-js" hidden></span><script>
(function () {
  var W = %s, D = W.document;
  if (W !== window && window.frameElement) {   // component fallback: hide this iframe's slot
    var slot = window.frameElement.closest('[data-testid="stElementContainer"]');
    if (slot) slot.style.display = 'none';
  }
  if (W.__saScrollGaugesV4 || !('IntersectionObserver' in W)) return;
  W.__saScrollGaugesV4 = true;
  var io = new W.IntersectionObserver(function (entries) {
    entries.forEach(function (e) {
      if (e.isIntersecting) { e.target.setAttribute('data-seen', ''); io.unobserve(e.target); }
    });
  }, {threshold: 0.5});
  function watch(el) {
    if (el && !el.hasAttribute('data-sa-obs')) { el.setAttribute('data-sa-obs', ''); io.observe(el); }
  }
  var vio = null, radars = new WeakSet();   // vio: visible-radar tracker for device tilt (set below)
  function scan() {
    if (vio) D.querySelectorAll('svg.sa-radar:not(.calm)').forEach(function (r) {
      if (!radars.has(r)) { radars.add(r); vio.observe(r); }
    });
    D.querySelectorAll('.sa-ring, .sa-share').forEach(watch);
    D.querySelectorAll('.sa-radar-shape').forEach(function (p) { watch(p.ownerSVGElement); });
  }
  var queued = false;
  function queue() {
    if (queued) return;
    queued = true;
    W.requestAnimationFrame(function () { queued = false; scan(); });
  }
  new W.MutationObserver(function (records) {
    for (var i = 0; i < records.length; i++) {
      var t = records[i].target;
      if (!(t.closest && t.closest('.js-plotly-plot'))) { queue(); return; }
    }
  }).observe(D.body, {childList: true, subtree: true});
  D.documentElement.classList.add('sa-io');
  scan();

  // Radar tilt: a few degrees with the phone's tilt, on the large charts only and never under reduced
  // motion. It never asks for permission, so it works where none is needed (not iOS), and its rest
  // position slowly follows how the phone is held, so the chart settles back to level.
  var calm = W.matchMedia('(prefers-reduced-motion: reduce)');
  function tilt(svg, x, y) {        // x, y in -0.5..0.5
    svg.style.setProperty('--rx', (7 - y * 6).toFixed(2) + 'deg');
    svg.style.setProperty('--ry', (x * 6).toFixed(2) + 'deg');
  }

  var DOE = W.DeviceOrientationEvent;
  if (DOE && W.matchMedia('(pointer: coarse)').matches) {   // never asks: iOS just sends no events
    var visible = new Set(), rest = null, last = null, frame = false;
    vio = new W.IntersectionObserver(function (entries) {
      entries.forEach(function (e) { if (e.isIntersecting) visible.add(e.target); else visible.delete(e.target); });
    });
    scan();
    function clamp(v) { return Math.max(-0.5, Math.min(0.5, v)); }
    W.addEventListener('deviceorientation', function (e) {
      if (calm.matches || e.beta == null || e.gamma == null) return;
      if (!rest) rest = {b: e.beta, g: e.gamma};
      rest.b += (e.beta - rest.b) * 0.02; rest.g += (e.gamma - rest.g) * 0.02;
      last = {x: clamp((e.gamma - rest.g) / 40), y: clamp((e.beta - rest.b) / 40)};
      if (frame) return;
      frame = true;
      W.requestAnimationFrame(function () {
        frame = false;
        visible.forEach(function (s) { if (s.isConnected) tilt(s, last.x, last.y); else visible.delete(s); });
      });
    }, {passive: true});
  }
})();
</script>"""
if 'unsafe_allow_javascript' in inspect.signature(st.html).parameters:
    st.html(SCROLL_GAUGES_JS % 'window', unsafe_allow_javascript=True)
else:   # older Streamlit: a zero-height component iframe that runs the script against the app page
    components.html(SCROLL_GAUGES_JS % 'window.parent', height=0)


SKELETON_HTML = (
    '<div class="sa-skel" aria-hidden="true">'
    '<div class="sa-skel-col"><div class="sa-skel-card tall"><div class="sa-skel-lines">'
    '<i style="width:30%"></i><i style="width:65%;height:26px"></i><i style="width:45%"></i><i style="width:90%"></i><i style="width:80%"></i>'
    '</div></div></div><div class="sa-skel-col">'
    + ''.join('<div class="sa-skel-card"><div class="disc"></div><div class="sa-skel-lines">'
              '<i style="width:55%;height:18px"></i><i style="width:30%"></i><i style="width:85%"></i></div></div>' for _ in range(3))
    + '</div></div>')


def render(markup):
    """Render HTML through st.markdown. Lines are stripped so Markdown never
    turns indented HTML into a code block."""
    st.markdown(''.join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


def show_chart(fig, **kwargs):
    """Full-width Plotly chart; `width='stretch'` replaced use_container_width in Streamlit 1.46."""
    major, minor = (int(x) for x in st.__version__.split('.')[:2])
    if (major, minor) >= (1, 46):
        return st.plotly_chart(fig, width='stretch', **kwargs)
    return st.plotly_chart(fig, use_container_width=True, **kwargs)


def esc(text):
    return html.escape(str(text))


# ─────────────────────────────────────────────
# DATA LOADING (cached)
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner='Loading fragrance database...')
def load_data():
    # The (24063 × 1649) matrix is 99.4% zeros, so it is stored and kept sparse:
    # 389 KB on disk instead of 155 MB, and small enough for free cloud hosting.
    try:
        X = sp.load_npz('fragrance_feature_matrix_sparse.npz').tocsr()
    except FileNotFoundError:
        X = sp.csr_matrix(np.load('fragrance_feature_matrix.npy'))
    df = pd.read_csv('fragrance_umap.csv')
    vocab = pd.read_csv('note_vocabulary.csv')['note'].tolist()
    X_norm = normalize(X, norm='l2')
    X_bin  = (X > 0).astype(np.float32)                    # pre-binarised for Jaccard
    bin_sz = np.asarray(X_bin.sum(axis=1)).ravel()

    # Several fragrances share a name (e.g. "Sauvage" by Dior and by others),
    # so every lookup is by row index and the label includes the brand.
    df['Label'] = df['Perfume Name'] + ' · ' + df['Brand']
    df['Year']  = df['Year'].astype('Int64')
    df['Accords'] = df[[f'Main Accord {i}' for i in range(1, 6)]].apply(
        lambda r: [a for a in r if isinstance(a, str)], axis=1)
    return X, X_norm, X_bin, bin_sz, df, np.array(vocab)

X, X_norm, X_bin, bin_sz, df, note_arr = load_data()

# Options sorted by popularity so well-known fragrances come first while typing
ORDER = df.sort_values('Rating Count', ascending=False).index.tolist()
FAMILIES = sorted(df['KMeans_Scent_Family'].unique())


def default_index(name, brand):
    hit = df[(df['Perfume Name'] == name) & (df['Brand'] == brand)]
    return int(hit.index[0]) if len(hit) else ORDER[0]


def fam_color(fam):
    return FAMILY_COLORS.get(fam, '#888888')


def notes_of(i):
    """Standardised note set for row i (from the encoded feature matrix)."""
    return set(note_arr[X[i].indices])


def split_notes(cell):
    if not isinstance(cell, str) or not cell.strip():
        return []
    return [n.strip() for n in cell.split(',') if n.strip()]


def accord_profile(i):
    """0–10 score per radar axis, from the ranked Main Accords 1–5 (weights 5..1)."""
    score = dict.fromkeys(AXES, 0.0)
    for rank, acc in enumerate(df.at[i, 'Accords']):
        axis = ACCORD_TO_AXIS.get(acc)
        if axis:
            score[axis] += 5 - rank
    return [min(10.0, score[a] * 2) for a in AXES]


@st.cache_data
def family_summary():
    rows = []
    for fam in FAMILIES:
        sub = df[df['KMeans_Scent_Family'] == fam]
        accs = pd.Series([a for lst in sub['Accords'] for a in lst[:3]]).value_counts()
        famous = sub.sort_values('Rating Count', ascending=False)['Perfume Name'].head(3).tolist()
        rows.append(dict(family=fam, count=len(sub), accords=accs.index[:3].tolist(), examples=famous))
    return rows

# ─────────────────────────────────────────────
# SIMILARITY HELPERS
# ─────────────────────────────────────────────
# Fixed weights for every search: Similarity = 0.90 × Cosine + 0.10 × Jaccard
COSINE_WEIGHT = 0.9
JACCARD_WEIGHT = 1 - COSINE_WEIGHT
SIMILARITY_FORMULA = f'Similarity = {COSINE_WEIGHT:.2f} × Cosine + {JACCARD_WEIGHT:.2f} × Jaccard'


def score_query(q):
    """
    Score one query note vector against every fragrance.
    `q` is a 1 × 1,649 sparse row: an existing fragrance (Dupe Finder) or a vector
    built from chosen notes or a brand (Find Your Scent). Same engine either way:
      Cosine   on the weighted vectors (L2-normalised)
      Jaccard  on the binarised vectors (note present / absent)
      Combined = 0.90 × Cosine + 0.10 × Jaccard   (COSINE_WEIGHT, JACCARD_WEIGHT)
    Returns three arrays with one value per fragrance.
    """
    q = sp.csr_matrix(q, dtype=np.float32)
    cos = (X_norm @ normalize(q, norm='l2').T).toarray().ravel()
    q_bin = (q > 0).astype(np.float32)
    inter = (X_bin @ q_bin.T).toarray().ravel()
    union = q_bin.sum() + bin_sz - inter
    union[union == 0] = 1
    jac = inter / union
    return cos, jac, COSINE_WEIGHT * cos + JACCARD_WEIGHT * jac


def rank_matches(q, q_notes, top_n=10, exclude=None):
    """Top-N fragrances for query vector `q`. `exclude` is a boolean mask of rows to leave out;
    `q_notes` is the query's note set, used for the shared-note pills."""
    cos, jac, combined = score_query(q)
    if exclude is not None:
        combined[exclude] = -1
    top_idx = np.argsort(combined)[::-1][:top_n]

    rows = []
    for rank, i in enumerate(top_idx, 1):
        shared = sorted(q_notes & notes_of(i))
        rows.append({
            'Rank'          : rank,
            'idx'           : int(i),
            'Perfume Name'  : df.at[i, 'Perfume Name'],
            'Brand'         : df.at[i, 'Brand'],
            'Gender'        : df.at[i, 'Gender'],
            'Scent Family'  : df.at[i, 'KMeans_Scent_Family'],
            'Cosine'        : round(float(cos[i]), 3),
            'Jaccard'       : round(float(jac[i]), 3),
            'Combined'      : round(float(combined[i]), 3),
            'Shared Count'  : len(shared),
            'Shared Notes'  : ', '.join(shared) or '—',
        })
    return pd.DataFrame(rows)


def find_similar(idx, top_n=10, exclude_brand=True, same_gender=False):
    exclude = np.zeros(len(df), bool)
    exclude[idx] = True
    if exclude_brand:
        exclude |= (df['Brand'] == df.at[idx, 'Brand']).values
    if same_gender:
        exclude |= (df['Gender'] != df.at[idx, 'Gender']).values
    q_notes = notes_of(idx)
    return rank_matches(X[idx], q_notes, top_n, exclude), len(q_notes)

# ─────────────────────────────────────────────
# FIND YOUR SCENT HELPERS
# ─────────────────────────────────────────────
NOTE_IDX = {n: j for j, n in enumerate(note_arr)}
LAYER_WEIGHTS = {'Top': 0.5, 'Heart': 0.3, 'Base': 0.2}     # same weights as step3_preprocessing.py

# "Prefer well-known fragrances": only suggest fragrances with at least this many ratings.
# Rating Count stands in for popularity; it also drops obscure and discontinued ones in practice.
WELL_KNOWN_MIN_RATINGS = 500

# One-tap note sets for beginners (all names exist in note_vocabulary.csv)
STARTER_VIBES = {
    'Fresh & Clean': ['bergamot', 'lemon', 'mint', 'sea notes'],
    'Sweet & Cosy' : ['vanilla', 'tonka', 'caramel', 'musk'],
    'Woody & Warm' : ['sandalwood', 'cedar', 'amber', 'patchouli'],
    'Floral'       : ['rose', 'jasmine', 'peony', 'lily of the valley'],
    'Spicy'        : ['pink pepper', 'cardamom', 'cinnamon', 'saffron'],
    'Fruity'       : ['pear', 'peach', 'raspberry', 'black currant'],
}

# Notes ordered by how many fragrances use them, so common notes come first while typing
NOTE_OPTIONS = note_arr[np.argsort(-np.asarray(X_bin.sum(axis=0)).ravel(), kind='stable')].tolist()


def related_notes(note):
    """The note plus every vocabulary note containing it as a whole word, so avoiding
    'oud' also avoids 'agarwood (oud)', 'cambodian oud' and the other oud variants."""
    pattern = re.compile(rf'\b{re.escape(note)}\b')
    return [n for n in note_arr if pattern.search(n)]


def notes_query(layers):
    """Query vector from chosen notes: each note gets its layer weight (Top 0.5, Heart 0.3, Base 0.2)."""
    q = np.zeros(len(note_arr), np.float32)
    for note, layer in layers.items():
        q[NOTE_IDX[note]] = LAYER_WEIGHTS[layer]
    return sp.csr_matrix(q)


def brand_profile(brand):
    """
    A brand's average note vector, cut down to its signature notes. A large brand's
    average touches hundreds of notes, which would make Jaccard near zero for every
    fragrance, so only the k strongest notes are kept, where k is the brand's
    average number of notes per fragrance.
    """
    rows = np.where(df['Brand'].values == brand)[0]
    mean = np.asarray(X[rows].mean(axis=0)).ravel()
    k = max(1, int(round(bin_sz[rows].mean())))
    keep = np.argsort(-mean, kind='stable')[:k]
    keep = keep[mean[keep] > 0]
    q = np.zeros_like(mean, dtype=np.float32)
    q[keep] = mean[keep]
    return sp.csr_matrix(q), rows, note_arr[keep].tolist()


@st.cache_resource(show_spinner=False)
def accord_tables():
    """Radar values for every fragrance, and for every note the average radar of
    the fragrances that contain it (used to draw a radar for a set of notes)."""
    P = np.array([accord_profile(i) for i in range(len(df))], dtype=np.float32)
    counts = np.maximum(np.asarray(X_bin.sum(axis=0)).ravel(), 1)
    note_P = np.asarray(X_bin.T @ P) / counts[:, None]
    return P, note_P


def notes_radar(q):
    """
    Implied radar for a note query. Averaging over thousands of fragrances pulls every
    axis towards the dataset average, so each axis shows how much more common that
    accord is among fragrances with these notes than across the whole dataset,
    scaled so the strongest axis is 10.
    """
    P, note_P = accord_tables()
    w = q.toarray().ravel()
    lift = (w / w.sum()) @ note_P / np.maximum(P.mean(axis=0), 1e-6)
    return (lift / lift.max() * 10).tolist()

# ─────────────────────────────────────────────
# SCENT JOURNEY HELPERS
# ─────────────────────────────────────────────
UMAP = df[['UMAP_X', 'UMAP_Y']].values


def family_anchor(fam):
    """A well-known fragrance that sits near the centre of a scent family on the map."""
    members = np.where(df['KMeans_Scent_Family'].values == fam)[0]
    centre = UMAP[members].mean(axis=0)
    near = members[np.argsort(np.linalg.norm(UMAP[members] - centre, axis=1))[:300]]
    return int(near[np.argmax(df['Rating Count'].values[near])])


def scent_journey(si, ei, steps=5, prefer_popular=True):
    """
    Find a gradual path between two fragrances by hopping through
    intermediate fragrances that bridge the scent gap.
    Algorithm: at each step aim for the point that splits the remaining
    UMAP distance evenly, then take the nearest unvisited fragrance there.
    With prefer_popular, take the most-rated of the 12 nearest instead,
    so the stops are fragrances people are likely to know.
    """
    end_pos = UMAP[ei]
    visited = {si, ei}
    journey = [si]
    current = si
    for step in range(steps - 2):
        cur_pos = UMAP[current]
        target  = cur_pos + (end_pos - cur_pos) * (1 / (steps - 1 - step))
        dists = np.linalg.norm(UMAP - target, axis=1)
        dists[list(visited)] = np.inf
        if prefer_popular:
            near = np.argpartition(dists, 12)[:12]
            next_idx = int(near[np.argmax(df['Rating Count'].values[near])])
        else:
            next_idx = int(np.argmin(dists))
        visited.add(next_idx)
        journey.append(next_idx)
        current = next_idx
    journey.append(ei)
    return journey

# ─────────────────────────────────────────────
# SVG / HTML COMPONENTS
# ─────────────────────────────────────────────
def radar_svg(vals, color, size=132, ghost=None, calm=False):
    """Hexagon radar of 0–10 scores per accord group. `calm` leaves out the hover and tilt effects."""
    c, R, n = size / 2, size / 2 - 24, len(vals)

    def pt(v, i, r=R):
        a = -math.pi / 2 + i * 2 * math.pi / n
        return c + math.cos(a) * r * v / 10, c + math.sin(a) * r * v / 10

    def poly(vs):
        return ' '.join(f'{x:.1f},{y:.1f}' for x, y in (pt(v, i) for i, v in enumerate(vs)))

    g = ''.join(f'<polygon points="{poly([lvl] * n)}" fill="none" stroke="{LINE}" stroke-width="1"/>'
                for lvl in (3.33, 6.66, 10))
    for i in range(n):
        x, y = pt(10, i)
        lx, ly = pt(12.8, i)
        g += f'<line x1="{c}" y1="{c}" x2="{x:.1f}" y2="{y:.1f}" stroke="#2a231e"/>'
        g += (f'<text x="{lx:.1f}" y="{ly:.1f}" fill="#8b7d6f" font-size="9" text-anchor="middle" '
              f'dominant-baseline="middle" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif">{AXES[i]}</text>')
    if ghost is not None:
        g += f'<polygon class="sa-radar-shape" points="{poly(ghost)}" fill="none" stroke="{MUTED}" stroke-dasharray="3 3" stroke-width="1"/>'
    # Faux depth, in the chart's own colour: a fill that is richer at the top and fades lower down,
    # a soft shadow beneath, and a faint cream gloss over the top half. Ids are unique per chart.
    u = 'rd' + hashlib.md5(f'{vals}{color}{size}{ghost}'.encode()).hexdigest()[:8]
    g = (f'<defs><linearGradient id="{u}f" x1="0" y1="0" x2="0" y2="1">'
         f'<stop offset="0" stop-color="{color}" stop-opacity=".5"/><stop offset="1" stop-color="{color}" stop-opacity=".14"/></linearGradient>'
         f'<linearGradient id="{u}g" x1="0" y1="0" x2="0" y2="1">'
         f'<stop offset="0" stop-color="#fff0dc" stop-opacity=".26"/><stop offset=".55" stop-color="#fff0dc" stop-opacity="0"/></linearGradient>'
         f'<filter id="{u}s" x="-25%" y="-25%" width="150%" height="160%">'
         f'<feDropShadow dx="0" dy="4" stdDeviation="3.5" flood-color="#000" flood-opacity=".55"/></filter>'
         f'<filter id="{u}b" x="-40%" y="-40%" width="180%" height="180%"><feGaussianBlur stdDeviation="5"/></filter></defs>') + g
    g += (f'<g class="sa-radar-glow" filter="url(#{u}b)"><polygon class="sa-radar-shape" points="{poly(vals)}" '
          f'fill="{color}"/></g>')
    g += (f'<g filter="url(#{u}s)"><polygon class="sa-radar-shape" points="{poly(vals)}" fill="url(#{u}f)" stroke="{color}" '
          f'stroke-width="1.6" stroke-linejoin="round"/></g>'
          f'<polygon class="sa-radar-shape" points="{poly(vals)}" fill="url(#{u}g)"/>')
    g += ''.join(f'<circle class="sa-radar-pt" style="--k:{i}" cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{color}" '
                 f'stroke="{BG}" stroke-width="1.2"/>' for i, (x, y) in enumerate(pt(v, i) for i, v in enumerate(vals)))
    cls = 'sa-radar calm' if calm else 'sa-radar'
    return (f'<svg class="{cls}" width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
            f'style="display:block;margin:0 auto;max-width:100%">{g}</svg>')


def ring_svg(p, size=64):
    r = size / 2 - 5
    circ = 2 * math.pi * r
    p = max(0.0, min(1.0, p))
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
            f'<circle cx="{size/2}" cy="{size/2}" r="{r}" fill="none" stroke="#2c2520" stroke-width="5"/>'
            f'<circle class="sa-arc" cx="{size/2}" cy="{size/2}" r="{r}" fill="none" stroke="{GOLD}" stroke-width="5" '
            f'stroke-linecap="round" stroke-dasharray="{circ*p:.1f} {circ:.1f}"/></svg>')


def fam_tag(fam):
    return f'<span class="sa-fam"><i class="sa-dot" style="background:{fam_color(fam)}"></i>{esc(fam)}</span>'


def chips(items, cls=''):
    return '<div class="sa-chips">' + ''.join(f'<span class="sa-chip {cls}">{esc(n)}</span>' for n in items) + '</div>'


PAGE_KEYS = {'Find Your Scent': 'fys', 'Dupe Finder': 'dupe',
             'Scent Journey Navigator': 'journey', 'Interactive Scent Map': 'map', 'Discover': 'discover'}


def page_header(eyebrow, title, sub, mode=None):
    # data-page / data-mode only drive the CSS page and sub-tab transitions
    mode_attr = '' if mode is None else f' data-mode="{mode}"'
    render(f"""
    <div class="sa-head" data-page="{PAGE_KEYS.get(eyebrow, 'page')}"{mode_attr}>
      <span class="sa-eyebrow">{esc(eyebrow)}</span>
      <h2 class="sa-title">{esc(title)}</h2>
      <p class="sa-sub">{esc(sub)}</p>
    </div>""")


def like_button(i):
    """Heart that likes / saves fragrance i. The likes bridge handles the click and the pressed state."""
    return (f'<button type="button" class="sa-like" data-like="{int(i)}" aria-pressed="false" '
            f'aria-label="Like {esc(df.at[i, "Label"])}">'
            '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 20.5 4.2 12.8a5 5 0 0 1 7.1-7.1l.7.7.7-.7a5 5 0 0 1 7.1 7.1Z"/></svg></button>')


def selection_card(i):
    row = df.loc[i]
    fam = row['KMeans_Scent_Family']
    year = '' if pd.isna(row['Year']) else f'<span class="sa-tag">{row["Year"]}</span>'

    def tier(name, sub, cell):
        notes = split_notes(cell)
        body = chips([n.title() for n in notes]) if notes else '<span class="sa-chip dim">Not listed</span>'
        return f'<div class="sa-tier"><div><b>{name}</b><small>{sub}</small></div>{body}</div>'

    render(f"""
    <div class="sa-card sa-sel">
      <div class="sa-sel-head">
        <div>
          <div class="sa-sel-brand">{esc(row['Brand'])}</div>
          <div class="sa-sel-name">{esc(row['Perfume Name'])}</div>
          <div class="sa-meta">
            <span class="sa-tag">{esc(row['Gender'].title())}</span>{year}
            <span class="sa-tag gold">★ {row['Rating']:.2f}</span>
            <span class="sa-m-why">{row['Rating Count']:,} ratings · {esc(row['Country'])}</span>
          </div>
        </div>
        {radar_svg(accord_profile(i), fam_color(fam))}
      </div>
      <div class="sa-like-line" style="align-items:center">{fam_tag(fam)}{like_button(i)}</div>
      <div>
        {tier('Top', 'first 15 min', row['Top Notes'])}
        {tier('Heart', '2–4 hours', row['Middle Notes'])}
        {tier('Base', 'drydown', row['Base Notes'])}
      </div>
      <div style="display:flex;flex-direction:column;gap:8px">
        <span class="sa-label">Main accords, strongest first</span>
        {chips([a.title() for a in row['Accords']])}
      </div>
    </div>""")


def query_card(eyebrow, title, meta, radar_vals, tiers, footer_label, footer_items, family=None):
    """Summary card for a query that isn't one fragrance (chosen notes or a brand profile).
    Uses the same layout and classes as selection_card."""
    tiers_html = ''.join(
        f'<div class="sa-tier"><div><b>{esc(name)}</b><small>{esc(sub)}</small></div>'
        f'{chips([n.title() for n in notes])}</div>'
        for name, sub, notes in tiers if notes)
    footer = ''
    if footer_items:
        footer = (f'<div style="display:flex;flex-direction:column;gap:8px">'
                  f'<span class="sa-label">{esc(footer_label)}</span>{chips(footer_items)}</div>')
    render(f"""
    <div class="sa-card sa-sel">
      <div class="sa-sel-head">
        <div>
          <div class="sa-sel-brand">{esc(eyebrow)}</div>
          <div class="sa-sel-name">{esc(title)}</div>
          <div class="sa-meta">{meta}</div>
        </div>
        {radar_svg(radar_vals, fam_color(family) if family else GOLD)}
      </div>
      {f'<div>{fam_tag(family)}</div>' if family else ''}
      <div>{tiers_html}</div>
      {footer}
    </div>""")


# Plain-language explanation for result cards: a fixed template over existing data, so it is
# deterministic, offline and reproducible (no model or network call).
ACCORD_WORDS = {
    'citrus': 'citrusy', 'amber': 'ambery', 'rose': 'rosy', 'leather': 'leathery', 'smoky': 'smoky',
    'warm spicy': 'warm-spicy', 'fresh spicy': 'fresh-spicy', 'soft spicy': 'softly spicy',
    'white floral': 'white-floral', 'yellow floral': 'yellow-floral', 'musky': 'musky',
    'aquatic': 'aquatic', 'marine': 'marine', 'ozonic': 'airy', 'lactonic': 'milky', 'nutty': 'nutty',
    'herbal': 'herbal', 'mossy': 'mossy', 'earthy': 'earthy', 'balsamic': 'balsamic', 'salty': 'salty',
    'tropical': 'tropical', 'animalic': 'animalic', 'aldehydic': 'aldehydic', 'gourmand': 'gourmand',
}
# Wording per query type: (how the sentence names the query, breakdown label)
WHY_CONTEXT = {
    'pick':  ('your pick', 'Only in your pick'),
    'notes': ('your notes', 'Only in your notes'),
    'brand': ("the brand's signature notes", 'Only in the brand profile'),
}


def _a(word):
    return ('an ' if word[0] in 'aeiou' else 'a ') + word


def _join(items):
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + ' and ' + items[-1]


def match_sentence(i, shared, n_query, kind):
    """One or two sentences: the match's character from its ranked Main Accords, then the shared notes."""
    accords = [ACCORD_WORDS.get(a, a) for a in df.at[i, 'Accords'][:3]]
    if len(accords) >= 3:
        character = f'Built from its main accords, it is {_a(accords[0])}, {accords[1]} scent with {_a(accords[2])} side.'
    elif accords:
        character = f'Built from its main accords, it is {_a(" and ".join(accords))} scent.'
    else:
        character = ''
    names = [n.title() for n in shared]
    listed = _join(names[:4] + ([f'{len(names) - 4} more'] if len(names) > 4 else [])) if names else ''
    if not shared:
        reason = f'It shares no exact notes with {WHY_CONTEXT[kind][0]}; its overall note profile is what scores as similar.'
    elif kind == 'notes':
        reason = (f'It contains all {n_query} of your notes: {listed}.' if len(shared) == n_query
                  else f'It contains {len(shared)} of your {n_query} notes: {listed}.')
    elif kind == 'brand':
        reason = f"It shares {len(shared)} of the brand's {n_query} signature notes: {listed}."
    else:
        reason = f'It is close to your pick because they share {len(shared)} notes: {listed}.' if len(shared) > 1 \
            else f'It is close to your pick through one shared note: {listed}.'
    return f'{character} {reason}'.strip()


def why_this_match(q_notes, i, kind='pick'):
    """'Why this match?': a plain-language sentence, then a collapsed note breakdown (set logic only)."""
    theirs = notes_of(i)
    shared = sorted(q_notes & theirs)
    groups = [('Shared notes', 'shared', shared),
              (WHY_CONTEXT[kind][1], 'only', sorted(q_notes - theirs)),
              ('Only in this match', 'only theirs', sorted(theirs - q_notes))]
    rows = ''.join(
        f'<div class="sa-why-row"><span class="sa-why-label">{label} <em>{len(notes)}</em></span>'
        + (chips([n.title() for n in notes], cls) if notes else '<span class="sa-chip dim">None</span>')
        + '</div>'
        for label, cls, notes in groups)
    return (f'<div class="sa-why-text"><span class="sa-why-label">Why this match?</span>'
            f'<p>{esc(match_sentence(i, shared, len(q_notes), kind))}</p></div>'
            f'<details class="sa-why"><summary>Note breakdown</summary><div class="sa-why-body">{rows}</div></details>')


# ─────────────────────────────────────────────
# GENERATED SCENT VISUAL
# A perfume bottle on a gradient coloured by the fragrance's top Main Accords.
# Built locally as SVG: no photos, no external images. Colours come only from the
# accords; a stable hash of the name picks the bottle shape and gradient angle so
# fragrances with the same accords still look different, and each always looks the same.
# ─────────────────────────────────────────────
ACCORD_COLORS = {
    # woody / earthy
    'woody': '#9a6a43', 'earthy': '#7d5f3f', 'mossy': '#6f7b4a', 'oud': '#6a412c', 'patchouli': '#7f5537',
    'leather': '#7a4c33', 'smoky': '#7a706a', 'tobacco': '#8e5b33', 'whiskey': '#a8682c', 'cannabis': '#5f7d4a',
    # floral
    'floral': '#e391b0', 'white floral': '#f2c6d6', 'rose': '#d9667f', 'yellow floral': '#e9c46a',
    'iris': '#a99bd6', 'violet': '#8e7cc3', 'tuberose': '#f0cfdc', 'powdery': '#dcc3dc', 'aldehydic': '#e6e2f0',
    # citrus / fresh
    'citrus': '#f2d14b', 'fresh': '#7fd1c7', 'aquatic': '#4fb3c8', 'marine': '#3d8fb2', 'ozonic': '#a8d8e8',
    'green': '#6fbf73', 'herbal': '#8fae6b', 'aromatic': '#94ae8f', 'lavender': '#9d90d8', 'salty': '#b6ccd4',
    'mineral': '#9aa6ad', 'metallic': '#a7adb3', 'camphor': '#a9d3c2', 'conifer': '#4f7f5a', 'anis': '#c9c48f',
    'soapy': '#cfe3e8',
    # sweet / gourmand
    'sweet': '#e8a85c', 'vanilla': '#e9c08a', 'caramel': '#c98a4b', 'honey': '#e0a83a', 'gourmand': '#d29a5a',
    'almond': '#e6cfa5', 'coconut': '#efe4cf', 'cacao': '#6e4532', 'chocolate': '#6b4230', 'coffee': '#5e3d29',
    'nutty': '#b08a5a', 'lactonic': '#efe5d2', 'creamy': '#ecdcc0', 'rum': '#9a5a2e', 'beeswax': '#d9b45a',
    # spicy / warm
    'warm spicy': '#c4513b', 'fresh spicy': '#d9774a', 'soft spicy': '#d98b6a', 'spicy': '#c4513b',
    'cinnamon': '#b5562d', 'amber': '#d98c3a', 'balsamic': '#a8642f', 'musky': '#a596ab', 'animalic': '#8c6b5c',
    'oriental': '#b8603a',
    # fruity
    'fruity': '#d6457a', 'tropical': '#f29e4c', 'cherry': '#b8274a', 'champagne': '#ead9a4', 'wine': '#7e2440',
}
# Accords not listed above take the colour of their radar axis
AXIS_COLORS = {'Fresh': '#7fd1c7', 'Floral': '#e391b0', 'Fruity': '#d6457a',
               'Sweet': '#e8a85c', 'Woody': '#9a6a43', 'Warm': '#c4513b'}
BOTTLES = {
    # body path, neck (x, y, w, h), cap (x, y, w, h, rx), body top & bottom (for the liquid)
    'round':  ('M120,112 C176,112 196,152 196,196 C196,246 162,272 120,272 C78,272 44,246 44,196 C44,152 64,112 120,112 Z',
               (106, 90, 28, 26), (96, 54, 48, 40, 9), 112, 272),
    'tall':   ('M88,106 H152 Q170,106 170,124 V256 Q170,274 152,274 H88 Q70,274 70,256 V124 Q70,106 88,106 Z',
               (108, 86, 24, 24), (98, 46, 44, 42, 6), 106, 274),
    'facet':  ('M82,112 H158 L188,150 V238 L158,274 H82 L52,238 V150 Z',
               (106, 92, 28, 22), (100, 52, 40, 42, 4), 112, 274),
    'squat':  ('M84,140 H156 Q190,140 190,174 V240 Q190,274 156,274 H84 Q50,274 50,240 V174 Q50,140 84,140 Z',
               (104, 118, 32, 26), (90, 78, 60, 42, 14), 140, 274),
}


def accord_color(accord):
    return ACCORD_COLORS.get(accord) or AXIS_COLORS.get(ACCORD_TO_AXIS.get(accord), GOLD)


def _seed(i):
    return int(hashlib.md5(df.at[i, 'Label'].encode('utf-8')).hexdigest(), 16)


def _mix(c, other, t):
    """Blend hex colour c toward other by t (0..1)."""
    a = [int(c[k:k + 2], 16) for k in (1, 3, 5)]
    b = [int(other[k:k + 2], 16) for k in (1, 3, 5)]
    return '#' + ''.join(f'{round(x + (y - x) * t):02x}' for x, y in zip(a, b))


def scent_visual_svg(i, uid, width=240):
    """The generated visual for fragrance i. `uid` keeps SVG ids unique when several are on one page."""
    accords = df.at[i, 'Accords'][:3] or ['woody']
    cols = [accord_color(a) for a in accords]
    while len(cols) < 3:
        cols.append(_mix(cols[-1], '#13100e', .35))
    seed = _seed(i)
    shape = list(BOTTLES)[seed % 4]
    body, (nx, ny, nw, nh), (cx, cy, cw, ch, crx), top, bottom = BOTTLES[shape]
    angle = seed // 4 % 360
    level = top + (bottom - top) * (0.22 + (seed // 1440 % 30) / 100)        # liquid fills 48–78%
    gold_cap = seed // 43200 % 3 != 0
    g = f'sv{uid}'
    bokeh = ''.join(
        f'<circle cx="{(seed >> (8 * k)) % 240}" cy="{(seed >> (8 * k + 4)) % 300}" r="{18 + (seed >> (6 * k)) % 30}" '
        f'fill="{cols[k % 3]}" opacity=".22"/>' for k in range(6))
    cap_fill = f'url(#{g}cap)' if gold_cap else 'rgba(20,16,13,.85)'
    return f"""<svg class="sa-vis-svg" width="{width}" height="{width * 1.25:.0f}" viewBox="0 0 240 300" role="img"
      aria-label="Generated scent visual from its main accords: {esc(', '.join(accords))}">
      <defs>
        <linearGradient id="{g}bg" gradientTransform="rotate({angle} .5 .5)">
          <stop offset="0" stop-color="{_mix(cols[0], '#13100e', .45)}"/>
          <stop offset=".55" stop-color="{_mix(cols[1], '#13100e', .55)}"/>
          <stop offset="1" stop-color="{_mix(cols[2], '#13100e', .62)}"/>
        </linearGradient>
        <radialGradient id="{g}glow" cx=".5" cy=".62" r=".5">
          <stop offset="0" stop-color="{cols[0]}" stop-opacity=".55"/><stop offset="1" stop-color="{cols[0]}" stop-opacity="0"/>
        </radialGradient>
        <linearGradient id="{g}liq" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stop-color="{cols[0]}" stop-opacity=".92"/><stop offset="1" stop-color="{cols[1]}" stop-opacity=".95"/>
        </linearGradient>
        <linearGradient id="{g}cap" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stop-color="#f3d79c"/><stop offset=".5" stop-color="#d9b46c"/><stop offset="1" stop-color="#8a6f40"/>
        </linearGradient>
        <filter id="{g}soft" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="14"/></filter>
        <clipPath id="{g}body"><path d="{body}"/></clipPath>
      </defs>
      <rect width="240" height="300" fill="url(#{g}bg)"/>
      <g filter="url(#{g}soft)">{bokeh}</g>
      <rect width="240" height="300" fill="url(#{g}glow)"/>
      <ellipse cx="120" cy="{bottom + 10}" rx="78" ry="9" fill="#000" opacity=".35"/>
      <rect x="{nx}" y="{ny}" width="{nw}" height="{nh}" rx="3" fill="rgba(255,248,235,.18)" stroke="rgba(255,248,235,.45)"/>
      <rect x="{cx}" y="{cy}" width="{cw}" height="{ch}" rx="{crx}" fill="{cap_fill}" stroke="rgba(255,240,215,.35)"/>
      <path d="{body}" fill="rgba(255,248,235,.08)"/>
      <rect x="0" y="{level:.0f}" width="240" height="300" fill="url(#{g}liq)" clip-path="url(#{g}body)"/>
      <line x1="40" y1="{level:.0f}" x2="200" y2="{level:.0f}" stroke="rgba(255,250,240,.45)" stroke-width="1.2" clip-path="url(#{g}body)"/>
      <path d="{body}" fill="none" stroke="rgba(255,248,235,.55)" stroke-width="1.6"/>
      <path d="M{nx - 18},{top + 26} q-10,40 -4,96" fill="none" stroke="rgba(255,255,255,.35)" stroke-width="5" stroke-linecap="round" clip-path="url(#{g}body)"/>
      <rect x="0.5" y="0.5" width="239" height="299" rx="18" fill="none" stroke="rgba(255,240,220,.10)"/>
    </svg>"""


def scent_detail_html(i, uid, like=False):
    """Detail panel: generated visual beside the fragrance's name, rating, accords and notes.
    `like` adds the heart (left out inside match cards, which have their own)."""
    row = df.loc[i]
    year = '' if pd.isna(row['Year']) else f'<span class="sa-tag">{row["Year"]}</span>'
    accord_pills = ''.join(
        f'<span class="sa-chip sa-acc"><i class="sa-dot" style="background:{accord_color(a)}"></i>{esc(a.title())}</span>'
        for a in row['Accords'])
    tiers = ''.join(
        f'<div class="sa-tier"><div><b>{name}</b><small>{sub}</small></div>'
        + (chips([n.title() for n in split_notes(row[col])]) if split_notes(row[col]) else '<span class="sa-chip dim">Not listed</span>')
        + '</div>'
        for name, sub, col in [('Top', 'first 15 min', 'Top Notes'), ('Heart', '2–4 hours', 'Middle Notes'),
                               ('Base', 'drydown', 'Base Notes')])
    return f"""<div class="sa-vis">
      <div class="sa-vis-art">{scent_visual_svg(i, uid)}</div>
      <div class="sa-vis-info">
        <div class="sa-sel-brand">{esc(row['Brand'])}</div>
        <div class="sa-vis-name">{esc(row['Perfume Name'])}</div>
        <div class="sa-meta"><span class="sa-tag">{esc(row['Gender'].title())}</span>{year}
          <span class="sa-tag gold">★ {row['Rating']:.2f}</span>
          <span class="sa-m-why">{row['Rating Count']:,} ratings</span>{like_button(i) if like else ''}</div>
        <div style="display:flex;flex-direction:column;gap:7px">
          <span class="sa-vis-label">Main accords</span><div class="sa-chips">{accord_pills}</div></div>
        <div>{tiers}</div>
        <div class="sa-vis-note">Generated from its main accords, not a photo of the bottle.</div>
      </div>
    </div>"""


def scent_visual_toggle(i, uid):
    """Collapsed 'View scent visual' control for a result card (opens in the browser, no rerun)."""
    swatch = ''.join(f'<i style="background:{accord_color(a)}"></i>' for a in (df.at[i, 'Accords'][:3] or ['woody']))
    return (f'<details class="sa-visual"><summary><span class="sa-swatch">{swatch}</span>View scent visual</summary>'
            f'{scent_detail_html(i, uid)}</details>')


def match_card(r, n_query_notes, top=False, q_notes=None, kind='pick'):
    pct = int(round(r['Combined'] * 100))
    shared = [n.title() for n in r['Shared Notes'].split(', ')] if r['Shared Count'] else []
    shared_html = chips(shared, 'shared') if shared else '<span class="sa-chip dim">Similar profile, no exact notes shared</span>'
    render(f"""
    <div class="sa-match{' top' if top else ''}" style="--i:{int(r['Rank']) - 1}">
      <div class="sa-ring">{ring_svg(r['Combined'])}<span><i class="sa-num" style="--to:{pct}">{pct}</i><small>%</small></span></div>
      <div class="sa-m-body">
        <div class="sa-m-top">
          <div>
            <div class="sa-m-name">{esc(r['Perfume Name'])}</div>
            <div class="sa-m-brand">{esc(r['Brand'])}</div>
          </div>
          <div class="sa-meta" style="margin:0"><span class="sa-rank">#{r['Rank']}</span><span class="sa-tag">{esc(r['Gender'].title())}</span>{like_button(r['idx'])}</div>
        </div>
        <div class="sa-m-why">
          <span><b>{r['Shared Count']} of {n_query_notes}</b> notes shared</span>
          <span>Cosine <b>{r['Cosine']:.2f}</b> · Jaccard <b>{r['Jaccard']:.2f}</b></span>
          {fam_tag(r['Scent Family'])}
        </div>
        {shared_html}
        {why_this_match(q_notes, r['idx'], kind) if q_notes is not None else ''}
        {scent_visual_toggle(r['idx'], f"c{r['idx']}")}
      </div>
    </div>""")

# ─────────────────────────────────────────────
# DISCOVER HELPERS
# Everything here arranges data the app already has: the similarity search behind the Dupe Finder,
# the accord profiles behind the radars, and the K-Means scent families.
# ─────────────────────────────────────────────
LIKE_ROWS = 3        # "Because you like…" rows shown at once
ROW_LENGTH = 12      # cards per row

likes_component = components.declare_component('sa_likes', path=str(Path(__file__).parent / 'likes_bridge'))


def likes_bridge(on_discover):
    """
    Mount the invisible likes bridge (likes_bridge/index.html) and store what it reports. Likes live in
    the viewer's browser; the session only holds a copy. Runs as a fragment, so liking something
    re-runs this function alone, and the whole page only on Discover, where the likes shape the content.
    """
    msg = likes_component(key='sa_likes', default=None)
    if not isinstance(msg, dict):
        return
    known = lambda i: isinstance(i, int) and 0 <= i < len(df)
    likes = [i for i in msg.get('likes') or [] if known(i)]
    changed = likes != st.session_state.get('likes')
    st.session_state['likes'] = likes
    target = msg.get('open') or {}
    if known(target.get('id')) and target.get('n') != st.session_state.get('opened_n'):
        st.session_state['opened_n'] = target.get('n')
        st.session_state['open_in_dupe'] = target['id']     # picked up before the navigation is drawn
        st.rerun()
    if changed and on_discover:
        st.rerun()


likes_bridge = (getattr(st, 'fragment', None) or st.experimental_fragment)(likes_bridge)


def viewer_today():
    """Today's date where the viewer is, when Streamlit knows their time zone; otherwise the server's."""
    try:
        return datetime.datetime.now(ZoneInfo(st.context.timezone)).date()
    except Exception:       # older Streamlit, or an unknown zone
        return datetime.date.today()


def seeded_rng(text):
    """The same text always gives the same picks, on every machine."""
    return np.random.RandomState(int(hashlib.md5(text.encode('utf-8')).hexdigest()[:8], 16))


def scent_of_the_day(day):
    """A well-known, well-rated fragrance chosen by the date alone, so it holds for the whole day."""
    pool = np.where((df['Rating Count'] >= WELL_KNOWN_MIN_RATINGS) & (df['Rating'] >= 4))[0]
    return int(seeded_rng(f'day {day.isoformat()}').choice(pool))


def popular_picks(day):
    """A weekly rotation of the 100 most-rated fragrances (the data has no weekly popularity)."""
    year, week, _ = day.isocalendar()
    return [int(i) for i in seeded_rng(f'week {year}-{week}').choice(ORDER[:100], ROW_LENGTH, replace=False)]


def least_liked_family(likes, day):
    """The scent family with the fewest likes. Ties are settled by the date, so it varies day to day."""
    counts = df.loc[likes, 'KMeans_Scent_Family'].value_counts()
    fewest = min(counts.get(f, 0) for f in FAMILIES)
    return str(seeded_rng(f'family {day.isoformat()}').choice([f for f in FAMILIES if counts.get(f, 0) == fewest]))


def scent_dna(likes):
    """Average the liked fragrances: share of each accord group (from the same 0–10 profiles as the
    radars), their strongest single accords, and the notes that recur most."""
    profile = np.mean([accord_profile(i) for i in likes], axis=0)
    share = profile / max(profile.sum(), 1e-9)
    groups = sorted(((a, float(s)) for a, s in zip(AXES, share) if s >= .005), key=lambda x: -x[1])
    accords = {}
    for i in likes:
        for rank, a in enumerate(df.at[i, 'Accords']):
            accords[a] = accords.get(a, 0) + 5 - rank
    in_likes = np.asarray(X_bin[likes].sum(axis=0)).ravel()       # how many likes contain each note
    weight = np.asarray(X[likes].sum(axis=0)).ravel()             # ties: the more prominent note first
    top = np.lexsort((-weight, -in_likes))[:8]
    return groups, sorted(accords, key=lambda a: -accords[a])[:3], [note_arr[j] for j in top if in_likes[j]]


def day_card(i):
    row = df.loc[i]
    accords = [ACCORD_WORDS.get(a, a) for a in row['Accords'][:2]]
    reason = (f'{_a(" and ".join(accords)).capitalize()} scent that {row["Rating Count"]:,} people have rated '
              f'{row["Rating"]:.2f} out of 5 on average.')
    render(f"""
    <div class="sa-card sa-day">
      <div class="sa-day-art">{scent_visual_svg(i, f'day{i}')}</div>
      <div class="sa-day-info">
        <span class="sa-eyebrow">Scent of the day</span>
        <div><div class="sa-sel-brand">{esc(row['Brand'])}</div><div class="sa-sel-name">{esc(row['Perfume Name'])}</div></div>
        <div class="sa-meta" style="margin:0"><span class="sa-tag gold">★ {row['Rating']:.2f}</span>{fam_tag(row['KMeans_Scent_Family'])}</div>
        <p>{esc(reason)}</p>
        <div class="sa-day-acts"><button type="button" class="sa-btn" data-open="{i}">See matches</button>{like_button(i)}</div>
      </div>
    </div>""")


def dna_card(likes):
    groups, accords, notes = scent_dna(likes)
    lean = _join([g for g, _ in groups[:2]]) if groups else 'your own way'
    bars = ''.join(
        f'<div class="sa-dna-bar"><span>{g}</span><div class="sa-share"><i style="width:{s * 100:.0f}%;background:{AXIS_COLORS[g]}"></i></div>'
        f'<em>{s * 100:.0f}%</em></div>' for g, s in groups)
    render(f"""
    <div class="sa-card sa-dna">
      <div class="sa-dna-head">
        <span class="sa-eyebrow">Your scent DNA</span>
        <b>You lean {esc(lean)}</b>
        <p>Averaged from {len(likes)} liked fragrance{'s' if len(likes) != 1 else ''}. Strongest accords: {esc(_join([a.title() for a in accords]))}.</p>
      </div>
      <div class="sa-dna-col"><span class="sa-label">Accord groups</span>{bars}</div>
      <div class="sa-dna-col"><span class="sa-label">Signature notes</span>{chips([n.title() for n in notes])}</div>
    </div>""")


def discover_row(key, title, sub, items, seed=None):
    """One horizontally scrolling row. `title` is HTML; `items` is a list of (fragrance index, tag text).
    `seed` is the liked fragrance behind the row: its heart sits in the header, so it can be unliked here."""
    cards = ''.join(
        f"""<div class="sa-rc" role="listitem">
          <div class="sa-rc-art">{scent_visual_svg(i, f'{key}{i}', 176)}</div>
          <div style="min-width:0"><button type="button" class="sa-rc-open" data-open="{i}" title="See matches in the Dupe Finder"><span>{esc(df.at[i, 'Perfume Name'])}</span></button>
          <div class="sa-rc-brand">{esc(df.at[i, 'Brand'])}</div></div>
          <span class="sa-tag gold">{esc(tag)}</span>{like_button(i)}
        </div>""" for i, tag in items)
    arrow = ('<button type="button" class="sa-arrow" data-step="{}" aria-label="{}">'
             '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="{}"/></svg></button>')
    label = esc(re.sub(r'<[^>]+>', '', title))
    render(f"""
    <div class="sa-row">
      <div class="sa-row-head"><div><h3>{title}</h3><p>{esc(sub)}</p></div>
        <div class="sa-arrows">{like_button(seed) if seed is not None else ''}{arrow.format(-1, 'Previous', 'M10 3 5 8l5 5')}{arrow.format(1, 'Next', 'm6 3 5 5-5 5')}</div></div>
      <div class="sa-scroller" data-row role="list" tabindex="0" aria-label="{label}">{cards}</div>
    </div>""")

# ─────────────────────────────────────────────
# SCENT MAP (Plotly)
# ─────────────────────────────────────────────
def base_layout(fig, height=560):
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',    # the glass panel shows through
        font=dict(color=MUTED, family=SANS, size=12),
        legend=dict(orientation='h', yanchor='bottom', y=1.0, xanchor='left', x=0,
                    bgcolor='rgba(0,0,0,0)', font=dict(size=11, color=INK), itemsizing='constant'),
        xaxis=dict(showgrid=True, gridcolor='rgba(255,240,220,.05)', zeroline=False, showticklabels=False, title=None),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,240,220,.05)', zeroline=False, showticklabels=False, title=None),
        margin=dict(l=8, r=8, t=36, b=8),
        height=height,
        hovermode='closest',
        hoverlabel=dict(bgcolor=RAISED, bordercolor=LINE, font=dict(color=INK, family=SANS)),
    )
    return fig


def build_scent_map(highlight_idx=None, sample_n=5000, mask=None, color_by='family',
                    path_idx=None, height=560):
    """Plotly UMAP map. Subsample for speed; points outside `mask` are drawn faint."""
    rng = np.random.RandomState(99)
    idx_sample = rng.choice(len(df), min(sample_n, len(df)), replace=False)
    sub = df.iloc[idx_sample]
    keep = mask[idx_sample] if mask is not None else np.ones(len(sub), bool)

    fig = go.Figure()
    if (~keep).any():
        faint = sub[~keep]
        fig.add_trace(go.Scattergl(
            x=faint['UMAP_X'], y=faint['UMAP_Y'], mode='markers', name='Filtered out',
            marker=dict(color='#3a322b', size=3, opacity=.5), hoverinfo='skip', showlegend=False))

    shown = sub[keep]
    if color_by == 'dbscan':
        groups = [(('Outliers' if c == -1 else f'Cluster {c}'), shown['DBSCAN_Cluster'] == c,
                   '#6f6357' if c == -1 else ['#d9b46c', '#6fb9b1', '#e28ba8', '#b48ae0', '#d8694a'][c % 5])
                  for c in sorted(shown['DBSCAN_Cluster'].unique())]
    else:
        groups = [(fam, shown['KMeans_Scent_Family'] == fam, fam_color(fam)) for fam in FAMILIES]

    for name, m, color in groups:
        fs = shown[m]
        if fs.empty:
            continue
        hover = ('<b>' + fs['Perfume Name'] + '</b><br>' + fs['Brand'].astype(str) +
                 '<br>' + fs['KMeans_Scent_Family'] + ' · ★ ' + fs['Rating'].round(2).astype(str))
        fig.add_trace(go.Scattergl(
            x=fs['UMAP_X'], y=fs['UMAP_Y'], mode='markers', name=f'{name} ({len(fs):,})',
            marker=dict(color=color, size=4, opacity=.7, line=dict(width=0)),
            text=hover, hovertemplate='%{text}<extra></extra>', customdata=fs.index))

    if path_idx:
        p = df.loc[path_idx]
        fig.add_trace(go.Scatter(x=p['UMAP_X'], y=p['UMAP_Y'], mode='lines', showlegend=False,
                                 line=dict(color=GOLD, width=2, dash='dot'), hoverinfo='skip'))

    if highlight_idx:
        hi = df.loc[highlight_idx]
        labels = [str(k + 1) for k in range(len(hi))] if path_idx else hi['Perfume Name']
        fig.add_trace(go.Scatter(
            x=hi['UMAP_X'], y=hi['UMAP_Y'], mode='markers+text', name='Selected',
            marker=dict(color=BG, size=13, symbol='circle', line=dict(color=GOLD, width=2)),
            text=labels, textposition='top center', textfont=dict(color=GOLD, size=11),
            customdata=hi.index, hovertext=hi['Perfume Name'] + ' · ' + hi['Brand'],
            hovertemplate='<b>%{hovertext}</b><extra></extra>'))
    return base_layout(fig, height)

# ─────────────────────────────────────────────
# HEADER, NAVIGATION, FOOTER
# ─────────────────────────────────────────────
FIND_YOUR_SCENT, DUPE_FINDER = '◎  Find Your Scent', '✦  Dupe Finder'
SCENT_JOURNEY, SCENT_MAP = '↝  Scent Journey Navigator', '⌗  Interactive Scent Map'
DISCOVER = '❖  Discover'
PAGES = [FIND_YOUR_SCENT, DUPE_FINDER, SCENT_JOURNEY, SCENT_MAP, DISCOVER]      # navigation order
# Shown in the bar as icon + words; *emphasised* words only appear when the desktop bar is expanded
NAV_LABELS = {
    FIND_YOUR_SCENT: '**◎** Find *Your Scent*',
    DUPE_FINDER: '**✦** Dupe *Finder*',
    SCENT_JOURNEY: '**↝** *Scent* Journey *Navigator*',
    SCENT_MAP: '**⌗** *Interactive Scent* Map',
    DISCOVER: '**❖** Discover',
}
render("""
<div class="sa-brand">
  <svg width="22" height="26" viewBox="0 0 22 26"><rect x="8" y="1" width="6" height="4" rx="1" fill="#d9b46c"/><rect x="6.5" y="5" width="9" height="2.5" rx="1" fill="#8a6f40"/><rect x="2" y="8" width="18" height="17" rx="4" fill="none" stroke="#d9b46c" stroke-width="1.6"/><path d="M5 18c3-2 9-2 12 0v3.5c0 1-1 2-2 2H7c-1 0-2-1-2-2z" fill="#d9b46c" opacity=".55"/></svg>
  <h1>Scent Analytics</h1>
</div>
<div class="sa-brand-sub">Fragrance Matcher</div>""")
# "See matches" on Discover: switch to the Dupe Finder with that fragrance selected
if 'open_in_dupe' in st.session_state:
    st.session_state['nav'] = DUPE_FINDER
    st.session_state['dupe_query'] = st.session_state.pop('open_in_dupe')
with st.container():
    page = st.radio('Navigate', PAGES, format_func=NAV_LABELS.get, label_visibility='collapsed', key='nav')
likes_bridge(page == DISCOVER)
if page != DISCOVER:
    st.session_state.pop('discover_rows', None)      # the next visit starts with fresh rows
render(f"""
<div class="sa-foot">
  <b>{len(df):,} fragrances</b> · <b>{len(note_arr):,}</b> scent notes · Cosine + Jaccard similarity · K-Means + DBSCAN · UMAP · FYP · Muhammad Afif Akmal
</div>""")

# ─────────────────────────────────────────────
# PAGE 1: DUPE FINDER
# ─────────────────────────────────────────────
if page == DUPE_FINDER:
    page_header('Dupe Finder', 'Find the scent you love, from another house',
                'Pick a fragrance. We compare its top, heart and base notes against all '
                f'{len(df):,} fragrances and rank the closest matches.')

    st.session_state.setdefault('dupe_query', default_index('Aventus', 'Creed'))
    query = st.selectbox(
        'Fragrance', ORDER, key='dupe_query',
        format_func=lambda i: df.at[i, 'Label'],
        help='Start typing a fragrance or brand name')

    with st.expander('Search settings'):
        c1, c2 = st.columns(2)
        with c1:
            top_n = st.slider('Number of matches', 5, 20, 8)
            st.caption(SIMILARITY_FORMULA)
        with c2:
            exclude_brand = st.toggle('Other brands only', value=True,
                                      help="Hide flankers and variants from the same house, which aren't really dupes")
            same_gender = st.toggle('Same gender only', value=False)

    loading = st.empty()
    loading.markdown(SKELETON_HTML, unsafe_allow_html=True)
    results, n_q = find_similar(query, top_n=top_n,
                                exclude_brand=exclude_brand, same_gender=same_gender)

    loading.empty()
    left, right = st.columns([5, 6], gap='large')
    with left:
        render('<div class="sa-section"><h3>Your selection</h3></div>')
        selection_card(query)
    with right:
        render(f'<div class="sa-section"><h3>Top {len(results)} closest matches</h3>'
               f'<span>Ranked by combined score</span></div>')
        for k, row in results.iterrows():
            match_card(row, n_q, top=(k == 0), q_notes=notes_of(query))

    render('<div class="sa-section" style="margin-top:18px"><h3>Where they sit on the scent map</h3>'
           '<span>Your selection and its matches, over a 5,000-fragrance sample</span></div>')
    show_chart(build_scent_map(highlight_idx=[query] + results['idx'].tolist(), height=460))

    st.download_button(
        '⬇  Download results as CSV',
        data=results.drop(columns='idx').to_csv(index=False),
        file_name=f"dupes_{df.at[query, 'Perfume Name'][:30]}.csv",
        mime='text/csv')

# ─────────────────────────────────────────────
# PAGE 2: SCENT JOURNEY
# ─────────────────────────────────────────────
elif page == SCENT_JOURNEY:
    journey_modes = ['Two scent families', 'Two fragrances']
    page_header('Scent Journey Navigator', 'Move between scents one step at a time',
                'Choose where you are and where you want to go. Each stop is a real fragrance '
                'that sits between the two on the scent map, so the change never feels abrupt.',
                mode=journey_modes.index(st.session_state.get('journey_mode', journey_modes[0])))

    mode = st.radio('Plan a journey between', journey_modes,
                    horizontal=True, key='journey_mode')
    c1, c2, c3 = st.columns([5, 5, 3])
    if mode == 'Two scent families':
        with c1:
            src_fam = st.selectbox('I wear now', FAMILIES, index=FAMILIES.index('Floral A'))
        with c2:
            dst_opts = [f for f in FAMILIES if f != src_fam]
            dst_fam = st.selectbox('I want to explore', dst_opts,
                                   index=dst_opts.index('Spicy') if 'Spicy' in dst_opts else 0)
        start, end = family_anchor(src_fam), family_anchor(dst_fam)
    else:
        with c1:
            start = st.selectbox('Start fragrance', ORDER,
                                 index=ORDER.index(default_index('Coco Mademoiselle', 'Chanel')),
                                 format_func=lambda i: df.at[i, 'Label'])
        with c2:
            end = st.selectbox('Destination fragrance', ORDER,
                               index=ORDER.index(default_index('Sauvage', 'Dior')),
                               format_func=lambda i: df.at[i, 'Label'])
    with c3:
        steps = st.slider('Stops', 3, 8, 5)
    prefer_popular = st.toggle('Prefer well-known fragrances', value=True,
                               help='Pick the most-rated fragrance near each point on the path')

    if start == end:
        st.warning('Start and destination are the same fragrance. Pick a different destination.')
        st.stop()

    journey = scent_journey(start, end, steps=steps, prefer_popular=prefer_popular)
    note_sets = [notes_of(i) for i in journey]

    # Bridge notes: what the two ends have in common, or failing that, what recurs along the way
    bridge = sorted(note_sets[0] & note_sets[-1])
    if bridge:
        bridge_msg = (f'Both <b style="color:inherit">{esc(df.at[start, "Perfume Name"])}</b> and '
                      f'<b style="color:inherit">{esc(df.at[end, "Perfume Name"])}</b> contain these notes. '
                      'They are what make the change feel familiar.')
    else:
        counts = pd.Series([n for s in note_sets for n in s]).value_counts()
        bridge = counts[counts >= 2].index[:8].tolist()
        bridge_msg = 'The two ends share no notes, so these notes recurring along the path carry you across.'
    render(f"""
    <div class="sa-bridge">
      <div class="sa-bridge-text"><b>{len(bridge)} bridge notes</b><span>{bridge_msg}</span></div>
      {chips([n.title() for n in bridge[:10]], 'shared')}
    </div>""")

    profiles = [accord_profile(i) for i in journey]
    hops = [float(X_norm[a].multiply(X_norm[b]).sum()) for a, b in zip(journey, journey[1:])]
    cards = ''
    for k, i in enumerate(journey):
        fam = df.at[i, 'KMeans_Scent_Family']
        c = fam_color(fam)
        prev_c = fam_color(df.at[journey[k - 1], 'KMeans_Scent_Family']) if k else c
        next_c = fam_color(df.at[journey[k + 1], 'KMeans_Scent_Family']) if k < len(journey) - 1 else c
        kind = 'Start' if k == 0 else ('Destination' if k == len(journey) - 1 else f'Stop {k}')
        if k < len(journey) - 1:
            carry = sorted(note_sets[k] & note_sets[k + 1])
            label = 'Carries forward' if carry else 'Key notes'
            notes = carry[:4] if carry else split_notes(df.at[i, 'Top Notes'])[:4]
            cls = 'shared' if carry else ''
        else:
            label, notes, cls = 'Top notes', split_notes(df.at[i, 'Top Notes'])[:4], ''
        hop = f'<em class="sa-hop" title="Cosine similarity to the next stop">{hops[k]*100:.0f}%</em>' if k < len(hops) else ''
        cards += f"""
        <div class="sa-step" style="--c:{c};--from:{prev_c};--to:{next_c}">
          <div class="sa-node"><span>{k + 1}</span>{hop}</div>
          <div class="sa-step-card{' ends' if kind in ('Start', 'Destination') else ''}">
            <div class="sa-like-line"><div>
              <div class="sa-step-kind">{kind}</div>
              <div class="sa-step-name">{esc(df.at[i, 'Perfume Name'])}</div>
              <div class="sa-step-brand">{esc(df.at[i, 'Brand'])} · ★ {df.at[i, 'Rating']:.2f}</div>
            </div>{like_button(i)}</div>
            {fam_tag(fam)}
            {radar_svg(profiles[k], c, 150, profiles[k - 1] if k else None, calm=True)}
            <div style="display:flex;flex-direction:column;gap:6px">
              <span class="sa-label">{label}</span>
              {chips([n.title() for n in notes] or ['—'], cls)}
            </div>
          </div>
        </div>"""

    render(f'<div class="sa-section"><h3>Your transition pathway</h3>'
           f'<span>Average similarity between stops: {np.mean(hops)*100:.0f}% · '
           f'dashed outline on each chart is the previous stop</span></div>')
    render(f'<div class="sa-path-scroll"><div class="sa-path">{cards}</div></div>')

    render('<div class="sa-section"><h3>Journey on the scent map</h3><span>Numbers match the stops above</span></div>')
    show_chart(build_scent_map(highlight_idx=journey, path_idx=journey, height=480))

# ─────────────────────────────────────────────
# PAGE 3: SCENT MAP
# ─────────────────────────────────────────────
elif page == SCENT_MAP:
    page_header('Interactive Scent Map', 'The whole library, laid out by how it smells',
                'Every dot is one fragrance, placed by UMAP from its notes. Fragrances close together '
                'share similar notes. Hover a dot for details, scroll to zoom, drag to pan.')

    fcol, mcol = st.columns([1, 3], gap='large')
    with fcol:
        color_by = st.selectbox('Clustering algorithm', ['K-Means scent families', 'DBSCAN clusters'])
        genders = st.multiselect('Gender', ['women', 'men', 'unisex'], format_func=str.title)
        top_brands = df['Brand'].value_counts().index.tolist()
        brands = st.multiselect('Brand', top_brands, placeholder='All brands')
        min_ratings = st.select_slider('Minimum ratings', [0, 50, 100, 500, 1000, 5000], value=0)
        sample_n = st.slider('Points to show', 1000, len(df), 5000, 500,
                             help='More points = richer map but slower to render')
        search = st.selectbox('Highlight a fragrance', [None] + ORDER,
                              format_func=lambda i: '(none)' if i is None else df.at[i, 'Label'])

        mask = np.ones(len(df), bool)
        if genders:
            mask &= df['Gender'].isin(genders).values
        if brands:
            mask &= df['Brand'].isin(brands).values
        if min_ratings:
            mask &= (df['Rating Count'] >= min_ratings).values
        render(f'<div class="sa-stats" data-color="{"dbscan" if color_by.startswith("DBSCAN") else "family"}"><span>Total {len(df):,}</span><span>Matching {int(mask.sum()):,}</span></div>')

    with mcol:
        fig_map = build_scent_map(highlight_idx=[search] if search is not None else None,
                                  sample_n=sample_n, mask=mask,
                                  color_by='dbscan' if color_by.startswith('DBSCAN') else 'family',
                                  height=620)
        # Click selection makes Streamlit default the drag to pan; keep box-zoom as before
        fig_map.update_layout(dragmode='zoom')
        event = show_chart(fig_map, key='scent_map', on_select='rerun', selection_mode='points')
        picked = [pt['customdata'] for pt in event.selection.get('points', []) if isinstance(pt.get('customdata'), int)]
        if picked:
            render(f'<div class="sa-section" style="margin-top:14px"><h3>Scent visual</h3>'
                   f'<span>Click another dot to switch, or double-click the map to clear</span></div>')
            render(f'<div class="sa-card">{scent_detail_html(picked[0], f"m{picked[0]}", like=True)}</div>')
        else:
            st.caption('Click any dot to see its generated scent visual.')

    render('<div class="sa-section" style="margin-top:12px"><h3>Scent families</h3>'
           '<span>8 K-Means clusters over the note feature matrix</span></div>')
    cards = ''
    biggest = max(f['count'] for f in family_summary())
    for f in family_summary():
        share = f['count'] / len(df) * 100
        cards += f"""
        <div class="sa-fam-card">
          <div class="top"><b><i class="sa-dot" style="background:{fam_color(f['family'])}"></i>{esc(f['family'])}</b>
          <span class="n">{f['count']:,} · {share:.1f}%</span></div>
          <div class="sa-share"><i style="width:{f['count'] / biggest * 100:.0f}%;background:{fam_color(f['family'])}"></i></div>
          {chips([a.title() for a in f['accords']])}
          <div class="eg">e.g. <em>{esc(', '.join(f['examples']))}</em></div>
        </div>"""
    render(f'<div class="sa-fam-grid">{cards}</div>')

# ─────────────────────────────────────────────
# PAGE 4: FIND YOUR SCENT
# ─────────────────────────────────────────────
elif page == FIND_YOUR_SCENT:
    fys_modes = ['Pick notes I like', 'Start from a scent I know']
    page_header('Find Your Scent', 'New to fragrances? Start here',
                'Tell us the notes you like — or a scent you already know — '
                "and we'll find fragrances that fit.",
                mode=fys_modes.index(st.session_state.get('fys_mode', fys_modes[0])))

    mode = st.radio('How do you want to start?', fys_modes,
                    horizontal=True, key='fys_mode')

    exclude = np.zeros(len(df), bool)
    if mode == 'Pick notes I like':
        st.session_state.setdefault('fys_notes', [])

        def use_vibe(notes):
            st.session_state['fys_notes'] = list(notes)

        render('<div class="sa-section"><h3>Not sure? Start from a vibe</h3>'
               '<span>One tap fills in a set of notes you can then change</span></div>')
        vibe_cols = st.columns(len(STARTER_VIBES))
        for col, (vibe, vibe_notes) in zip(vibe_cols, STARTER_VIBES.items()):
            col.button(vibe, key=f'fys_vibe_{vibe}', on_click=use_vibe, args=(vibe_notes,),
                       help=', '.join(n.title() for n in vibe_notes))

        chosen = st.multiselect('Notes I like', NOTE_OPTIONS, key='fys_notes',
                                format_func=str.title, placeholder='Type a note, e.g. vanilla, rose, cedar',
                                help=f'Any of the {len(note_arr):,} notes in the dataset')
        layers = {}
        if chosen:
            with st.expander('Place notes in a layer (optional)'):
                st.caption('Untagged notes count as top notes (0.5). Heart notes count 0.3 and base '
                           'notes 0.2, the same weights used to encode every fragrance.')
                for note in chosen:
                    layers[note] = st.radio(note.title(), list(LAYER_WEIGHTS), horizontal=True,
                                            key=f'fys_layer_{note}')
    else:
        brands = df['Brand'].value_counts()
        brand_list = sorted(brands.index, key=str.lower)
        c1, c2 = st.columns(2)
        with c1:
            brand = st.selectbox('Brand', brand_list, index=brand_list.index('Chanel'), key='fys_brand',
                                 format_func=lambda b: f'{b} ({brands[b]})',
                                 help='Start typing a brand name. The number is how many of its fragrances are in the dataset.')
        with c2:
            members = df.index[df['Brand'] == brand]
            members = sorted(members, key=lambda i: -df.at[i, 'Rating Count'])
            pick = st.selectbox('Fragrance (optional)', [None] + members, key=f'fys_pick_{brand}',
                                format_func=lambda i: "The brand's overall style" if i is None
                                else df.at[i, 'Perfume Name'])

    # No "Select N matches" bulk option here: with fuzzy search, Enter on it would avoid
    # dozens of unrelated notes ('oud' also matches Cloudberry, Chocolate Fudge…).
    # Older Streamlit versions have no select_all option and never show that row.
    no_bulk = {'select_all': False} if 'select_all' in inspect.signature(st.multiselect).parameters else {}
    avoid = st.multiselect('Notes to avoid (optional)', NOTE_OPTIONS, key='fys_avoid',
                           format_func=str.title, placeholder='Type a note you dislike, e.g. oud',
                           help='Fragrances that contain any of these notes are left out of the results',
                           **no_bulk)
    if avoid:
        avoided = sorted({n for note in avoid for n in related_notes(note)})
        variants = [n.title() for n in avoided if n not in avoid]
        if variants:
            shown = ', '.join(variants[:8]) + (f' and {len(variants) - 8} more' if len(variants) > 8 else '')
            st.caption(f'Also avoiding {len(variants)} related note{"s" if len(variants) > 1 else ""}: {shown}')
        exclude |= np.asarray(X_bin[:, [NOTE_IDX[n] for n in avoided]].sum(axis=1)).ravel() > 0

    prefer_popular = st.toggle('Prefer well-known fragrances', value=True, key='fys_popular',
                               help=f'Only suggest fragrances with at least {WELL_KNOWN_MIN_RATINGS} ratings')
    if prefer_popular:
        exclude |= (df['Rating Count'] < WELL_KNOWN_MIN_RATINGS).values

    with st.expander('Search settings'):
        c1, c2 = st.columns(2)
        with c1:
            top_n = st.slider('Number of matches', 5, 20, 8, key='fys_top_n')
            st.caption(SIMILARITY_FORMULA)
        with c2:
            if mode != 'Pick notes I like':
                exclude_brand = st.toggle('Other brands only', value=True, key='fys_other_brands',
                                          help='Leave out fragrances from the brand you picked')
            gender = st.selectbox('Gender', ['Any', 'Women', 'Men', 'Unisex'], key='fys_gender')
    if gender != 'Any':
        exclude |= (df['Gender'] != gender.lower()).values

    # Build the query vector and its summary card inputs
    if mode == 'Pick notes I like':
        if not chosen:
            render('<div class="sa-empty"><svg width="44" height="44" viewBox="0 0 44 44" aria-hidden="true">'
                   '<circle cx="22" cy="22" r="21" fill="rgba(217,180,108,.08)" stroke="rgba(217,180,108,.35)"/>'
                   '<rect x="19" y="9" width="6" height="4" rx="1" fill="#d9b46c"/>'
                   '<rect x="13" y="14" width="18" height="20" rx="5" fill="none" stroke="#d9b46c" stroke-width="1.6"/>'
                   '<path d="M16 26c3-2 9-2 12 0v3.5c0 1-1 2-2 2h-8c-1 0-2-1-2-2z" fill="#d9b46c" opacity=".5"/></svg>'
                   '<div><b>Your matches will appear here</b><span>Pick at least one note, or tap a vibe '
                   'above, to see fragrances that match.</span></div></div>')
            st.stop()
        layers = {n: layers.get(n, 'Top') for n in chosen}
        q, q_notes = notes_query(layers), set(chosen)
        title = next((v for v, ns in STARTER_VIBES.items() if set(ns) == q_notes), 'Your own mix')
        counts = pd.Series(layers.values()).value_counts()
        meta = (f'<span class="sa-tag">{len(chosen)} notes</span>' +
                ''.join(f'<span class="sa-tag gold">{n} × {layer} {LAYER_WEIGHTS[layer]}</span>'
                        for layer, n in counts.items()))
        card_args = dict(eyebrow='Your notes', title=title, meta=meta, radar_vals=notes_radar(q),
                         tiers=[(layer, sub, [n for n in chosen if layers[n] == layer])
                                for layer, sub in [('Top', 'weight 0.5'), ('Heart', 'weight 0.3'),
                                                   ('Base', 'weight 0.2')]],
                         footer_label='', footer_items=[])
        csv_name = 'find_your_scent_notes.csv'
    elif pick is None:
        q, rows, signature = brand_profile(brand)
        q_notes = set(signature)
        if exclude_brand:
            exclude |= (df['Brand'] == brand).values
        sub = df.loc[rows]
        top_family = sub['KMeans_Scent_Family'].value_counts().index[0]
        top_gender = sub['Gender'].value_counts().index[0]
        accs = pd.Series([a for lst in sub['Accords'] for a in lst[:3]]).value_counts().index[:5]
        meta = (f'<span class="sa-tag">{len(rows)} fragrances</span>'
                f'<span class="sa-tag">Mostly {esc(top_gender.title())}</span>'
                f'<span class="sa-tag gold">★ {sub["Rating"].mean():.2f}</span>')
        card_args = dict(eyebrow='Brand profile', title=brand, meta=meta,
                         radar_vals=accord_tables()[0][rows].mean(axis=0).tolist(),
                         tiers=[('Signature', 'most typical first', signature)],
                         footer_label="Most common accords across the brand",
                         footer_items=[a.title() for a in accs], family=top_family)
        csv_name = f'find_your_scent_{brand[:30]}.csv'
    else:
        q, q_notes = X[pick], notes_of(pick)
        exclude[pick] = True
        if exclude_brand:
            exclude |= (df['Brand'] == brand).values
        card_args = None
        csv_name = f"find_your_scent_{df.at[pick, 'Perfume Name'][:30]}.csv"

    loading = st.empty()
    loading.markdown(SKELETON_HTML, unsafe_allow_html=True)
    results = rank_matches(q, q_notes, top_n=top_n, exclude=exclude)
    loading.empty()
    why_kind = 'notes' if mode == 'Pick notes I like' else ('brand' if pick is None else 'pick')
    if avoid:
        # Never show an excluded fragrance, even when fewer than top_n remain
        results = results[results['Combined'] >= 0].reset_index(drop=True)
        if len(results) < top_n:
            render('<p class="sa-sub" style="color:var(--gold)">Very few matches — try removing a note to avoid.</p>')
        if results.empty:
            st.stop()

    left, right = st.columns([5, 6], gap='large')
    with left:
        render(f'<div class="sa-section"><h3>{"Your notes" if mode == "Pick notes I like" else "Your selection"}</h3></div>')
        if card_args is None:
            selection_card(pick)
        else:
            if mode == 'Pick notes I like':
                card_args['family'] = results['Scent Family'].value_counts().index[0]
            query_card(**card_args)
    with right:
        render(f'<div class="sa-section"><h3>Top {len(results)} matches</h3>'
               f'<span>Ranked by combined score</span></div>')
        for k, row in results.iterrows():
            match_card(row, len(q_notes), top=(k == 0), q_notes=q_notes, kind=why_kind)

    render('<div class="sa-section" style="margin-top:18px"><h3>Where they sit on the scent map</h3>'
           '<span>Your matches, over a 5,000-fragrance sample</span></div>')
    show_chart(build_scent_map(highlight_idx=results['idx'].tolist(), height=460))

    st.download_button(
        '⬇  Download results as CSV',
        data=results.drop(columns='idx').to_csv(index=False),
        file_name=csv_name, mime='text/csv', key='fys_csv')

# ─────────────────────────────────────────────
# PAGE 5: DISCOVER
# ─────────────────────────────────────────────
elif page == DISCOVER:
    page_header('Discover', 'Scents picked around your taste',
                'Like a fragrance anywhere in the app and this page fills with matches for it. '
                'Your likes are saved in this browser only.')
    likes = st.session_state.get('likes') or []
    today = viewer_today()
    day_card(scent_of_the_day(today))

    # The rows are settled on arrival, so liking a card doesn't shuffle what you are browsing:
    # an unliked seed drops out, and a new like only adds a row while there is room for one.
    rows = st.session_state.get('discover_rows')
    if rows is None:
        rows = dict(seeds=likes[::-1][:LIKE_ROWS], seen=list(likes), family=None, popular=not likes)
    rows['seeds'] = [i for i in rows['seeds'] if i in likes]
    rows['seeds'] += [i for i in likes[::-1] if i not in rows['seeds'] and i not in rows['seen']][:LIKE_ROWS - len(rows['seeds'])]
    if likes:
        rows['family'] = rows['family'] or least_liked_family(likes, today)
    if 'likes' in st.session_state:      # not before the browser has reported its likes
        st.session_state['discover_rows'] = rows

    if likes:
        dna_card(likes)
        for seed in rows['seeds']:
            found, _ = find_similar(seed, top_n=ROW_LENGTH + len(rows['seen']))
            items = [(i, f'{c * 100:.0f}% match') for i, c in zip(found['idx'], found['Combined']) if i not in rows['seen']]
            discover_row(f's{seed}x', f'Because you like <em>{esc(df.at[seed, "Perfume Name"])}</em>',
                         f'Closest matches to {df.at[seed, "Label"]} from other brands', items[:ROW_LENGTH], seed=seed)
        family = rows['family']
        members = [i for i in ORDER if df.at[i, 'KMeans_Scent_Family'] == family and i not in rows['seen']]
        accords = next(f['accords'] for f in family_summary() if f['family'] == family)
        discover_row('f', f'Explore a new family — <em>{esc(family)}</em>',
                     f'Well-known scents from a family you have few likes in: mostly {_join(accords)}',
                     [(i, f'★ {df.at[i, "Rating"]:.2f}') for i in members[:ROW_LENGTH]])
    else:
        render('<div class="sa-empty" style="margin-bottom:34px"><svg width="44" height="44" viewBox="0 0 44 44" aria-hidden="true">'
               '<circle cx="22" cy="22" r="21" fill="rgba(217,180,108,.08)" stroke="rgba(217,180,108,.35)"/>'
               '<path d="M22 32 13.4 23.5a5.6 5.6 0 0 1 7.9-7.9l.7.7.7-.7a5.6 5.6 0 0 1 7.9 7.9Z" fill="none" stroke="#d9b46c" stroke-width="1.6" stroke-linejoin="round"/></svg>'
               '<div><b>Like a few fragrances first</b><span>Tap the heart on any fragrance, here or on '
               'the other pages, to build your scent DNA and get matches.</span></div></div>')
    if rows['popular'] or not likes:
        discover_row('p', 'Popular this week', 'A weekly rotation of the 100 most-rated fragrances in the library',
                     [(i, f'★ {df.at[i, "Rating"]:.2f}') for i in popular_picks(today)])
