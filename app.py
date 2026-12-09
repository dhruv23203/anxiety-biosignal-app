import os
import re
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from watch_infer import load_upload, run
import cloud_sync

st.set_page_config(page_title="StressSense · everyday stress early warning", page_icon=":material/watch:", layout="wide",
                   initial_sidebar_state="auto")

BLUE, RED, GREY, PURPLE, GREEN, AMBER, INK = "#3E6A8A", "#D2553A", "#A79F94", "#8A5A86", "#4C8A5F", "#D99A2B", "#23201B"
PLOT = dict(template="plotly_white", font=dict(family="Inter, sans-serif", size=13), margin=dict(l=10, r=10, t=36, b=10))

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,500;0,9..144,600;0,9..144,700;1,9..144,500&family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,600;9..40,700&display=swap');
html, body, [class*="css"], .stApp, .stApp p, .stApp button, .stApp input { font-family: 'DM Sans', sans-serif; }
.block-container { padding-top: 4.6rem; max-width: 1280px; }
section[data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--border); }
section[data-testid="stSidebar"] * { color: var(--ink); }
.hero { background: linear-gradient(120deg,#0F172A 0%,#1E3A8A 60%,#E5484D 140%); border-radius: 22px;
        padding: 36px 40px; color: white; margin-bottom: 22px; }
.hero h1 { font-size: 2.35rem; font-weight: 800; margin: 0 0 8px 0; color: white; line-height: 1.15; }
.hero p { font-size: 1.08rem; opacity: .92; margin: 0; max-width: 860px; }
.pill { display:inline-block; background: rgba(255,255,255,.16); padding: 4px 12px; border-radius: 99px;
        font-size: .78rem; margin-bottom: 14px; letter-spacing: .4px; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 20px 22px; height: 100%;
        box-shadow: 0 1px 3px rgba(15,23,42,.06); }
.card h3 { font-size: 1.05rem; margin: 6px 0; font-weight: 700; color: var(--ink); }
.card p { color: var(--muted); font-size: .94rem; margin: 0; line-height: 1.5; }
.card .icon b { font-size:1.15rem; }
.card .icon { width:42px; height:42px; border-radius:12px; display:flex; align-items:center; justify-content:center; background: var(--chip); color: var(--accent); margin-bottom:6px; }
.kpi { background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 16px 18px;
       box-shadow: 0 1px 3px rgba(15,23,42,.06); height: 100%; }
.kpi .v { font-size: 1.85rem; font-weight: 800; line-height: 1.1; }
.kpi .l { color: var(--muted); font-size: .84rem; margin-top: 4px; }
.kpi .s { color: var(--muted); font-size: .76rem; margin-top: 2px; }
.status { border-radius: 16px; padding: 16px 18px; color: white; height: 100%; }
.status .v { font-size: 1.7rem; font-weight: 800; }
.status .l { opacity: .9; font-size: .85rem; }
.title { font-size: 1.45rem; font-weight: 780; color: var(--ink); margin: 6px 0 2px 0; }
.sub { color: var(--muted); margin-bottom: 14px; }
.h { font-size: 1.12rem; font-weight: 720; color: var(--ink); margin: 18px 0 6px 0; }
.flow { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
.box { padding: 12px 14px; border-radius: 12px; background:var(--soft); font-weight:600; font-size:.9rem; color:var(--ink); }
.box.blue { background:var(--tblue); } .box.red { background:var(--tred); } .box.green { background:var(--tgreen); }
.box small { display:block; font-weight:400; color:var(--muted); font-size:.78rem; }
.arr { color:var(--muted); font-size:1.3rem; }
.verdict { display:inline-block; padding: 3px 10px; border-radius: 99px; font-size: .8rem; font-weight: 700; }
.note { background:var(--soft); border-left: 3px solid var(--accent); padding: 10px 14px; border-radius: 8px;
        color:var(--ink2); font-size:.9rem; }
.stories { display:flex; gap:18px; overflow-x:auto; padding: 6px 2px 14px 2px; }
.story { text-align:center; min-width: 92px; }
.ring { width:72px; height:72px; border-radius:50%; padding:3px; margin:0 auto;
        background: conic-gradient(#E5484D, #F5A524, #8E4EC6, #3B6FD8, #E5484D); }
.ring .inner { width:100%; height:100%; border-radius:50%; background:var(--card); display:flex; align-items:center;
        justify-content:center; color: var(--accent); border:3px solid var(--card); }
.sl { font-size:.8rem; font-weight:700; color:var(--ink); margin-top:6px; } .sv { font-size:.74rem; color:var(--muted); }
.live { background:var(--card); border:1px solid var(--border); border-radius:18px; padding:18px 20px; box-shadow:0 2px 8px rgba(15,23,42,.06); }
.lrow { font-size:.8rem; letter-spacing:.5px; } .dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; }
.lbig { font-size:2rem; font-weight:800; margin:4px 0 10px 0; }
.track { display:flex; align-items:center; margin: 4px 0 12px 0; }
.stop { font-size:.72rem; color:var(--muted); border:2px solid #CBD5E1; border-radius:99px; padding:3px 9px; white-space:nowrap; }
.stop.on { color:white; background:#30A46C; border-color:#30A46C; } .stop.warn { background:#E5484D; border-color:#E5484D; }
.line { flex:1; height:2px; background:#CBD5E1; min-width:8px; }
.muted { color:var(--muted); font-size:.85rem; }
.swipe { background: var(--swipe); border-radius:18px; padding:20px; text-align:center; margin-bottom:10px; }
.swipe .q { font-size:1.25rem; font-weight:800; color:var(--ink); margin:6px 0; } .swipe .emo { font-size:1.6rem; }
.breath-wrap { display:flex; flex-direction:column; align-items:center; justify-content:center; height:230px;
        background:#0F172A; border-radius:18px; }
.breath { width:90px; height:90px; border-radius:50%; background: radial-gradient(circle,#93C5FD,#3B6FD8);
        animation: breathe 10s ease-in-out infinite; box-shadow:0 0 40px rgba(59,111,216,.6); }
@keyframes breathe { 0% { transform: scale(.7);} 40% { transform: scale(1.5);} 100% { transform: scale(.7);} }
.bt { color:#E2E8F0; margin-top:34px; font-weight:600; }
.eta { background:var(--card); border:1px solid var(--border); border-radius:18px; padding:18px 20px; height:230px; }
.etabig { font-size:1.6rem; font-weight:800; color:#30A46C; margin:4px 0 10px 0; }
.steps .s { display:inline-block; font-size:.8rem; padding:4px 10px; border-radius:99px; background:var(--soft); color:var(--muted); margin:0 6px 8px 0; }
.steps .s.on { background:#DCF5E7; color:#166534; font-weight:700; }
.tile { border-radius:16px; padding:16px 18px; min-height:132px; color:white; box-shadow:0 6px 18px rgba(15,23,42,.18);
        transition: transform .18s ease, box-shadow .18s ease; }
.tile:hover { transform: translateY(-3px); box-shadow:0 12px 26px rgba(15,23,42,.28); }
.tile .ttop { display:flex; justify-content:space-between; align-items:center; }
.tile .ti { width:38px; height:38px; border-radius:11px; background:rgba(255,255,255,.18); display:flex; align-items:center; justify-content:center; }
.tile .dur { font-size:.72rem; font-weight:700; background:rgba(255,255,255,.2); padding:3px 9px; border-radius:99px; }
.tile .tn { font-weight:800; font-size:1.02rem; margin-top:12px; line-height:1.25; }
.tile .td { font-size:.8rem; opacity:.88; margin-top:4px; line-height:1.4; }
.card, .kpi, .live, .eta { transition: transform .18s ease, box-shadow .18s ease, border-color .18s; }
.card:hover, .kpi:hover { transform: translateY(-2px); box-shadow:0 10px 24px rgba(15,23,42,.12); border-color: var(--accent); }
.votes { text-align:center; font-weight:800; padding-top:6px; color:#E5484D; }
.tip { padding-top:6px; color:var(--ink); }
.hi { display:inline-flex; align-items:center; justify-content:center; width:34px; height:34px; border-radius:10px;
      background: var(--chip); color: var(--accent); margin-right:10px; vertical-align:middle; }
.title .hi { width:40px; height:40px; border-radius:12px; }
.brand { display:flex; align-items:center; gap:10px; font-size:1.35rem; font-weight:800; margin: 4px 0 6px 0; }
.brand .logo { width:34px; height:34px; border-radius:10px; display:flex; align-items:center; justify-content:center;
      background: linear-gradient(135deg,#E5484D,#8E4EC6); }
.note svg { vertical-align:-3px; margin-right:4px; }
@media (max-width: 640px) {
  .block-container { padding: 4rem .9rem 2rem .9rem !important; }
  .hero { padding: 22px 20px; border-radius: 18px; }
  .hero h1 { font-size: 1.55rem; }
  .hero p { font-size: .95rem; }
  .title { font-size: 1.25rem; } .title .hi { width:34px; height:34px; }
  .h { font-size: 1.02rem; } .hi { width:30px; height:30px; margin-right:8px; }
  .kpi { padding: 12px 14px; margin-bottom: 8px; } .card { margin-bottom: 8px; } .kpi .v { font-size: 1.45rem; }
  .card { padding: 16px; }
  .stories { gap: 12px; } .story { min-width: 70px; } .ring { width: 58px; height: 58px; }
  .track { overflow-x: auto; padding-bottom: 4px; }
  .lbig { font-size: 1.55rem; }
  .breath-wrap { height: 190px; } .eta { height: auto; }
  .flow { flex-direction: column; align-items: stretch; } .arr { transform: rotate(90deg); text-align:center; }
  .tile { min-height: 0; }
  [data-testid="stHorizontalBlock"] { gap: .6rem !important; }
}
section[data-testid="stSidebar"] [role="radiogroup"] { gap: 2px; width:100%; }
section[data-testid="stSidebar"] [data-testid="stRadio"] > div, section[data-testid="stSidebar"] [data-testid="stRadio"] { width:100%; }
section[data-testid="stSidebar"] [role="radiogroup"] label { width:100%; padding: 9px 12px; border-radius: 10px; margin:0;
      transition: background .15s; cursor:pointer; }
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) { display:none; }
section[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,.06); }
section[data-testid="stSidebar"] [role="radiogroup"] label[data-selected="true"] { background: rgba(229,72,77,.18);
      box-shadow: inset 3px 0 0 #E5484D; }
section[data-testid="stSidebar"] [role="radiogroup"] label p { font-size: .95rem; font-weight: 600; }

/* ---------- identity layer ---------- */
.title, .h, .hero h1, .card h3, .kpi .v, .lbig, .etabig, .brand, .tile .tn, .q, .wk .n { font-family: 'Fraunces', Georgia, serif !important; letter-spacing: -.01em; }
.title { font-size: 1.9rem; font-weight: 600; } .h { font-size: 1.3rem; font-weight: 600; margin-top: 26px; }
.sub { font-size: 1rem; }
.hi { background: transparent !important; width:auto !important; height:auto !important; margin-right:10px; color: var(--accent); }
.hero { background: var(--card) !important; color: var(--ink) !important; border: 1px solid var(--border); border-radius: 6px 28px 6px 28px;
        padding: 40px 44px 34px 44px; position: relative; overflow: hidden; }
.hero h1 { color: var(--ink) !important; font-size: 2.7rem; font-weight: 600; max-width: 820px; }
.hero h1 em { color: var(--accent); font-style: italic; }
.hero p { color: var(--muted) !important; opacity: 1; font-size: 1.08rem; }
.hero .kick { font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; color: var(--accent); font-weight: 700; margin-bottom: 14px; }
.hero .pulse { position:absolute; right:-10px; bottom:8px; width: 420px; opacity:.9; }
.card { border-radius: 14px; box-shadow: none; }
.card .icon { background: transparent; border: 1px solid var(--border); border-radius: 50%; }
.kpi { box-shadow: none; border-radius: 0; border: none; border-top: 2px solid var(--ink); background: transparent; padding: 12px 4px 6px 4px; }
.kpi .v { font-weight: 600; font-size: 2.1rem; }
.card:hover, .kpi:hover { transform: none; box-shadow: none; }
.live { box-shadow: none; border-radius: 14px; }
.eta { border-radius: 14px; }
.breath-wrap { background: var(--soft) !important; border: 1px solid var(--border); border-radius: 14px; }
.breath { background: radial-gradient(circle at 35% 35%, #F2B8A2, var(--accent)) !important; box-shadow: 0 0 0 14px rgba(210,85,58,.10), 0 0 0 30px rgba(210,85,58,.05) !important; }
.bt { color: var(--ink) !important; font-family: 'Fraunces', serif; font-style: italic; font-size: 1.05rem; }
.etabig { color: var(--green) !important; font-weight: 600; }
.steps .s.on { background: rgba(76,138,95,.16); color: var(--green); }
.swipe { background: var(--card) !important; border: 1px dashed var(--accent); border-radius: 14px; }
.swipe .q { font-size: 1.45rem; font-weight: 600; color: var(--ink); }
.tile { border-radius: 14px; box-shadow: none !important; min-height: 140px; }
.tile:hover { transform: rotate(-.6deg) translateY(-2px); }
.tile .ti, .tile .dur { background: rgba(255,255,255,.2); }
.tile .tn { font-size: 1.15rem; font-weight: 600; }
.story { min-width: 84px; }
.ring { background: conic-gradient(var(--rc) calc(var(--p) * 1%), var(--border) 0) !important; padding: 5px !important; }
.ring .inner { background: var(--bg) !important; border: 0 !important; color: var(--ink) !important; }
.sl { color: var(--ink) !important; } .sv { color: var(--muted) !important; }
.stop.on { background: var(--green) !important; border-color: var(--green) !important; }
.stop.warn { background: var(--accent) !important; border-color: var(--accent) !important; }
.status { border-radius: 14px; }
.brand { font-weight: 600; font-size: 1.5rem; }
.brand .logo { background: var(--accent) !important; border-radius: 50% 50% 50% 8px !important; }
section[data-testid="stSidebar"] [role="radiogroup"] label[data-selected="true"] { background: var(--card) !important;
        box-shadow: inset 3px 0 0 var(--accent) !important; }
section[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: var(--soft) !important; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * { color: var(--muted) !important; }
.chat { display:flex; flex-direction:column; gap:8px; padding: 4px 2px; }
.chat-head { display:flex; align-items:center; gap:10px; padding: 4px 2px 10px 2px; border-bottom: 1px solid var(--border); margin-bottom: 8px; }
.chat-head .av { width:36px; height:36px; border-radius:50%; background: var(--green); display:flex; align-items:center; justify-content:center; }
.chat-head b { display:block; color: var(--ink); } .chat-head small { color: var(--green); }
.bub { max-width: 82%; padding: 8px 12px 6px 12px; border-radius: 12px; font-size: .93rem; line-height: 1.45; color: var(--ink); position: relative; }
.bub.me { align-self: flex-end; background: var(--mine); border-top-right-radius: 3px; }
.bub.bot { align-self: flex-start; background: var(--soft); border-top-left-radius: 3px; }
.bub .t { display:block; text-align:right; font-size: .68rem; color: var(--muted); margin-top: 2px; }
.bub .t svg { vertical-align: -2px; margin-left: 2px; }
.wk { display:flex; gap:10px; margin: 6px 0 4px 0; }
.wk .d { text-align:center; } .wk .c { width:34px; height:34px; border-radius:50%; border: 1.5px solid var(--border); display:flex;
        align-items:center; justify-content:center; font-size:.8rem; color: var(--muted); }
.wk .c.on { background: var(--accent); border-color: var(--accent); color: white; font-weight: 700; }
.wk .c.today { border-color: var(--accent); color: var(--accent); font-weight: 700; }
.wk .l { font-size: .7rem; color: var(--muted); margin-top: 3px; }
.badge { display:inline-block; font-size:.68rem; font-weight:700; padding:2px 8px; border-radius:99px; background: #F5D9A8; color:#6B4A0F; margin-left:6px; }
@media (max-width:640px){ .title{font-size:1.5rem;} .hero h1{font-size:1.7rem;} .hero .pulse{display:none;} .h{font-size:1.15rem;} }

.step { display:flex; align-items:center; gap:10px; font-family:'Fraunces',serif; font-size:1.15rem; font-weight:600; color:var(--ink); margin: 2px 0 10px 0; }
.step span { width:26px; height:26px; border-radius:50%; background:var(--accent); color:white; display:flex; align-items:center;
      justify-content:center; font-family:'DM Sans',sans-serif; font-size:.82rem; font-weight:700; }
.step small { font-family:'DM Sans',sans-serif; font-size:.8rem; font-weight:400; color:var(--muted); }
[data-testid="stForm"] { border-radius: 16px !important; padding: 18px 20px !important; }
[data-testid="stMain"] [data-testid="stWidgetLabel"] p { font-size: .82rem !important; font-weight: 600; color: var(--muted) !important; letter-spacing: .01em; }
[data-testid="stNumberInputContainer"], [data-baseweb="input"] { border-radius: 12px !important; }
[data-testid="stNumberInputContainer"] input { font-size: 1.05rem !important; font-weight: 600; }
button[data-testid="stBaseButton-primaryFormSubmit"], button[data-testid="stBaseButton-primaryFormSubmit"] * { background: var(--accent) !important; color: white !important; border-color: var(--accent) !important; }
button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"] { border-radius: 12px; font-weight: 700;
      box-shadow: 0 6px 16px rgba(199,80,47,.25); padding: .6rem 1rem; }
button[data-testid="stBaseButton-secondary"], [data-testid="stButtonGroup"] button { border-radius: 12px !important; }
button[data-testid="stBaseButton-pills"] { border-radius: 99px !important; background: var(--card); color: var(--ink); border-color: var(--border); }
button[data-testid="stBaseButton-pillsActive"] { border-radius: 99px !important; background: var(--chip); color: var(--accent); border-color: var(--accent); }
[data-testid="stSlider"] [role="slider"] { background: var(--accent) !important; box-shadow: 0 0 0 4px rgba(199,80,47,.18); }
.result { background: var(--card); border: 1px solid var(--border); border-radius: 18px; padding: 18px 20px; }
.rtop { display:flex; align-items:center; gap: 18px; }
.rnum { font-family:'Fraunces',serif; font-size: 28px; font-weight: 600; fill: var(--ink); }
.rlab { font-size: 11px; fill: var(--muted); letter-spacing: .1em; text-transform: uppercase; }
.chip { display:inline-block; color:white; font-weight:700; padding: 4px 12px; border-radius: 99px; font-size: .85rem; }
.rmsg { font-family:'Fraunces',serif; font-size: 1.3rem; font-weight: 600; color: var(--ink); margin: 8px 0 4px 0; line-height: 1.25; }
.zbar { position:relative; display:flex; height: 8px; border-radius: 99px; overflow: visible; margin: 18px 0 4px 0; gap: 3px; }
.zbar div { border-radius: 99px; opacity: .85; }
.zbar i { position:absolute; top:-5px; width: 18px; height: 18px; border-radius: 50%; background: var(--card); border: 3px solid var(--ink);
      transform: translateX(-50%); }
.zlab { display:flex; justify-content:space-between; font-size:.72rem; color: var(--muted); }
.ew { margin-top: 14px; padding: 10px 12px; border-radius: 12px; background: var(--soft); color: var(--ink); font-size: .9rem; }
.ew.on { background: rgba(217,154,43,.16); border: 1px solid #D99A2B; }
.tags { display:flex; flex-wrap:wrap; gap: 8px; }
.tag { display:inline-flex; align-items:center; gap:6px; padding: 7px 12px; border-radius: 99px; background: var(--chip); color: var(--ink); font-size: .86rem; }
.tag b { color: var(--accent); margin-left: 4px; } .tag.ok { background: rgba(76,138,95,.14); } .tag svg { color: var(--accent); }
.feedwrap { background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 4px 14px; margin-bottom: 10px; }
.feed { display:flex; align-items:center; gap: 12px; padding: 11px 0; border-bottom: 1px solid var(--border); }
.feed:last-child { border-bottom: 0; }
.fdot { width: 10px; height: 10px; border-radius: 50%; flex: none; }
.fmain { flex: 1; color: var(--ink); font-size: .92rem; } .fmain .muted { font-size: .8rem; }
.fval { font-family:'Fraunces',serif; font-size: 1.3rem; font-weight: 600; }
.js-plotly-plot .plotly .modebar { display: none !important; }
[data-testid="stPlotlyChart"] { background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 8px 10px 4px 10px; }

[data-testid="stTooltipContent"], [data-baseweb="tooltip"] > div, [data-baseweb="tooltip"] { background: var(--card) !important; color: var(--ink) !important; border: 1px solid var(--border); border-radius: 10px; }
[data-baseweb="tooltip"] * { color: var(--ink) !important; background: transparent; }
[data-baseweb="popover"] > div { background: var(--card) !important; border: 1px solid var(--border) !important; border-radius: 12px !important; box-shadow: 0 12px 30px rgba(0,0,0,.25) !important; }
[data-baseweb="popover"] [role="listbox"], [data-baseweb="popover"] ul { background: var(--card) !important; }
[data-baseweb="popover"] [role="option"] { background: var(--card) !important; color: var(--ink) !important; }
[data-baseweb="popover"] [role="option"]:hover, [data-baseweb="popover"] [aria-selected="true"] { background: var(--chip) !important; color: var(--accent) !important; }
[data-baseweb="popover"] [role="option"] * { color: inherit !important; }
[data-testid="stSelectbox"] [data-baseweb="select"] > div { border-radius: 12px !important; border: 1px solid var(--border) !important; }
[data-testid="stFileUploaderDropzone"] { background: var(--soft) !important; border: 1.5px dashed var(--border) !important; border-radius: 14px; }
[data-testid="stFileUploaderDropzone"] * { color: var(--ink) !important; }
[data-testid="stFileUploaderDropzone"] button { background: var(--card) !important; border: 1px solid var(--border) !important; }
[data-testid="stExpander"] details { border-radius: 14px !important; }
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] { background: transparent !important; color: var(--muted) !important; border: 0 !important; }
[data-testid="stNumberInputStepDown"]:hover, [data-testid="stNumberInputStepUp"]:hover { color: var(--accent) !important; }
[data-testid="stButtonGroup"] > div { flex-wrap: wrap; gap: 6px; }
[data-testid="stButtonGroup"] button { border-radius: 99px !important; border: 1px solid var(--border) !important; }
[data-testid="stRadio"] [role="radiogroup"] label > div:first-child { border-color: var(--muted); }
[data-testid="stToggle"] p, [data-testid="stCheckbox"] p { color: var(--ink) !important; }
[data-testid="stHeader"] [data-testid="stToolbar"] * { color: var(--ink) !important; }
[data-testid="stStatusWidget"] * { color: var(--muted) !important; }
.tip { padding-top: 0; flex: 1; }
@media (max-width: 640px) {
  [data-testid="stButtonGroup"] button { flex: 1 1 auto; }
  .result .rtop { flex-direction: column; align-items: flex-start; }
  .rmsg { font-size: 1.15rem; }
  .wk { gap: 6px; } .wk .c { width: 30px; height: 30px; }
  .feed .fval { font-size: 1.1rem; }
  [data-testid="stPlotlyChart"] { padding: 4px; }
  .chat-head small { display:none; }
  .bub { max-width: 92%; }
  .tile { min-height: 0; padding: 14px; } .tile .tn { margin-top: 8px; }
  .stories { padding-bottom: 8px; }
  section[data-testid="stSidebar"] { width: 84vw !important; }
}
[data-testid="stSelectbox"] [role="group"] { background: var(--soft) !important; border: 1px solid var(--border) !important; border-radius: 12px !important; }
[data-testid="stSelectbox"] [role="group"]:focus-within { border-color: var(--accent) !important; }
[data-testid="stSelectbox"] input { background: transparent !important; color: var(--ink) !important; font-weight: 600; }
[data-testid="stSelectbox"] button[aria-haspopup] { background: transparent !important; color: var(--ink) !important; border: 0 !important; }
[data-testid="stSelectboxVirtualDropdown"] { background: var(--card) !important; border: 1px solid var(--border) !important; border-radius: 12px !important;
      box-shadow: 0 14px 34px rgba(0,0,0,.28) !important; padding: 4px !important; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"] { color: var(--ink) !important; border-radius: 8px; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"] * { color: inherit !important; background: transparent !important; }
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover, [data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused],
[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"] { background: var(--chip) !important; color: var(--accent) !important; }
.st-key-mnav { display: none; }
@media (max-width: 640px) {
  .st-key-mnav { display: block; position: sticky; top: 3.3rem; z-index: 50; background: var(--bg); margin: -8px -4px 10px -4px; padding: 6px 4px; }
  .st-key-mnav [data-testid="stButtonGroup"] > div { flex-wrap: nowrap !important; overflow-x: auto; scrollbar-width: none; }
  .st-key-mnav [data-testid="stButtonGroup"] button { flex: 0 0 auto !important; white-space: nowrap; }
  .kpi { padding: 8px 2px 4px 2px; } .kpi .v { font-size: 1.6rem; }
}
.syncok { color: var(--green); font-size: .85rem; margin: 6px 0; }
.ticket { background: var(--card); border: 1px solid var(--border); border-radius: 18px; overflow: hidden; height: 100%; }
.thead { display:flex; justify-content:space-between; align-items:flex-start; padding: 18px 20px 14px 20px; }
.tk { font-size:.72rem; letter-spacing:.12em; text-transform:uppercase; color: var(--muted); font-weight:700; }
.troute { display:flex; align-items:center; gap:10px; margin-top:6px; font-family:'Fraunces',serif; font-size:1.25rem; color: var(--ink); }
.tarrow { display:inline-flex; align-items:center; gap:4px; color: var(--accent); }
.tarrow i { display:inline-block; width:46px; border-top: 2px dashed var(--accent); }
.tbadge { font-size:.72rem; font-weight:700; padding:4px 10px; border-radius:99px; background: var(--chip); color: var(--accent); white-space:nowrap; }
.tperf { position:relative; border-top: 2px dashed var(--border); margin: 0 14px; }
.tperf:before, .tperf:after { content:""; position:absolute; top:-11px; width:20px; height:20px; border-radius:50%; background: var(--bg); border:1px solid var(--border); }
.tperf:before { left:-25px; } .tperf:after { right:-25px; }
.jlist { padding: 16px 20px 4px 20px; }
.jrow { display:flex; gap:14px; }
.jrail { display:flex; flex-direction:column; align-items:center; }
.jdot { width:30px; height:30px; border-radius:50%; display:flex; align-items:center; justify-content:center; flex:none;
        box-shadow: 0 0 0 4px var(--card), 0 0 0 5px var(--border); }
.jline { flex:1; width:2px; background: var(--border); margin: 4px 0; min-height: 22px; }
.jline.dash { background: none; border-left: 2px dashed var(--border); }
.jbody { padding-bottom: 16px; flex:1; }
.jt { display:flex; justify-content:space-between; gap:8px; font-weight:700; color: var(--ink); font-size:.95rem; }
.jchip { font-size:.7rem; font-weight:600; color: var(--muted); border:1px solid var(--border); border-radius:99px; padding:2px 8px; white-space:nowrap; height:fit-content; }
.js { color: var(--muted); font-size:.84rem; margin-top:2px; }
.tfoot { background: var(--soft); padding: 10px 20px; font-size:.84rem; color: var(--ink2); }
.track2 { display:grid; grid-template-columns: repeat(4, 1fr); gap: 0; background: var(--card); border:1px solid var(--border);
        border-radius:18px; padding: 20px 18px 18px 18px; }
.t2 { padding-right: 14px; }
.t2top { display:flex; align-items:center; }
.t2dot { width:34px; height:34px; border-radius:50%; display:flex; align-items:center; justify-content:center; flex:none;
        box-shadow: 0 0 0 4px var(--card), 0 0 0 5px var(--border); }
.t2line { flex:1; height:3px; border-radius:99px; margin-left: 10px; }
.t2:last-child .t2line { display:none; }
.t2n { font-size:.7rem; letter-spacing:.12em; text-transform:uppercase; color: var(--muted); font-weight:700; margin-top:12px; }
.t2t { font-family:'Fraunces',serif; font-size:1.05rem; font-weight:600; color: var(--ink); margin: 2px 0 4px 0; }
.t2d { font-size:.84rem; color: var(--muted); line-height:1.45; min-height: 58px; }
.t2chip { display:inline-block; margin-top:8px; font-size:.75rem; font-weight:700; border:1px solid; border-radius:99px; padding:3px 10px; }
@media (max-width: 640px) {
  .track2 { grid-template-columns: 1fr; padding: 16px; }
  .t2 { display:grid; grid-template-columns: 34px 1fr; column-gap: 12px; padding: 0 0 14px 0; }
  .t2top { grid-row: span 4; flex-direction: column; align-items:center; }
  .t2line { width:3px; height:auto; min-height: 60px; margin: 6px 0 0 0; }
  .t2n { margin-top: 0; } .t2d { min-height: 0; }
  .troute { font-size: 1.02rem; flex-wrap: wrap; } .tarrow i { width: 24px; }
}
.alertbar { border: 1px solid var(--accent); background: rgba(210,85,58,.08); border-radius: 10px; padding: 10px 14px; color: var(--ink); margin: 8px 0; }
</style>
""", unsafe_allow_html=True)

ICONS = {
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "bell": '<path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/><path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10"/><path d="m9 12 2 2 4-4"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "flame": '<path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.07-2.14-.22-4.05 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.15.43-2.29 1-3a2.5 2.5 0 0 0 2.5 2.5z"/>',
    "smile": '<circle cx="12" cy="12" r="10"/><path d="M8 14s1.5 2 4 2 4-2 4-2"/><path d="M9 9h.01M15 9h.01"/>',
    "bulb": '<path d="M9 18h6"/><path d="M10 22h4"/><path d="M15.09 14c.18-.98.65-1.74 1.41-2.5A4.65 4.65 0 0 0 18 8 6 6 0 0 0 6 8c0 1 .23 2.23 1.5 3.5A4.61 4.61 0 0 1 8.91 14"/>',
    "heart": '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/><path d="M3.22 12H9.5l.5-1 2 4.5 2-7 1.5 3.5h5.27"/>',
    "award": '<circle cx="12" cy="8" r="6"/><path d="M15.48 12.89 17 22l-5-3-5 3 1.52-9.11"/>',
    "wind": '<path d="M17.7 7.7a2.5 2.5 0 1 1 1.8 4.3H2"/><path d="M9.6 4.6A2 2 0 1 1 11 8H2"/><path d="M12.6 19.4A2 2 0 1 0 14 16H2"/>',
    "eye": '<path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/>',
    "zap": '<path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z"/>',
    "walk": '<path d="M3 11 22 2l-9 19-2-8-8-2z"/>',
    "drop": '<path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 0 0 7 7z"/>',
    "pen": '<path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/>',
    "timer": '<path d="M10 2h4"/><path d="M12 14l3-3"/><circle cx="12" cy="14" r="8"/>',
    "star": '<path d="M12 2l3.09 6.26L22 9.27l-5 4.87 1.18 6.88L12 17.77l-6.18 3.25L7 14.14 2 9.27l6.91-1.01L12 2z"/>',
    "chat": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "thumb": '<path d="M7 10v12"/><path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z"/>',
    "calendar": '<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>',
    "watch": '<circle cx="12" cy="12" r="6"/><path d="M12 10v2l1 1"/><path d="m16.13 7.66-.81-4.05a2 2 0 0 0-2-1.61h-2.68a2 2 0 0 0-2 1.61l-.78 4.05"/><path d="m7.88 16.36.8 4a2 2 0 0 0 2 1.61h2.72a2 2 0 0 0 2-1.61l.81-4.05"/>',
    "filter": '<path d="M22 3H2l8 9.46V19l4 2v-8.54L22 3z"/>',
    "flask": '<path d="M9 3h6"/><path d="M10 3v6L4 20a1 1 0 0 0 .9 1.5h14.2A1 1 0 0 0 20 20l-6-11V3"/>',
    "clipboard": '<rect x="8" y="2" width="8" height="4" rx="1"/><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/><path d="m9 14 2 2 4-4"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M16 13H8M16 17H8"/>',
    "db": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/><path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
    "left": '<path d="M19 12H5M12 19l-7-7 7-7"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
}


def svg(name, size=20, color="currentColor", sw=2):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round" '
            f'style="vertical-align:-0.18em">{ICONS[name]}</svg>')


def hd(name, text, cls="h"):
    return f'<div class="{cls}"><span class="hi">{svg(name, 22 if cls == "title" else 18)}</span>{text}</div>'


@st.cache_resource
def models():
    return joblib.load("model/watch_models.joblib")


@st.cache_resource
def manual_models():
    return joblib.load("model/manual_models.joblib")


@st.cache_data
def tables():
    r = lambda f: pd.read_csv(f"data/watch/{f}")
    return (pd.read_csv("data/replays.csv"), r("h0_noise_fix.csv"), r("h1_detection.csv"), r("h1_per_subject.csv"),
            r("h1_tests.csv"), r("h2_onset.csv"), r("h2_lead_time.csv"), pd.read_json("data/watch/summary.json",
                                                                                     typ="series"))


@st.cache_data(show_spinner=False)
def analyse_upload(_files, key, ref_mode, ref_min):
    return run(load_upload(_files), models(), ref_mode, ref_min)


def kpi(v, label, color=None, small=""):
    color = color or INK
    return f'<div class="kpi" style="border-top-color:{color}"><div class="v" style="color:{color}">{v}</div><div class="l">{label}</div>' \
           f'<div class="s">{small}</div></div>'


def card(icon, t, p):
    return f'<div class="card"><div class="icon">{svg(icon, 22) if icon in ICONS else f"<b>{icon}</b>"}</div><h3>{t}</h3><p>{p}</p></div>'


def manual_score(hr_now, hr_3, hrv_now, t_now, t_3, hr_rest, hrv_rest, use_t=True, explain=True):
    """Score one manual check with the validated 4-feature model. Returns (x, clipped, p, po, contrib)."""
    mm = manual_models(); F = mm["features"]; rng = mm["ranges"]
    x = {"hr_delta": hr_now - hr_rest, "hr_trend": hr_now - hr_3, "hrv_ratio": hrv_now / max(hrv_rest, 1),
         "temp_trend": (t_now - t_3) if use_t else 0.0}
    clipped = {k: float(np.clip(v, rng[k][0], rng[k][1])) for k, v in x.items()}
    X = pd.DataFrame([clipped])[F]
    p = float(mm["models"]["detect"].predict_proba(X)[0, 1])
    po = float(mm["models"]["onset"].predict_proba(X)[0, 1])
    calm = {"hr_delta": 0.0, "hr_trend": 0.0, "hrv_ratio": 1.0, "temp_trend": 0.0}
    contrib = {}
    for f in (F if explain else []):
        X2 = X.copy(); X2[f] = calm[f]
        contrib[f] = p - float(mm["models"]["detect"].predict_proba(X2)[0, 1])
    return x, clipped, p, po, contrib


DEMO_DAY = [  # time, hr_now, hr_3min_ago, hrv_now, temp_now, temp_3min_ago, felt (1-10), activity, note
    ("07:40", 66, 66, 64, 33.6, 33.6, 2, "Sitting / still", "woke up"),
    ("08:35", 104, 98, 41, 33.0, 33.1, 4, "Walking", "rushing to class"),
    ("09:20", 73, 72, 57, 33.5, 33.5, 3, "Sitting / still", "lecture"),
    ("10:45", 79, 76, 50, 33.3, 33.4, 6, "Sitting / still", "quiz announced"),
    ("11:10", 96, 91, 37, 33.0, 33.3, 8, "Sitting / still", "quiz"),
    ("11:40", 78, 84, 51, 33.4, 33.2, 5, "Sitting / still", "after a 2-min reset"),
    ("13:15", 70, 70, 61, 33.7, 33.7, 2, "Sitting / still", "lunch with friends"),
    ("15:30", 78, 75, 52, 33.4, 33.5, 5, "Sitting / still", "lab deadline"),
    ("16:05", 89, 83, 42, 33.1, 33.4, 7, "Sitting / still", "project viva"),
    ("17:30", 118, 112, 30, 33.9, 33.8, 3, "Exercising", "badminton"),
    ("19:45", 69, 69, 62, 33.6, 33.6, 2, "Sitting / still", "dinner"),
    ("22:30", 72, 70, 58, 33.5, 33.5, 4, "Sitting / still", "scrolling in bed"),
]


def load_demo_day(ss):
    ss.setdefault("hr_rest", 68); ss.setdefault("hrv_rest", 60)
    ss.history = []
    for t, hn, h3, hv, tn, t3, feel, act, note in DEMO_DAY:
        if act != "Sitting / still":
            ss.history.append({"time": t + ":00", "stress": np.nan, "early_warning": np.nan,
                               "status": "Not scored (active)", "you_felt": feel, "hr": hn, "note": note})
            continue
        _, _, p, po, _ = manual_score(hn, h3, hv, tn, t3, ss.hr_rest, ss.hrv_rest, explain=False)
        ss.history.append({"time": t + ":00", "stress": round(p * 100), "early_warning": round(po / .064, 1),
                           "status": status_of(p)[0], "you_felt": feel, "hr": hn, "note": note})


def status_of(p):
    if p is None or np.isnan(p):
        return "No reading", GREY
    return ("Calm", GREEN) if p < .3 else (("Rising", AMBER) if p < .5 else ("Stressed", RED))


replays, noisefix, h1, h1per, h1tests, h2, lead, summ = tables()
nf = noisefix.set_index(["method", "condition"])

with st.sidebar:
    st.markdown(f'<div class="brand"><span class="logo">{svg("heart", 18, "white", 2.2)}</span>StressSense</div>',
                unsafe_allow_html=True)
    st.caption("Everyday stress early-warning from a smartwatch · Group 26 · IIIT Delhi")
    NAV = {"Overview": "home", "Today": "today", "Check my stress now": "monitor_heart", "My stress timeline": "timeline",
           "Fixing noisy wrist data": "tune", "Hypotheses H1 & H2": "science", "Validation & model card": "verified",
           "Methods": "description"}
    page = st.radio("Go to", list(NAV), format_func=lambda k: f":material/{NAV[k]}: {k}", label_visibility="collapsed",
                    key="nav")
    st.markdown("---")
    if "dark" not in st.session_state:
        st.session_state.dark = True
    st.toggle("Dark mode", key="dark", help="Switch between light and dark appearance")
    _ss = st.session_state
    if _ss.get("_sync_key"):
        st.markdown(f"<div class='syncok'>● Synced as <b>{_ss.get('_sync_name', '')}</b></div>", unsafe_allow_html=True)
        if st.button("Sign out of sync", icon=":material/logout:", width="stretch"):
            for k in ("_sync_key", "_sync_last", "_sync_name"):
                _ss.pop(k, None)
            st.rerun()
    else:
        with st.popover("Sync across devices", icon=":material/cloud_sync:", width="stretch"):
            if not cloud_sync.enabled():
                st.caption("Cloud sync isn't set up on this deployment yet. Add the Upstash Redis secrets to turn it on.")
            else:
                st.caption("Pick a name and a 4+ digit PIN. Use the same pair on your phone and laptop to see the "
                           "same checks, moods and resets.")
                with st.form("sync"):
                    nm = st.text_input("Sync name", max_chars=40)
                    pin = st.text_input("PIN", type="password", max_chars=12)
                    if st.form_submit_button("Connect", type="primary", width="stretch"):
                        if len(nm.strip()) < 3 or len(pin) < 4:
                            st.error("Name needs 3+ characters and PIN 4+ digits.")
                        else:
                            try:
                                found = cloud_sync.load(_ss, cloud_sync.key_for(nm, pin))
                                _ss["_sync_name"] = nm.strip()
                                st.toast("Welcome back. Your data is loaded." if found else
                                         "New sync profile created. Changes now save automatically.",
                                         icon=":material/cloud_done:")
                                st.rerun()
                            except Exception:
                                st.error("Couldn't reach the sync server. Your data stays on this device for now.")
    st.caption("Needs only a wrist device. Chest-strap ECG was used once, during training, as ground truth. "
               "Research prototype, not a medical device.")

DARK = st.session_state.dark
INK = "#EEE7DA" if DARK else "#23201B"
_grid, _mut, _card = ("#2E2922", "#A39888", "#1E1B16") if DARK else ("#ECE4D7", "#7A7064", "#FFFDF9")
_t = go.layout.Template(pio.templates["plotly_dark" if DARK else "plotly_white"])
_t.layout.update(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", size=13, color=INK),
    title=dict(font=dict(family="Fraunces, Georgia, serif", size=17, color=INK), x=0, xanchor="left", y=.97),
    colorway=[RED, BLUE, GREEN, AMBER, PURPLE, GREY],
    xaxis=dict(fixedrange=True, showgrid=False, zeroline=False, showline=True, linecolor=_grid, ticks="", tickfont=dict(color=_mut, size=12),
               title=dict(font=dict(color=_mut, size=12))),
    yaxis=dict(fixedrange=True, gridcolor=_grid, griddash="dot", zeroline=False, showline=False, ticks="", tickfont=dict(color=_mut, size=12),
               title=dict(font=dict(color=_mut, size=12))),
    legend=dict(orientation="h", x=0, y=1.12, bgcolor="rgba(0,0,0,0)", font=dict(color=_mut, size=12), itemsizing="constant"),
    hoverlabel=dict(bgcolor=_card, bordercolor=_grid, font=dict(family="DM Sans, sans-serif", color=INK, size=13)),
    barcornerradius=6, bargap=.28, bargroupgap=.08, dragmode=False,
)
pio.templates["stresssense"] = _t
NOZOOM = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False, "staticPlot": False}
PLOT = dict(template="stresssense", margin=dict(l=8, r=8, t=44, b=8))
V = (dict(bg="#15130F", card="#1E1B16", border="#342F27", ink="#EEE7DA", ink2="#D6CDBE", muted="#A39888",
          soft="#26221C", chip="rgba(240,138,106,.14)", accent="#EE8662", hdr="rgba(21,19,15,.85)", side="#100E0B",
          swipe="#1E1B16", tblue="#1F2A33", tred="#3A221B", tgreen="#1D2B21", green="#7FB98F", mine="#3A2A22")
     if DARK else
     dict(bg="#F7F3EC", card="#FFFDF9", border="#E6DDCF", ink="#23201B", ink2="#3D3730", muted="#7A7064",
          soft="#EFE8DC", chip="#F6E3DA", accent="#C7502F", hdr="rgba(247,243,236,.88)", side="#EFE8DC",
          swipe="#FFFDF9", tblue="#E4ECF1", tred="#F7E1D9", tgreen="#E2EEE4", green="#3F7A51", mine="#F6DCCF"))
css = ":root{" + "".join(f"--{k}:{v};" for k, v in V.items()) + "}"
css += """
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: var(--bg); color: var(--ink); }
header[data-testid="stHeader"] { background: var(--hdr); backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
        border-bottom: 1px solid var(--border); height: 3.25rem; }
[data-testid="stMain"] [data-testid="stMarkdownContainer"], [data-testid="stMain"] label,
[data-testid="stMain"] [data-testid="stWidgetLabel"] p, [data-testid="stMain"] h1, [data-testid="stMain"] h2,
[data-testid="stMain"] h3, [data-testid="stMain"] li { color: var(--ink); }
[data-testid="stMain"] [data-testid="stCaptionContainer"], [data-testid="stMain"] small { color: var(--muted) !important; }
[data-testid="stMain"] .tile *,
[data-testid="stMain"] .status * { color: white; }
[data-testid="stMain"] .bt { color: #E2E8F0; }
[data-baseweb="input"], [data-baseweb="input"] > div, [data-baseweb="select"] > div, [data-baseweb="textarea"],
[data-testid="stNumberInputContainer"], textarea, input { background: var(--soft) !important; color: var(--ink) !important;
        border-color: var(--border) !important; }
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] { background: var(--soft); color: var(--ink); }
button[data-testid="stBaseButton-secondary"], button[data-testid="stBaseButton-secondaryFormSubmit"] {
        background: var(--card); color: var(--ink); border: 1px solid var(--border); }
button[data-testid="stBaseButton-secondary"]:hover { border-color: var(--accent); color: var(--accent); }
button[data-testid="stBaseButton-pills"], button[data-testid="stBaseButton-segmented_control"] {
        background: var(--card); color: var(--ink); border-color: var(--border); }
[data-testid="stExpander"] details, [data-testid="stForm"], [data-testid="stChatMessage"],
[data-testid="stVerticalBlockBorderWrapper"] { background: var(--card); border-color: var(--border) !important; }
[data-testid="stChatInput"], [data-testid="stChatInput"] > div { background: var(--soft) !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--ink); }
[data-testid="stTabs"] button p { color: var(--muted); } [data-testid="stTabs"] button[aria-selected="true"] p { color: var(--ink); }
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] { color: var(--ink); }
[data-testid="stBottom"] > div { background: var(--bg); }
hr { border-color: var(--border); }
[data-testid="stButtonGroup"] button { background: var(--card); color: var(--ink); border-color: var(--border); }
[data-testid="stButtonGroup"] button p { color: var(--ink); }
[data-testid="stButtonGroup"] button[aria-checked="true"] { background: var(--chip); border-color: var(--accent); }
[data-testid="stButtonGroup"] button[aria-checked="true"] p { color: var(--accent); font-weight: 600; }
[data-testid="stFeedbackButton"] { color: var(--muted); }
[data-testid="stFeedbackButton"]:hover, [data-testid="stFeedbackButton"][aria-checked="true"] { color: #F5A524; }
[data-testid="stAlertContainer"] p, [data-testid="stAlertContainer"] li { color: var(--ink); }
[data-baseweb="popover"] ul, [data-baseweb="popover"] li, [data-baseweb="menu"] { background: var(--card); color: var(--ink); }
[data-baseweb="popover"] li:hover { background: var(--soft); }
[data-baseweb="select"] span, [data-baseweb="select"] div { color: var(--ink); }
[data-testid="stPopover"] button, [data-testid="stPopoverButton"] { background: var(--card) !important; color: var(--ink) !important; border-color: var(--border) !important; }
[data-testid="stPopover"] button * { color: var(--ink) !important; }
[data-testid="stPopoverBody"] { background: var(--card) !important; color: var(--ink); border-color: var(--border) !important; }
[data-testid="stToast"] { background: var(--card); color: var(--ink); border: 1px solid var(--border); }
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"], [data-testid="stSliderThumbValue"] { color: var(--muted); }
[data-testid="stCheckbox"] p, [data-testid="stRadio"] p { color: var(--ink); }
[data-testid="stTooltipIcon"] svg { stroke: var(--muted); }
.stop { color: var(--muted); border-color: var(--border); } .line { background: var(--border); }
[data-baseweb="select"] > div > div, [data-baseweb="select"] [role="presentation"] { background: transparent !important; }
[data-baseweb="select"] svg { fill: var(--ink); color: var(--ink); }
[data-baseweb="select"] > div > div:last-child, [data-baseweb="select"] > div > div:last-child * { background: transparent !important; background-color: transparent !important; }
[data-testid="stSelectbox"] [data-baseweb="select"] > div { background: var(--soft) !important; }
[data-testid="stChatInputTextArea"] { color: var(--ink) !important; }
[data-testid="stChatInputTextArea"]::placeholder, input::placeholder, textarea::placeholder { color: var(--muted) !important; opacity: 1; }
[data-testid="stChatInputSubmitButton"] { color: var(--ink); }
[data-testid="stExpandSidebarButton"], [data-testid="stExpandSidebarButton"] *, [data-testid="stToolbar"] button,
[data-testid="stToolbar"] button * { color: var(--ink) !important; }
"""
if DARK:
    css += '[data-testid="stDataFrame"], [data-testid="stTable"] { filter: invert(.92) hue-rotate(180deg); }'
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

SHORT = {"Overview": "Home", "Today": "Today", "Check my stress now": "Check", "My stress timeline": "Timeline",
         "Fixing noisy wrist data": "Noise fix", "Hypotheses H1 & H2": "H1 & H2", "Validation & model card": "Validation",
         "Methods": "Methods"}
st.session_state.nav_m = page
with st.container(key="mnav"):
    st.segmented_control("Section", list(NAV), key="nav_m", label_visibility="collapsed",
                         format_func=lambda k: f":material/{NAV[k]}: {SHORT[k]}",
                         on_change=lambda: st.session_state.update(nav=st.session_state.nav_m or page))

# ======================================================================= OVERVIEW
if page.endswith("Overview"):
    st.markdown(f"""<div class="hero"><div class="kick">Computing for Medicine · Group 26</div>
    <h1>Your watch already knows you're stressed. <em>We just listen a few minutes earlier.</em></h1>
    <p>StressSense reads the pulse, sweat, skin temperature and movement from an everyday wristband, throws away the
    minutes it can't trust, and tells you how you're doing compared with your own calm self. No chest strap, no lab.</p>
    <svg class="pulse" viewBox="0 0 420 70" fill="none"><path d="M0 48 H120 l12 -4 l10 6 l14 -40 l16 62 l12 -34 l10 10 H260 c20 0 26 -14 40 -14 s22 14 40 14 H420"
    stroke="var(--accent)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" opacity=".55"/></svg></div>""", unsafe_allow_html=True)
    k = st.columns(4)
    k[0].markdown(kpi(f"{nf.loc[('Naive wrist (mid-term method)','Stress'),'MAE_bpm']:.1f} → "
                      f"{nf.loc[('Robust beats + reliability gate','Stress'),'MAE_bpm']:.1f}",
                      "wrist heart-rate error under stress (bpm)", RED, "checked against chest ECG"), unsafe_allow_html=True)
    fin = h1.set_index('config').loc['FINAL: cleaned, drift-robust, normalised RF']
    k[1].markdown(kpi(f"{fin.AUROC:.2f}", "stress detection AUROC (H1)", BLUE,
                      f"unseen people · {fin.false_alarm_other_calm*100:.0f}% false alarms when relaxed"),
                  unsafe_allow_html=True)
    k[2].markdown(kpi(f"{h2.AUROC.iloc[0]:.2f}", "onset prediction AUROC (H2)", PURPLE,
                      f"persistence {h2.AUROC.iloc[2]:.2f} · chance 0.50"), unsafe_allow_html=True)
    k[3].markdown(kpi(f"{summ['lead_time_median_min']:.1f} min", "median early-warning lead time", GREEN,
                      f"{int(summ['detected_onsets'])} of 15 onsets warned"), unsafe_allow_html=True)

    st.markdown('<div class="h">How the chest data helps without the user wearing one</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    def journey(kick, frm, to, badge, steps, foot):
        rows = ""
        for i, (ic, t, sub, chip, colr, dashed) in enumerate(steps):
            last = i == len(steps) - 1
            line = "" if last else ('<i class="jline dash"></i>' if dashed else '<i class="jline"></i>')
            rows += (f'<div class="jrow"><div class="jrail"><span class="jdot" style="background:{colr}">'
                     f'{svg(ic, 15, "white", 2.2)}</span>{line}</div>'
                     f'<div class="jbody"><div class="jt">{t}<span class="jchip">{chip}</span></div>'
                     f'<div class="js">{sub}</div></div></div>')
        return (f'<div class="ticket"><div class="thead"><div><div class="tk">{kick}</div>'
                f'<div class="troute"><b>{frm}</b><span class="tarrow">{svg("walk", 14)}<i></i></span><b>{to}</b></div></div>'
                f'<span class="tbadge">{badge}</span></div><div class="tperf"></div><div class="jlist">{rows}</div>'
                f'<div class="tfoot">{foot}</div></div>')

    c1.markdown(journey("Training · happens once, in the lab", "Lab", "Reliability model", "15 people",
        [("watch", "Wrist band records", "pulse 64 Hz · sweat · skin temp · motion", "E4 watch", RED, False),
         ("heart", "Chest ECG records the same minutes", "700 Hz, the true heartbeat, lab only", "teacher", BLUE, True),
         ("filter", "Compare minute by minute", "wrist HR vs chest HR, within 5 bpm = trustworthy", "60 s windows", PURPLE, False),
         ("cpu", "Learn when the wrist is wrong", "a model that spots motion junk from the wrist alone", "done once", GREEN, False)],
        "The chest strap teaches; it is never needed again."), unsafe_allow_html=True)
    c2.markdown(journey("Everyday use · runs every 10 s", "Your watch", "Stress score", "live",
        [("watch", "Your watch data arrives", "pulse, sweat, temperature, motion", "0 s", RED, False),
         ("shield", "Clean it and rate reliability", "bad minutes are dropped, walking is not scored", "~1 s", AMBER, False),
         ("smile", "Compare with your calm self", "your own normal, not other people's", "personal", PURPLE, False),
         ("bell", "Stress level + early warning", "calm · rising · stressed, plus a heads-up 1–5 min ahead", "delivered", GREEN, False)],
        "Exercise or a loose strap does not trigger false alarms."), unsafe_allow_html=True)

    st.markdown('<div class="h">What it gives you</div>', unsafe_allow_html=True)
    c = st.columns(3)
    c[0].markdown(card("chart", "Stress timeline", "A 0 to 1 stress score for every minute of your recording, with "
                       "calm, rising and stressed zones."), unsafe_allow_html=True)
    c[1].markdown(card("bell", "Early warning", "Flags the minutes when your body is drifting towards a stress episode, "
                       "typically about 3 minutes before it starts."), unsafe_allow_html=True)
    c[2].markdown(card("shield", "Signal-quality check", "Shows how much of your data was reliable, so you know when to "
                       "trust the reading."), unsafe_allow_html=True)
    st.write("")

    def _go(target):
        st.session_state.nav = target

    c = st.columns([1, 1, 2])
    c[0].button("Check my stress now", icon=":material/monitor_heart:", type="primary", width="stretch", on_click=_go,
                args=("Check my stress now",))
    c[1].button("See a stress timeline", icon=":material/timeline:", width="stretch", on_click=_go,
                args=("My stress timeline",))

# ======================================================================= TODAY (home for daily use)
elif page.endswith("Today"):
    ss = st.session_state
    ss.setdefault("history", []); ss.setdefault("moods", []); ss.setdefault("resets", 0)
    ss.setdefault("ratings", {}); ss.setdefault("votes", {}); ss.setdefault("chat", [])
    hist = pd.DataFrame(ss.history)
    scored = hist.dropna(subset=["stress"]) if len(hist) else hist
    last_p = (scored.stress.iloc[-1] / 100) if len(scored) else np.nan
    lab, colr = status_of(last_p)
    hour = pd.Timestamp.now(tz="Asia/Kolkata").hour
    hello = ("Morning. How did you sleep?" if hour < 12 else ("Afternoon. Hanging in there?" if hour < 17
             else ("Evening. Time to wind down?" if hour < 22 else "Still up? Let's keep it gentle.")))
    st.markdown(f'<div class="title">{hello}</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub">One quick check, one small reset. That is usually enough. Nothing here leaves this '
                'browser unless you export it.</div>', unsafe_allow_html=True)

    # ---- stories row
    checks = len(scored); calm_share = (scored.stress < 30).mean() * 100 if checks else 0
    nb = sum([checks >= 1, checks >= 5, ss.resets >= 1, ss.resets >= 3, len(ss.moods) >= 3])
    stories = [("chart", "Checks", f"{checks} of 3" if checks < 3 else "Goal met", min(checks / 3, 1) * 100, "#3E6A8A"),
               ("flame", "Resets", f"{ss.resets} of 2", min(ss.resets / 2, 1) * 100, "#D2553A"),
               ("smile", "Calm time", f"{calm_share:.0f}%" if checks else "—", calm_share if checks else 0, "#4C8A5F"),
               ("pen", "Check-ins", f"{len(ss.moods)} of 3", min(len(ss.moods) / 3, 1) * 100, "#8A5A86"),
               ("heart", "Resting HR", f"{ss.get('hr_rest', 68)} bpm", 100 if "hr_rest" in ss else 0, "#D99A2B"),
               ("award", "Badges", f"{nb} of 5", nb * 20, "#7A7064")]
    st.markdown('<div class="stories">' + "".join(
        f'<div class="story"><div class="ring" style="--p:{pc:.0f};--rc:{rc}"><div class="inner">{svg(i, 24)}</div></div>'
        f'<div class="sl">{t}</div><div class="sv">{v}</div></div>' for i, t, v, pc, rc in stories) + '</div>',
        unsafe_allow_html=True)

    top = st.columns([1.25, 1], gap="large")
    # ---- live status (journey-style)
    with top[0]:
        last_time = scored.time.iloc[-1] if checks else "—"
        st.markdown(f"""<div class="live"><div class="lrow"><span class="dot" style="background:{colr}"></span>
        <b>LIVE STATUS</b><span class="muted"> · last check {last_time}</span></div>
        <div class="lbig" style="color:{colr}">{lab if checks else 'Not checked yet'}</div>
        <div class="track">
          <div class="stop {'on' if checks else ''}">Baseline set</div><div class="line"></div>
          <div class="stop {'on' if checks else ''}">Checked</div><div class="line"></div>
          <div class="stop {'on' if (checks and last_p >= .3) else ''}">Rising</div><div class="line"></div>
          <div class="stop {'on warn' if (checks and last_p >= .5) else ''}">Stressed</div><div class="line"></div>
          <div class="stop {'on' if ss.resets else ''}">Reset done</div></div>
        <div class="muted">{'Next check suggested in 15 min.' if checks and last_p < .3 else ('Try a 2-minute reset, then re-check.' if checks else 'Start with a quick check.')}</div>
        </div>""", unsafe_allow_html=True)
        ss.setdefault("alert_at", 50)
        b1, b2 = st.columns([1, 1.4])
        b1.button("Check now", icon=":material/monitor_heart:", type="primary", width="stretch",
                  on_click=lambda: ss.update(nav="Check my stress now"))
        with b2.popover(f"Alert me above {ss.get('alert_at', 50)}%", icon=":material/notifications:", width="stretch"):
            st.slider("Warn me when a check comes back above", 30, 90, key="alert_at", step=5, format="%d%%")
            st.caption("Like a price alert, but for stress. You'll see a banner on the check screen when you cross it.")
    # ---- swipe mood check-in
    with top[1]:
        st.markdown('<div class="swipe"><div class="muted">no wrong answers</div><div class="q">Honestly, how are you right now?</div>'
                    '<div class="muted">Your answer trains your own baseline over time.</div></div>', unsafe_allow_html=True)
        MOODS = {"Calm": (2, "sentiment_satisfied"), "Okay": (5, "sentiment_neutral"), "Tense": (8, "sentiment_stressed")}

        def _mood():
            m = ss.get("mood_pick")
            if m:
                ss.moods.append({"time": pd.Timestamp.now(tz="Asia/Kolkata").strftime("%H:%M"), "feel": MOODS[m][0]})
                st.toast("Noted. Thanks for being honest.", icon=":material/check_circle:")
                ss.mood_pick = None
        st.segmented_control("Mood", list(MOODS), key="mood_pick", on_change=_mood, width="stretch",
                             label_visibility="collapsed", format_func=lambda m: f":material/{MOODS[m][1]}: {m}")
        if ss.moods:
            st.caption(f"{len(ss.moods)} check-ins today · last: {ss.moods[-1]['time']}")

    # ---- reset with ETA tracker
    st.markdown(hd("timer", "Take two minutes"), unsafe_allow_html=True)
    r1, r2 = st.columns([1, 1.3], gap="large")
    with r1:
        st.markdown("""<div class="breath-wrap"><div class="breath"></div><div class="bt">Breathe in 4 s · out 6 s</div></div>""",
                    unsafe_allow_html=True)
    with r2:
        st.markdown("""<div class="eta"><div class="muted">arriving in</div>
        <div class="etabig">Calmer in ~2 min</div>
        <div class="steps"><span class="s on">① Sit back</span><span class="s on">② Slow breathing ×12</span>
        <span class="s">③ Relax shoulders</span><span class="s">④ Re-check</span></div>
        <div class="muted">Slow breathing at about 6 breaths per minute is one of the fastest ways to lower heart rate
        and raise HRV.</div></div>""", unsafe_allow_html=True)
        if st.button("I finished a reset", icon=":material/task_alt:", width="stretch"):
            ss.resets += 1
            st.toast(f"That's {ss.resets} today. Your future self says thanks.", icon=":material/local_fire_department:")

    # ---- recommendation rows
    st.markdown(hd("star", 'Worth a try' + (f', since you\'re {lab.lower()}' if checks else ' tonight')),
                unsafe_allow_html=True)
    library = [("Paced breathing", "2 min", "wind", "in 4 s, out 6 s, 12 rounds", "#3E6A8A"),
               ("Box breathing", "3 min", "activity", "4 in · 4 hold · 4 out · 4 hold", "#3F7A6B"),
               ("5-4-3-2-1 grounding", "2 min", "eye", "name 5 things you see, 4 you feel…", "#8A5A86"),
               ("Muscle release", "5 min", "zap", "tense and release, feet to face", "#B9772A"),
               ("Walk it off", "10 min", "walk", "easy walk, no phone", "#4C8A5F"),
               ("Cold-water splash", "1 min", "drop", "cool water on face and wrists", "#4A7E96"),
               ("Write it down", "5 min", "pen", "3 lines: what, why, next step", "#C7502F")]
    order = library if not checks or last_p < .5 else [library[0], library[5], library[2], library[1]] + library[3:5] + [library[6]]
    cols = st.columns(4) + st.columns(4)
    for c, (name, dur, ic, desc, bg) in zip(cols, order):
        top_pick = ss.ratings and name == max(ss.ratings, key=ss.ratings.get)
        c.markdown(f'<div class="tile" style="background:{bg}">'
                   f'<div class="ttop"><span class="ti">{svg(ic, 22, "white")}</span><span class="dur">{dur}</span></div>'
                   f'<div class="tn">{name}{"<span class=badge>your #1</span>" if top_pick else ""}</div>'
                   f'<div class="td">{desc}</div></div>', unsafe_allow_html=True)
        r = c.feedback("stars", key=f"rate_{name}")
        if r is not None:
            ss.ratings[name] = r + 1
    if ss.ratings:
        best = max(ss.ratings, key=ss.ratings.get)
        st.caption(f"Your top-rated reset: **{best}** ({ss.ratings[best]}★). We'll show it first next time.")

    # ---- coach chat + community tips
    cc1, cc2 = st.columns([1.2, 1], gap="large")
    with cc1:
        st.markdown(hd("chat", "Talk it through"), unsafe_allow_html=True)
        box = st.container(height=360, border=True)
        now = lambda: pd.Timestamp.now(tz="Asia/Kolkata").strftime("%H:%M")
        if not ss.chat:
            ss.chat.append(("assistant", "Hey. I'm here whenever you need a minute. Ask what your score means, or tap one "
                            "of the replies below.", now()))

        def answer(q):
            ql = q.lower()
            if any(w in ql for w in ("score", "mean", "result", "level")):
                return (f"Your last check was **{lab}** ({scored.stress.iloc[-1]:.0f}%). Under 30% is calm, 30–50% "
                        "rising, over 50% stressed. It compares you with your own normal, not with other people."
                        if checks else "You haven't checked yet. Tap **Check now** above and I'll explain the result.")
            if any(w in ql for w in ("calm", "relax", "help", "breath", "panic", "anxious")):
                return "Let's do the 2-minute reset together: breathe in for 4, out for 6, twelve times. Then re-check."
            if any(w in ql for w in ("accurate", "trust", "reliable", "work")):
                return ("On people it never saw, detection AUROC is about 0.96 in the lab and 0.72 on a second dataset. "
                        "It is a self-awareness aid, not a diagnosis.")
            if any(w in ql for w in ("hrv", "variability")):
                return "HRV is the beat-to-beat variation of your heart. It usually drops when you're stressed and rises when you relax."
            if any(w in ql for w in ("doctor", "help me", "suicid", "hurt")):
                return ("If you feel overwhelmed or unsafe, please reach out now. In India you can call the Tele-MANAS "
                        "helpline 14416 (24×7, free). You're not alone.")
            return "I can explain your score, suggest a reset, or tell you how accurate the model is. Try a quick reply below."
        qr = st.columns(3)
        quick = None
        for i, q in enumerate(("What does my score mean?", "Help me calm down", "How accurate is this?")):
            if qr[i].button(q, key=f"qr{i}", width="stretch"):
                quick = q
        typed = st.chat_input("Message your coach…")
        q = typed or quick
        if q:
            ss.chat.append(("user", q, now())); ss.chat.append(("assistant", answer(q), now()))
        tick = ('<svg width="16" height="11" viewBox="0 0 16 11" fill="none" stroke="#4A9FD8" stroke-width="1.6" '
                'stroke-linecap="round"><path d="M1 6l3 3 6-7M6 9l1 0 6-7"/></svg>')
        html = (f'<div class="chat-head"><div class="av">{svg("heart", 18, "white")}</div><div><b>Calm coach</b>'
                f'<small>online · replies instantly</small></div></div><div class="chat">')
        for m in ss.chat[-10:]:
            role, msg, t = (m + ("",))[:3] if len(m) == 2 else m
            msg = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", msg)
            html += (f'<div class="bub {"me" if role == "user" else "bot"}">{msg}<span class="t">{t}'
                     f'{tick if role == "user" else ""}</span></div>')
        box.markdown(html + "</div>", unsafe_allow_html=True)
    with cc2:
        st.markdown(hd("thumb", "What helped other people"), unsafe_allow_html=True)
        tips = ["Breathe out longer than you breathe in.", "Put the phone face-down for 10 minutes.",
                "Drink a glass of water before your next task.", "Name the feeling: 'I notice I'm tense'.",
                "Stand up and roll your shoulders 5 times.", "Plan the next small step, not the whole task."]
        for t in sorted(tips, key=lambda t: -ss.votes.get(t, 0)):
            row = st.container(horizontal=True, vertical_alignment="center", gap="small")
            if row.button(str(ss.votes.get(t, 0)), icon=":material/arrow_upward:", key=f"up_{t}"):
                ss.votes[t] = ss.votes.get(t, 0) + 1; st.rerun()
            row.markdown(f"<div class='tip'>{t}</div>", unsafe_allow_html=True)
        st.caption("Upvote what works for you. The best ones float to the top.")

    # ---- weekly wrap + data
    st.markdown(hd("calendar", "Your week so far"), unsafe_allow_html=True)
    today = pd.Timestamp.now(tz="Asia/Kolkata")
    days = pd.date_range(today.normalize() - pd.Timedelta(days=today.dayofweek), periods=7)
    active = checks + ss.resets + len(ss.moods) > 0
    st.markdown('<div class="wk">' + "".join(
        f'<div class="d"><div class="c {"on" if (d.date() == today.date() and active) else ("today" if d.date() == today.date() else "")}">'
        f'{d.day}</div><div class="l">{d.strftime("%a")[0]}</div></div>' for d in days) + '</div>', unsafe_allow_html=True)
    st.caption("Show up once a day and the circle fills in. Streaks are about noticing, not perfection.")
    w = st.columns(4)
    w[0].markdown(kpi(str(checks), "stress checks", BLUE), unsafe_allow_html=True)
    w[1].markdown(kpi(f"{scored.stress.mean():.0f}%" if checks else "—", "average stress level", RED), unsafe_allow_html=True)
    w[2].markdown(kpi(str(ss.resets), "resets completed", GREEN), unsafe_allow_html=True)
    w[3].markdown(kpi(str(len(ss.moods)), "mood check-ins", PURPLE), unsafe_allow_html=True)
    with st.expander("Save or restore my data", icon=":material/save:"):
        import json as _json
        blob = _json.dumps({k: ss.get(k) for k in ("history", "moods", "resets", "ratings", "votes", "hr_rest", "hrv_rest")},
                           default=str)
        st.download_button("Export my data (.json)", blob, "stresssense_data.json", icon=":material/download:")
        up = st.file_uploader("Restore from a previous export", type=["json"], key="restore")
        if up is not None and st.button("Restore"):
            d = _json.loads(up.getvalue())
            for k, v in d.items():
                if v is not None:
                    ss[k] = v
            st.success("Restored."); st.rerun()
    st.caption("Wellbeing aid, not a medical device. In crisis in India: Tele-MANAS 14416 (24×7).")


# ======================================================================= MANUAL ENTRY
elif page.endswith("Check my stress now"):
    mm = manual_models()
    val = mm["validation"]
    F = mm["features"]
    st.markdown(hd("pen", "Check my stress now", "title"), unsafe_allow_html=True)
    st.markdown('<div class="sub">Read a few numbers off your watch or phone health app, press <b>Check now</b>. '
                f'Validated on people the model never saw: detection AUROC {val["detect"]["AUROC"]:.2f}, '
                f'early warning AUROC {val["onset"]["AUROC"]:.2f}.</div>', unsafe_allow_html=True)
    ss = st.session_state
    ss.setdefault("history", [])
    defaults = dict(hr_rest=68, hrv_rest=60, hr_now=70, hr_3=69, hrv_now=60, t_now=33.4, t_3=33.4)
    for k, v in defaults.items():
        ss.setdefault(k, v)
    presets = {"Calm": dict(hr_now=69, hr_3=68, hrv_now=62, t_now=33.4, t_3=33.4),
               "Getting tense": dict(hr_now=76, hr_3=76, hrv_now=58, t_now=33.4, t_3=33.4),
               "Stressed": dict(hr_now=95, hr_3=90, hrv_now=38, t_now=33.1, t_3=33.3)}

    left, right = st.columns([1, 1.2], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="step"><span>1</span>Your normal <small>set once, change any time</small></div>',
                        unsafe_allow_html=True)
            c = st.columns(2)
            c[0].number_input("Resting heart rate (bpm)", 35, 120, key="hr_rest",
                              help="Most watches show this daily, e.g. 'Resting HR'.")
            c[1].number_input("Usual HRV when relaxed (ms)", 5, 250, key="hrv_rest",
                              help="Use the same HRV type (SDNN or RMSSD) as you enter below.")
        def _preset():
            if ss.get("preset"):
                for k, v in presets[ss.preset].items():
                    ss[k] = v
        st.pills("No watch handy? Try an example", list(presets), key="preset", on_change=_preset,
                 format_func=lambda n: {"Calm": ":material/self_improvement: Calm",
                                        "Getting tense": ":material/trending_up: Getting tense",
                                        "Stressed": ":material/bolt: Stressed"}[n])
        with st.form("check"):
            st.markdown('<div class="step"><span>2</span>Right now <small>from your watch or health app</small></div>',
                        unsafe_allow_html=True)
            c = st.columns(2)
            c[0].number_input("Heart rate now (bpm)", 35, 200, key="hr_now")
            c[1].number_input("Heart rate 3 min ago (bpm)", 35, 200, key="hr_3")
            st.number_input("HRV now (ms)", 5, 250, key="hrv_now")
            use_t = st.toggle("My watch shows skin temperature", value=True)
            c = st.columns(2)
            c[0].number_input("Skin temp now (°C)", 25.0, 40.0, step=0.1, format="%.1f", key="t_now")
            c[1].number_input("Skin temp 3 min ago (°C)", 25.0, 40.0, step=0.1, format="%.1f", key="t_3")
            activity = st.segmented_control("Last few minutes I was", ["Sitting / still", "Walking", "Exercising"],
                                            default="Sitting / still", width="stretch",
                                            format_func=lambda a: {"Sitting / still": ":material/chair: Sitting",
                                                                   "Walking": ":material/directions_walk: Walking",
                                                                   "Exercising": ":material/sprint: Exercising"}[a]) or "Sitting / still"
            feel = st.segmented_control("How do you feel?", [2, 4, 6, 8, 10], default=4, width="stretch",
                                        format_func=lambda v: {2: ":material/sentiment_very_satisfied:",
                                                               4: ":material/sentiment_satisfied:",
                                                               6: ":material/sentiment_neutral:",
                                                               8: ":material/sentiment_dissatisfied:",
                                                               10: ":material/sentiment_very_dissatisfied:"}[v]) or 4
            go_btn = st.form_submit_button("Check now", icon=":material/search:", type="primary", width="stretch")

    with right:
        if go_btn:
            ts = pd.Timestamp.now(tz="Asia/Kolkata").strftime("%H:%M:%S")
            if activity != "Sitting / still":
                ss.history.append({"time": ts, "stress": np.nan, "early_warning": np.nan, "status": "Not scored (active)",
                                   "you_felt": feel, "hr": ss.hr_now})
                ss.last = {"active": True}
            else:
                x = {"hr_delta": ss.hr_now - ss.hr_rest, "hr_trend": ss.hr_now - ss.hr_3,
                     "hrv_ratio": ss.hrv_now / max(ss.hrv_rest, 1), "temp_trend": (ss.t_now - ss.t_3) if use_t else 0.0}
                rng = mm["ranges"]
                clipped = {k: float(np.clip(v, rng[k][0], rng[k][1])) for k, v in x.items()}
                X = pd.DataFrame([clipped])[F]
                p = float(mm["models"]["detect"].predict_proba(X)[0, 1])
                po = float(mm["models"]["onset"].predict_proba(X)[0, 1])
                calm = {"hr_delta": 0.0, "hr_trend": 0.0, "hrv_ratio": 1.0, "temp_trend": 0.0}
                contrib = {}
                for f in F:
                    X2 = X.copy(); X2[f] = calm[f]
                    contrib[f] = p - float(mm["models"]["detect"].predict_proba(X2)[0, 1])
                lab, _ = status_of(p)
                ss.history.append({"time": ts, "stress": round(p * 100), "early_warning": round(po / .064, 1),
                                   "status": lab, "you_felt": feel, "hr": ss.hr_now})
                if p * 100 >= ss.get("alert_at", 50):
                    st.toast(f"Heads up: {p * 100:.0f}% is above your alert level of {ss.get('alert_at', 50)}%.",
                             icon=":material/notifications_active:")
                ss.last = {"active": False, "x": x, "p": p, "po": po, "contrib": contrib,
                           "clipped": any(abs(clipped[k] - x[k]) > 1e-9 for k in x)}
        last = ss.get("last")
        if not last:
            st.markdown(card("left", "Enter your numbers and press Check now",
                             "You'll get your stress level, an early-warning score for the next 1–5 minutes, and what "
                             "is driving it. Each check is added to today's log below."), unsafe_allow_html=True)
        elif last["active"]:
            st.markdown(f'<div class="status" style="background:{GREY}"><div class="l">Result</div>'
                        '<div class="v">Not scored while moving</div></div>', unsafe_allow_html=True)
            st.info("Movement raises heart rate for reasons unrelated to stress and makes wrist readings unreliable. "
                    "Sit still for 3–5 minutes, then check again.")
        else:
            p, po, x = last["p"], last["po"], last["x"]
            lab, colr = status_of(p)
            warn = po >= 2 * .064 and p < .5
            pct = round(p * 100); circ = 2 * np.pi * 54
            msg = {"Calm": "You're close to your normal. Nice.", "Rising": "Something's building. Worth a pause.",
                   "Stressed": "Your body is clearly under load right now."}[lab]
            ring = (f'<svg width="148" height="148" viewBox="0 0 128 128"><circle cx="64" cy="64" r="54" fill="none" '
                    f'stroke="var(--border)" stroke-width="10"/><circle cx="64" cy="64" r="54" fill="none" stroke="{colr}" '
                    f'stroke-width="10" stroke-linecap="round" stroke-dasharray="{circ * p:.1f} {circ:.1f}" '
                    f'transform="rotate(-90 64 64)"/><text x="64" y="62" text-anchor="middle" class="rnum">{pct}%</text>'
                    f'<text x="64" y="82" text-anchor="middle" class="rlab">stress</text></svg>')
            zone = (f'<div class="zbar"><div style="flex:30;background:{GREEN}"></div><div style="flex:20;background:{AMBER}">'
                    f'</div><div style="flex:50;background:{RED}"></div><i style="left:{min(max(pct, 1), 99)}%"></i></div>'
                    '<div class="zlab"><span>calm</span><span>rising</span><span>stressed</span></div>')
            ew = (f'<div class="ew {"on" if warn else ""}">{svg("bell", 16)} <b>{po / .064:.1f}×</b> your usual chance of '
                  f'a stress episode in the next few minutes{" · early warning" if warn else ""}</div>')
            st.markdown(f'<div class="result"><div class="rtop">{ring}<div><div class="chip" style="background:{colr}">'
                        f'{lab}</div><div class="rmsg">{msg}</div><div class="muted">checked at '
                        f'{ss.history[-1]["time"][:5] if ss.history else ""}</div></div></div>{zone}{ew}</div>',
                        unsafe_allow_html=True)
            names = {"hr_delta": f"Heart rate {x['hr_delta']:+.0f} bpm vs your normal",
                     "hr_trend": f"Heart rate {x['hr_trend']:+.0f} bpm in the last 3 min",
                     "hrv_ratio": f"HRV {x['hrv_ratio'] * 100:.0f}% of your normal",
                     "temp_trend": f"Skin temperature {x['temp_trend']:+.1f} °C in 3 min"}
            up = {names[k]: v for k, v in last["contrib"].items() if v >= .02}
            st.markdown('<div class="h" style="margin-top:14px">Why this result</div>', unsafe_allow_html=True)
            if up:
                st.markdown('<div class="tags">' + "".join(
                    f'<span class="tag">{svg("activity", 14)} {k}<b>+{v * 100:.0f}</b></span>'
                    for k, v in sorted(up.items(), key=lambda kv: -kv[1])) + '</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="tags"><span class="tag ok">{svg("shield", 14)} Nothing stands out. Your readings '
                            'are close to your normal.</span></div>', unsafe_allow_html=True)
            if last["clipped"]:
                st.caption("Some readings were outside the range seen in training and were capped.")
            if p >= .5:
                st.markdown('<div class="note">' + svg("wind", 16) + ' Try 2 minutes of slow breathing (in 4 s, out 6 s), then check again. '
                            'If this happens often, consider talking to a counsellor or doctor.</div>',
                            unsafe_allow_html=True)
            elif warn:
                st.markdown('<div class="note">' + svg("bell", 16) + ' Your body is trending toward stress. A short pause or a few slow '
                            'breaths now can head it off.</div>', unsafe_allow_html=True)
        if ss.history:
            st.markdown('<div class="h">Today\'s log</div>', unsafe_allow_html=True)
            hist = pd.DataFrame(ss.history)
            if hist.stress.notna().sum() > 1:
                f = go.Figure()
                for y0, y1, cz in ((0, 30, GREEN), (30, 50, AMBER), (50, 105, RED)):
                    f.add_hrect(y0=y0, y1=y1, fillcolor=cz, opacity=.07, line_width=0)
                f.add_trace(go.Scatter(x=hist.time, y=hist.stress, mode="lines+markers", name="Measured",
                                       line=dict(color=RED, width=3, shape="spline"), fill="tozeroy",
                                       fillcolor="rgba(210,85,58,.10)", marker=dict(size=8, color=RED,
                                       line=dict(color=_card, width=2)), hovertemplate="%{x} · %{y:.0f}%<extra></extra>"))
                f.add_trace(go.Scatter(x=hist.time, y=hist.you_felt * 10, mode="markers", name="How you felt",
                                       marker=dict(color=PURPLE, size=11, symbol="circle-open", line=dict(width=2.5)),
                                       hovertemplate="felt %{y:.0f}%<extra></extra>"))
                f.update_layout(**PLOT, height=240, yaxis=dict(range=[0, 105], ticksuffix="%"))
                st.plotly_chart(f, width="stretch", theme=None, config=NOZOOM)
            feed = ""
            for _, r in hist.iloc[::-1].iterrows():
                active = pd.isna(r.stress)
                l2, c2 = ("Not scored", GREY) if active else status_of(r.stress / 100)
                feed += (f'<div class="feed"><span class="fdot" style="background:{c2}"></span><div class="fmain"><b>{l2}</b>'
                         f'<span class="muted"> · {r.time[:5]} · HR {r.hr:.0f}</span><div class="muted">'
                         f'{"you were moving, so this one was skipped" if active else f"you felt {r.you_felt:.0f}/10 · early warning {r.early_warning:.1f}×"}'
                         f'</div></div><div class="fval" style="color:{c2}">{"—" if active else f"{r.stress:.0f}%"}</div></div>')
            st.markdown(f'<div class="feedwrap">{feed}</div>', unsafe_allow_html=True)
            c = st.columns(2)
            c[0].download_button("Download my log", hist.to_csv(index=False), "stresssense_log.csv", width="stretch", icon=":material/download:")
            if c[1].button("Clear log", width="stretch"):
                ss.history = []; ss.pop("last", None); st.rerun()
    st.caption("Screening aid for research, not a diagnosis. Stress and anxiety need a professional assessment.")


# ======================================================================= TIMELINE
elif page.endswith("timeline"):
    st.markdown(hd("watch", "My stress timeline", "title"), unsafe_allow_html=True)
    st.markdown('<div class="sub">Load watch data to see your stress level and early warnings minute by minute.</div>',
                unsafe_allow_html=True)
    src = st.segmented_control("Data", ["My checks", "Real session (held-out person)", "Upload my watch data",
                                        "Sample watch file"], default="My checks", key="tl_src")
    df, truth = None, None
    if src == "My checks" or src is None:
        ss = st.session_state
        ss.setdefault("history", [])
        H = pd.DataFrame(ss.history)
        c = st.columns([1.3, 1, 2])
        if c[0].button("Load a demo day", icon=":material/auto_awesome:", type="primary" if H.empty else "secondary",
                       width="stretch", help="Fills today with 12 realistic checks, scored live by the model."):
            load_demo_day(ss); st.rerun()
        if not H.empty and c[1].button("Clear", icon=":material/delete:", width="stretch"):
            ss.history = []; ss.pop("last", None); st.rerun()
        if H.empty:
            st.markdown(card("left", "No checks yet today", "Add checks on the <b>Check my stress now</b> screen and they "
                             "show up here. Presenting? Tap <b>Load a demo day</b> for a realistic student day "
                             "(class, quiz, deadline, badminton), every point scored live by the model."),
                        unsafe_allow_html=True)
        else:
            if "note" not in H:
                H["note"] = ""
            H["note"] = H["note"].fillna("")
            H["when"] = pd.to_datetime("2026-01-01 " + H.time.str[:8], errors="coerce")
            sc = H.dropna(subset=["stress"])
            k = st.columns(4)
            peak = sc.loc[sc.stress.idxmax()] if len(sc) else None
            k[0].markdown(kpi(str(len(H)), "checks today", BLUE, f"{len(H) - len(sc)} skipped while moving"),
                          unsafe_allow_html=True)
            k[1].markdown(kpi(f"{sc.stress.mean():.0f}%" if len(sc) else "—", "average stress", AMBER,
                              f"{(sc.stress < 30).mean() * 100:.0f}% of checks calm" if len(sc) else ""),
                          unsafe_allow_html=True)
            k[2].markdown(kpi(f"{peak.stress:.0f}%" if peak is not None else "—", "peak", RED,
                              f"at {peak.time[:5]}{' · ' + peak.note if peak is not None and peak.note else ''}"
                              if peak is not None else ""), unsafe_allow_html=True)
            agree = (np.corrcoef(sc.stress, sc.you_felt)[0, 1] if len(sc) > 2 and sc.you_felt.std() > 0 else np.nan)
            k[3].markdown(kpi(f"{agree:.2f}" if not np.isnan(agree) else "—", "model vs how you felt", GREEN,
                              "correlation, 1 = perfect agreement"), unsafe_allow_html=True)
            f = go.Figure()
            for y0, y1, cz in ((0, 30, GREEN), (30, 50, AMBER), (50, 105, RED)):
                f.add_hrect(y0=y0, y1=y1, fillcolor=cz, opacity=.07, line_width=0)
            f.add_hline(y=ss.get("alert_at", 50), line=dict(color=RED, dash="dot", width=1.2),
                        annotation_text=f"your alert {ss.get('alert_at', 50)}%", annotation_position="top left",
                        annotation_font_color=RED)
            f.add_trace(go.Scatter(x=sc.when, y=sc.stress, mode="lines+markers", name="Measured stress",
                                   line=dict(color=RED, width=3, shape="spline", smoothing=.6), fill="tozeroy",
                                   fillcolor="rgba(210,85,58,.10)",
                                   marker=dict(size=10, color=[status_of(v / 100)[1] for v in sc.stress],
                                               line=dict(color=_card, width=2)),
                                   customdata=sc.note, hovertemplate="%{x|%H:%M} · %{y:.0f}%<br>%{customdata}<extra></extra>"))
            f.add_trace(go.Scatter(x=sc.when, y=sc.you_felt * 10, mode="markers", name="How you felt",
                                   marker=dict(color=PURPLE, size=11, symbol="circle-open", line=dict(width=2.5)),
                                   hovertemplate="felt %{y:.0f}%<extra></extra>"))
            mv = H[H.stress.isna()]
            if len(mv):
                f.add_trace(go.Scatter(x=mv.when, y=[4] * len(mv), mode="markers", name="Skipped (moving)",
                                       marker=dict(color=GREY, size=11, symbol="x-thin", line=dict(width=2.5, color=GREY)),
                                       customdata=mv.note, hovertemplate="%{x|%H:%M} · moving · %{customdata}<extra></extra>"))
            for _, r in sc[sc.note != ""].iterrows():
                if r.stress >= 50:
                    f.add_annotation(x=r.when, y=r.stress, text=r.note, showarrow=True, arrowhead=0, ay=-34,
                                     font=dict(size=11, color=INK), arrowcolor=GREY)
            f.update_layout(**PLOT, height=400, yaxis=dict(range=[0, 108], ticksuffix="%", title="Stress level"),
                            xaxis=dict(tickformat="%H:%M"))
            st.plotly_chart(f, width="stretch", theme=None, config=NOZOOM)
            st.caption("Each dot is one check, scored by the model. Purple rings are how you said you felt. "
                       "Grey crosses were skipped because you were moving.")
    elif src == "Real session (held-out person)":
        sid = st.selectbox("Person", sorted(replays.subject.unique(), key=lambda s: int(s[1:])), index=7,
                           help="Real WESAD wrist recording. The models that score it were trained without this person.")
        df = replays[replays.subject == sid].copy()
        df["active"] = df.motion > .1
        df.loc[df.active, ["p_stress", "p_onset"]] = np.nan
        df["p_stress_s"] = df.p_stress.rolling(3, min_periods=1, center=True).mean()
        df["p_onset_s"] = df.p_onset.rolling(3, min_periods=1).mean()
        df["minute"] = (df.t + 60) / 60
        truth = df
        st.caption("Session from the WESAD study: rest, a stress test (public speech + mental arithmetic), "
                   "funny videos, meditation, in an order that varies by person.")
    else:
        c1, c2 = st.columns([2, 1])
        if src == "Upload my watch data":
            files = c1.file_uploader("Empatica E4 export (.zip or BVP/EDA/TEMP/ACC .csv) or a smartwatch CSV with "
                                     "time + heart_rate (+ eda, temp, acc_x/acc_y/acc_z)", accept_multiple_files=True,
                                     type=["zip", "csv"])
        else:
            class F:
                name = "demo_watch_e4.zip"
                def getvalue(self):
                    return open("samples/demo_watch_e4.zip", "rb").read()
            files = [F()]
            c1.caption("Simulated 30-min Empatica-style recording: calm → short walk → calm → waiting for a test → "
                       "stress task → recovery.")
            c1.download_button("Download this sample to see the upload format",
                               open("samples/demo_watch_e4.zip", "rb").read(), "demo_watch_e4.zip",
                               icon=":material/download:")
        ref_mode = c2.radio("Your calm reference", ["auto", "first"], horizontal=True,
                            format_func=lambda x: "Find calmest 5 min" if x == "auto" else "First 5 min")
        if files:
            with st.spinner("Cleaning the signal and scoring every minute…"):
                key = tuple((f.name, len(f.getvalue())) for f in files)
                df, group = analyse_upload(files, key, ref_mode, 5)
            st.caption({"full": "Using pulse, skin conductance, temperature and motion.",
                        "no_eda": "No skin-conductance data: using pulse, temperature and motion.",
                        "hr_motion": "Heart rate and motion only: expect lower accuracy."}[group])

    if df is not None and len(df):
        scored = df.p_stress_s.notna()
        cur = df.p_stress_s.dropna().iloc[-1] if scored.any() else np.nan
        lab, col = status_of(cur)
        stressed = (df.p_stress_s >= .5)
        warn = (df.p_onset_s >= .5)
        episodes = int((warn & ~warn.shift(1, fill_value=False)).sum())
        reliable = (df.p_reliable >= .5).mean() * 100
        k = st.columns(4)
        k[0].markdown(f'<div class="status" style="background:{col}"><div class="l">At the end of the recording</div>'
                      f'<div class="v">{lab}</div></div>', unsafe_allow_html=True)
        k[1].markdown(kpi(f"{stressed.mean() * 100 * len(df) * 10 / 60 / 100:.0f} min",
                          "time in the stressed zone", RED, f"of {len(df) * 10 / 60:.0f} min recorded"),
                      unsafe_allow_html=True)
        k[2].markdown(kpi(str(episodes), "early warnings raised", AMBER, "body drifting toward stress"),
                      unsafe_allow_html=True)
        k[3].markdown(kpi(f"{reliable:.0f}%", "reliable minutes", GREEN if reliable > 70 else AMBER,
                          f"{df.active.mean() * 100:.0f}% skipped as physical activity"), unsafe_allow_html=True)

        fig = go.Figure()
        for y0, y1, c in ((0, .3, GREEN), (.3, .5, AMBER), (.5, 1, RED)):
            fig.add_hrect(y0=y0, y1=y1, fillcolor=c, opacity=.06, line_width=0)
        if truth is not None:
            for labv, nm in ((1, "rest"), (3, "funny videos"), (4, "meditation")):
                seg = truth[truth.label == labv]
                if len(seg):
                    for _, blk in seg.groupby((seg.t.diff() > 10).cumsum()):
                        fig.add_vrect(x0=blk.minute.min() - 1, x1=blk.minute.max(), fillcolor=BLUE, opacity=.05,
                                      line_width=0, annotation_text=nm, annotation_position="top left",
                                      annotation_font_color="#64748B")
            st_ = truth[truth.label == 2]
            if len(st_):
                fig.add_vrect(x0=st_.minute.min() - 1, x1=st_.minute.max(), fillcolor=RED, opacity=.12, line_width=0,
                              annotation_text="actual stress test", annotation_position="top left")
        act = df.active.astype(int).diff().fillna(df.active.astype(int))
        for s0, s1 in zip(df.minute[act == 1], list(df.minute[act == -1]) + [df.minute.max()]):
            fig.add_vrect(x0=s0 - 1, x1=s1 - 1, fillcolor=GREY, opacity=.18, line_width=0)
        fig.add_trace(go.Scatter(x=df.minute, y=df.p_stress_s, mode="lines", name="Stress level",
                                 line=dict(color=INK, width=3), connectgaps=False,
                                 hovertemplate="min %{x:.1f} · stress %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=df.minute[warn], y=[1.04] * int(warn.sum()), mode="markers", name="Early warning",
                                 marker=dict(symbol="triangle-down", size=11, color=AMBER),
                                 hovertemplate="early warning at min %{x:.1f}<extra></extra>"))
        fig.update_layout(**PLOT, height=360, yaxis=dict(range=[0, 1.1], title="Stress level"), xaxis_title="Minutes",
                          legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch", theme=None, config=NOZOOM)
        st.caption("Grey bands = physical activity (not scored). Amber triangles = early warning: not stressed yet, "
                   "but heart rate, sweat and temperature are trending the way they do before stress.")

        c1, c2 = st.columns(2, gap="large")
        f = go.Figure()
        if truth is not None:
            f.add_trace(go.Scatter(x=df.minute, y=df.chest_hr, name="Chest ECG (truth, lab only)",
                                   line=dict(color=BLUE, width=2), connectgaps=False))
            f.add_trace(go.Scatter(x=df.minute, y=df.hr_naive, name="Wrist, naive", line=dict(color=GREY, width=1.5)))
        hr_clean = df.hr.where(df.p_reliable >= .5)
        f.add_trace(go.Scatter(x=df.minute, y=hr_clean, name="Wrist, cleaned", line=dict(color=RED, width=2.5),
                               connectgaps=False))
        f.update_layout(**PLOT, height=300, title="Heart rate (bpm)", legend=dict(orientation="h", y=-0.25))
        c1.plotly_chart(f, width="stretch", theme=None, config=NOZOOM)
        f = go.Figure()
        if "eda_tonic" in df and df.eda_tonic.notna().any():
            f.add_trace(go.Scatter(x=df.minute, y=df.eda_tonic, name="Skin conductance (µS)", line=dict(color=PURPLE, width=2.5)))
            f.update_layout(title="Skin conductance level (sweat), µS")
        else:
            f.add_trace(go.Scatter(x=df.minute, y=df.motion, name="Motion (g)", line=dict(color=GREY)))
            f.update_layout(title="Wrist motion (g)")
        f.update_layout(**PLOT, height=300, showlegend=False)
        c2.plotly_chart(f, width="stretch", theme=None, config=NOZOOM)
        st.download_button("Download minute-by-minute results", df.to_csv(index=False), "stresssense_timeline.csv", icon=":material/download:")

# ======================================================================= NOISE
elif page.endswith("noisy wrist data"):
    st.markdown(hd("filter", "Fixing the noisy wrist data", "title"), unsafe_allow_html=True)
    st.markdown('<div class="sub">Wrist data is noisy. Here it is measured and fixed. Every number is checked against the '
                'chest ECG recorded at the same time.</div>', unsafe_allow_html=True)
    m = ["Naive wrist (mid-term method)", "Robust beats", "Robust beats + reliability gate"]
    lbl = {"Naive wrist (mid-term method)": "Basic method", "Robust beats": "+ robust beat cleaning",
           "Robust beats + reliability gate": "+ chest-trained reliability gate"}
    k = st.columns(3)
    for i, mm in enumerate(m):
        k[i].markdown(kpi(f"{nf.loc[(mm,'Stress'),'MAE_bpm']:.1f} bpm", f"{lbl[mm]}: error under stress",
                          [RED, AMBER, GREEN][i],
                          f"{nf.loc[(mm,'Stress'),'share_over_10bpm']*100:.0f}% of minutes off >10 bpm · "
                          f"{nf.loc[(mm,'Stress'),'minutes_kept']*100:.0f}% kept"), unsafe_allow_html=True)
    fig = go.Figure()
    for cond, c in (("Rest", BLUE), ("Stress", RED)):
        x = noisefix[noisefix.condition == cond]
        fig.add_trace(go.Bar(x=[lbl[a] for a in x.method], y=x.MAE_bpm, name=cond, marker_color=c,
                             text=x.MAE_bpm.round(1), textposition="outside"))
    fig.update_layout(**PLOT, barmode="group", height=360, yaxis_title="Mean error vs chest ECG (bpm)",
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch", theme=None, config=NOZOOM)
    st.markdown('<div class="h">What each step does</div>', unsafe_allow_html=True)
    e0 = nf.loc[("Naive wrist (mid-term method)", "Stress"), "MAE_bpm"]
    e1 = nf.loc[("Robust beats", "Stress"), "MAE_bpm"]
    e2 = nf.loc[("Robust beats + reliability gate", "Stress"), "MAE_bpm"]
    steps = [("activity", "Raw wrist pulse", "Movement makes the optical sensor miss beats or invent extra ones.",
              f"{e0:.1f} bpm off", RED),
             ("filter", "Robust beat cleaning", "Only beat intervals within 20% of the minute's median are kept.",
              f"{e1:.1f} bpm off", AMBER),
             ("shield", "Chest-trained reliability gate", "Minutes the chest ECG taught us to distrust can't move the "
              f"score (AUROC {summ['reliability_model_auroc_loso']:.2f} on new people).", f"{e2:.1f} bpm off", BLUE),
             ("smile", "Activity filter + your baseline", "Arm movement is skipped and every signal is compared with "
              "your own calm level.", "ready to score", GREEN)]
    st.markdown('<div class="track2">' + "".join(
        f'<div class="t2"><div class="t2top"><span class="t2dot" style="background:{c_}">{svg(ic, 16, "white", 2.2)}</span>'
        f'<i class="t2line" style="background:linear-gradient(90deg,{c_},var(--border))"></i></div>'
        f'<div class="t2n">Step {i + 1}</div><div class="t2t">{t}</div><div class="t2d">{d}</div>'
        f'<span class="t2chip" style="color:{c_};border-color:{c_}">{chip}</span></div>'
        for i, (ic, t, d, chip, c_) in enumerate(steps)) + '</div>', unsafe_allow_html=True)
    st.markdown('<div class="h">See it on one person</div>', unsafe_allow_html=True)
    sid = st.selectbox("Person", sorted(replays.subject.unique(), key=lambda s: int(s[1:])), index=8)
    q = replays[(replays.subject == sid) & replays.chest_hr.notna()].copy()
    q["minute"] = (q.t + 60) / 60
    f = go.Figure()
    f.add_trace(go.Scatter(x=q.minute, y=q.chest_hr, mode="markers", name="Chest ECG (truth)", marker=dict(color=BLUE, size=5)))
    f.add_trace(go.Scatter(x=q.minute, y=q.hr_naive, mode="markers", name="Wrist, basic method", marker=dict(color=GREY, size=5)))
    qq = q[q.p_reliable >= .5]
    f.add_trace(go.Scatter(x=qq.minute, y=qq.hr, mode="markers", name="Wrist, cleaned + gated", marker=dict(color=RED, size=5)))
    f.update_layout(**PLOT, height=360, xaxis_title="Minutes into session", yaxis_title="Heart rate (bpm)",
                    legend=dict(orientation="h", y=1.12))
    st.plotly_chart(f, width="stretch", theme=None, config=NOZOOM)

# ======================================================================= HYPOTHESES
elif page.endswith("H2"):
    st.markdown(hd("flask", "Hypotheses from our proposal", "title"), unsafe_allow_html=True)
    st.markdown('<div class="sub">Wrist-only inputs at test time. Leave-One-Subject-Out validation, no random '
                'window splits, no label-derived features.</div>', unsafe_allow_html=True)
    st.markdown('<div class="h">Proposal checklist (what we proposed → what was delivered)</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame([
        ["Wrist-only signals detect stress (H1)", "Done", "AUROC 0.96–0.99 on unseen people (LOSO); 0.72 on a 2nd dataset"],
        ["Per-subject normalisation vs no normalisation", "Done", "+0.03 AUROC, worst person 0.67 → 0.93 (p = 0.26, n = 15)"],
        ["Logistic Regression baseline", "Done", "Cleaned + normalised RF beats it for 10/15 people (p = 0.03)"],
        ["AUROC and PR-AUC under LOSO", "Done", "All tables on this page"],
        ["No random window splits (leakage)", "Done", "Leave-one-subject-out only; calibration minutes excluded from testing"],
        ["Predict onset 1–5 min ahead with data up to t (H2)", "Done", "AUROC 0.88 (WESAD); trend features use only past windows"],
        ["Only currently non-stressed windows for H2", "Done", "Windows overlapping a stress block removed"],
        ["Persistence and random-chance baselines", "Done", "0.82 and 0.50 vs 0.88"],
        ["Brier score", "Done", "0.053 vs 0.060 for the base rate"],
        ["Lead time", "Done", "Median 3.4 min, 11 of 15 onsets warned"],
        ["Exclude label-derived features (e.g. stress_ratio)", "Done", "Features come from signals only"],
        ["Noisy, unreliable wrist data", "Done", "Chest-ECG-trained reliability gate: wrist HR error under stress 18.6 → 6.4 bpm"],
        ["Beyond the proposal", "Extra", "External validation (33 people), exercise false alarms 40% → 3%, manual check, model card"],
    ], columns=["Proposed", "Status", "Evidence"]), hide_index=True, width="stretch")
    t = h1tests.set_index(["A", "B"])
    p_norm = t.loc[("Naive wrist + personal normalisation, RF", "Naive wrist, no normalisation, RF"), "wilcoxon_p"]
    p_lr = t.loc[("Cleaned wrist + normalisation, RF", "Mid-term: naive wrist, no normalisation, LogReg"), "wilcoxon_p"]
    st.markdown('<div class="h">H1 · Stress detection from wrist signals</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.4, 1], gap="large")
    order = list(h1.config)
    short = {o: o.replace("Mid-term: ", "").replace(" (distilled RF)", "") for o in order}
    fig = go.Figure()
    for o in order:
        v = h1per[h1per.config == o]
        fig.add_trace(go.Box(x=v.AUROC, name=short[o], boxpoints="all", jitter=.4, pointpos=0, orientation="h",
                             marker_color=GREEN if o.startswith("FINAL") else BLUE,
                             fillcolor="rgba(0,0,0,0)", showlegend=False, text=v.subject,
                             hovertemplate="%{text}: %{x:.3f}<extra></extra>"))
    fig.update_layout(**PLOT, height=420, xaxis=dict(title="AUROC per unseen person", range=[.25, 1.02]),
                      yaxis=dict(autorange="reversed"))
    c1.plotly_chart(fig, width="stretch", theme=None, config=NOZOOM)
    c2.dataframe(h1[["config", "AUROC", "PR_AUC", "worst_person", "false_alarm_other_calm"]].round(3).rename(
        columns={"config": "Setup", "PR_AUC": "PR-AUC", "worst_person": "Worst person",
                 "false_alarm_other_calm": "False alarms when relaxed"}), hide_index=True, width="stretch")
    hd = h1.set_index("config")
    c2.markdown(f"""
- **Wrist-only detection works:** AUROC up to {h1.AUROC.max():.2f} on unseen people. **H1 supported.**
- **Personal normalisation vs none (same RF):** +{t.loc[('Naive wrist + personal normalisation, RF','Naive wrist, no normalisation, RF'),'mean_diff']:.3f} AUROC and the worst person improves 0.67 → 0.93, but p = {p_norm:.2f} with 15 people, so **H0₁ is not rejected** for this comparison.
- **Cleaned + normalised RF vs basic LogReg baseline:** better for 10 of 15 people, p = {p_lr:.3f}, so **H0₁ is rejected**.
- **Everyday trade-off:** absolute sweat and temperature levels drift over hours, which raised false alarms during relaxing activities to {hd.loc['Cleaned wrist + normalisation, RF','false_alarm_other_calm']*100:.0f}%. The app's final model drops them: AUROC {hd.loc['FINAL: cleaned, drift-robust, normalised RF','AUROC']:.2f}, false alarms {hd.loc['FINAL: cleaned, drift-robust, normalised RF','false_alarm_other_calm']*100:.1f}%.
- Distilling a chest-HR teacher into the wrist model hurt (AUROC 0.91), so the chest is used for reliability instead.
""")

    st.markdown('<div class="h">H2 · Predicting stress onset 1–5 minutes ahead</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.2, 1], gap="large")
    fig = go.Figure()
    for col, nm, cc in (("AUROC", "AUROC", PURPLE), ("PR_AUC", "PR-AUC", BLUE)):
        fig.add_trace(go.Bar(y=h2.model, x=h2[col], name=nm, orientation="h", marker_color=cc,
                             text=h2[col].round(2), textposition="outside"))
    fig.update_layout(**PLOT, barmode="group", height=360, xaxis_range=[0, 1.1], yaxis=dict(autorange="reversed"),
                      legend=dict(orientation="h", y=1.12))
    c1.plotly_chart(fig, width="stretch", theme=None, config=NOZOOM)
    c2.dataframe(h2.round(3).rename(columns={"model": "Model", "PR_AUC": "PR-AUC", "Brier": "Brier score"}),
                 hide_index=True, width="stretch")
    c2.markdown(f"""
- Uses only data up to time t, on windows where the person is **not yet stressed**.
- Beats persistence ({h2.AUROC.iloc[2]:.2f}) and chance (0.50): **H0₂ rejected.** Brier {h2.Brier.iloc[0]:.3f} vs {h2.Brier.iloc[3]:.3f} for the base rate.
- Early warning in **{int(summ['detected_onsets'])} of 15** people, median lead **{summ['lead_time_median_min']:.1f} min**; false alarms far from onset ≤ 9% of minutes.
""")
    f = go.Figure(go.Bar(x=lead.subject, y=lead.lead_time_min, marker_color=[GREEN if v > 0 else GREY for v in lead.lead_time_min],
                         text=lead.lead_time_min.round(1), textposition="outside"))
    f.update_layout(**PLOT, height=280, title="Warning lead time before stress onset, per person (minutes)",
                    yaxis_title="minutes")
    st.plotly_chart(f, width="stretch", theme=None, config=NOZOOM)
    st.caption("Caveat: in WESAD the minutes before the stress test include instructions and preparation, so part "
               "of the early signal is anticipation. With only 15 onsets these results are promising but preliminary.")

# ======================================================================= MODEL CARD
elif page.endswith("model card"):
    st.markdown(hd("clipboard", "Validation & model card", "title"), unsafe_allow_html=True)
    st.markdown('<div class="sub">Does it work on new people, new devices sessions and everyday situations? '
                'Everything below is tested on people the model never saw.</div>', unsafe_allow_html=True)
    ext = pd.read_json("data/external/summary.json", typ="series")
    comb = pd.read_csv("data/combined/detection.csv")
    on = pd.read_json("data/combined/onset.json") if os.path.exists("data/combined/onset.json") else None
    st.markdown('<div class="h">1 · External test on a second dataset</div>', unsafe_allow_html=True)
    st.markdown(f"PhysioNet *Wearable Device Dataset* (same wristband type, different lab, different stress tasks): "
                f"**{int(ext.stress_people)} stress sessions** and **{int(ext.exercise_sessions)} cycling / sprint "
                "sessions**. The WESAD-trained model was applied with no retraining.")
    k = st.columns(4)
    k[0].markdown(kpi(f"{ext.detection_auroc_mean:.2f}", "AUROC on 33 new people", AMBER, "WESAD-only model"),
                  unsafe_allow_html=True)
    k[1].markdown(kpi(f"ρ = {ext.self_report_spearman_median:.2f}", "agreement with self-reported stress", BLUE,
                      "median per-person Spearman"), unsafe_allow_html=True)
    k[2].markdown(kpi(f"{ext.exercise_false_alarm_with_gate*100:.0f}%", "exercise minutes falsely flagged", RED,
                      "the main everyday failure"), unsafe_allow_html=True)
    k[3].markdown(kpi(f"{comb.iloc[1]['Exercise false alarms']*100:.0f}%", "after retraining with exercise", GREEN,
                      "final model"), unsafe_allow_html=True)
    st.markdown('<div class="h">2 · Fix: train on both datasets, exercise counted as "not stress"</div>',
                unsafe_allow_html=True)
    show = comb.melt(id_vars="model", var_name="metric", value_name="value")
    fig = go.Figure()
    for (m, c) in zip(comb.model, [GREY, GREEN]):
        v = show[show.model == m]
        fig.add_trace(go.Bar(x=v.metric, y=v.value, name=m, marker_color=c, text=v.value.round(2), textposition="outside"))
    fig.update_layout(**PLOT, barmode="group", height=360, yaxis_range=[0, 1.1], legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch", theme=None, config=NOZOOM)
    st.caption("Leave-one-person-out over 50 people (15 WESAD + 35 PhysioNet). Accuracy on WESAD drops a little, "
               "but the model generalises better to new people and almost stops confusing exercise with stress.")
    if os.path.exists("data/combined/multi_detection.csv"):
        md = pd.read_csv("data/combined/multi_detection.csv")
        st.markdown('<div class="h">2b · Adding a third dataset and stronger models</div>', unsafe_allow_html=True)
        st.markdown("Stress-Predict (Iqbal et al., 2022; same Empatica E4 watch, 34 people, Stroop test, interview, "
                    "hyperventilation) was added, for **84 people across 3 independent labs**. Models were compared "
                    "with person-grouped 10-fold cross-validation, so no person is ever in both training and testing.")
        cols = ["WESAD AUROC", "PhysioNet stress AUROC", "Stress-Predict AUROC", "All people AUROC"]
        f = go.Figure()
        pal = [GREY, BLUE, PURPLE, RED, AMBER]
        for i, (_, r) in enumerate(md.iterrows()):
            f.add_trace(go.Bar(name=r.model, x=[c.replace(" AUROC", "") for c in cols], y=[r[c] for c in cols],
                               marker_color=pal[i % len(pal)], text=[f"{r[c]:.2f}" for c in cols], textposition="outside"))
        f.update_layout(**PLOT, barmode="group", height=380, yaxis=dict(range=[.5, 1.02], title="AUROC per unseen person"),
                        legend=dict(orientation="h", y=1.18))
        st.plotly_chart(f, width="stretch", theme=None, config=NOZOOM)
        st.dataframe(md.set_index("model").round(3), width="stretch")
    if os.path.exists("data/combined/catsa_detection.csv"):
        cd = pd.read_csv("data/combined/catsa_detection.csv")
        st.markdown('<div class="h">2c · A fourth dataset: CATSA</div>', unsafe_allow_html=True)
        st.markdown("CATSA (Mendeley Data, 2025; same Empatica E4 watch, **50 people**, a short rest then Stroop, logic "
                    "puzzles and Sudoku) brings the total to **134 people from 4 independent studies**. Stress-Predict "
                    "stays out of training as a fully external test.")
        cols = ["WESAD AUROC", "PhysioNet stress AUROC", "Stress-Predict AUROC", "CATSA AUROC"]
        f = go.Figure()
        for i, (_, r) in enumerate(cd.iterrows()):
            f.add_trace(go.Bar(name=r.model.replace("Ensemble, ", ""), x=[c.replace(" AUROC", "").replace(" stress", "") for c in cols],
                               y=[r[c] for c in cols], marker_color=[GREY, BLUE, RED][i % 3],
                               text=[f"{r[c]:.2f}" for c in cols], textposition="outside"))
        f.update_layout(**PLOT, barmode="group", height=380, yaxis=dict(range=[.5, 1.02], title="AUROC per unseen person"),
                        legend=dict(orientation="h", y=1.2))
        st.plotly_chart(f, width="stretch", theme=None, config=NOZOOM)
        st.dataframe(cd.set_index("model").round(3), width="stretch")
        st.markdown("""**What we chose and why:** the old model scored only 0.59 on CATSA people, so it was overfitting to
the WESAD lab. Training with CATSA at reduced weight (0.35) lifts CATSA to 0.74 and nudges PhysioNet and the external
Stress-Predict test up, while WESAD falls from 0.91 to 0.86 and false alarms while relaxing rise from 6% to 11%. Averaged
over all four studies it beats the old model (0.745 vs 0.711). Full weight was worse on WESAD (0.84). Section 2d then
wins back most of the WESAD loss.""")
    if os.path.exists("data/combined/context_detection.csv"):
        cx = pd.read_csv("data/combined/context_detection.csv")
        st.markdown('<div class="h">2d · Looking at the last few minutes, not just this one</div>', unsafe_allow_html=True)
        st.markdown("Stress builds over minutes, while a single 60-second window is noisy. Studies on wearable stress "
                    "detection report gains from adding temporal context, so each window now also gets **the average of the "
                    "last minute** and **the change over the last 3 minutes** for every signal. Only past data is used, so "
                    "it works live. Same four studies, same person-grouped test, Stress-Predict still never trained on.")
        cols = ["WESAD AUROC", "PhysioNet stress AUROC", "Stress-Predict AUROC", "CATSA AUROC"]
        f = go.Figure()
        for i, (_, r) in enumerate(cx.iterrows()):
            f.add_trace(go.Bar(name=r.model, x=[c.replace(" AUROC", "").replace(" stress", "") for c in cols],
                               y=[r[c] for c in cols], marker_color=[GREY, BLUE, RED][i % 3],
                               text=[f"{r[c]:.2f}" for c in cols], textposition="outside"))
        f.update_layout(**PLOT, barmode="group", height=380, yaxis=dict(range=[.5, 1.02], title="AUROC per unseen person"),
                        legend=dict(orientation="h", y=1.2))
        st.plotly_chart(f, width="stretch", theme=None, config=NOZOOM)
        st.dataframe(cx.set_index("model").round(3), width="stretch")
        st.markdown("""**Result:** the average over the four studies rises from 0.74 to 0.78. WESAD is back to 0.90,
PhysioNet goes to 0.77 and CATSA to 0.83, while false alarms fall during exercise (2.7% → 1.6%) and while relaxing
(10.9% → 7.7%). Stress-Predict stays around 0.63: its stressors (an interview and a Stroop test with short rests) differ
from the others, matching published work showing that the **type of stressor**, more than the device, decides how well
a model transfers to a new study.""")
    if on is not None:
        st.markdown('<div class="h">3 · Early warning (H2) on both datasets</div>', unsafe_allow_html=True)
        st.dataframe(on.T.round(3), width="stretch")
        st.markdown("""**Honest reading:** onset prediction does **not** transfer well. Trained on both datasets it
reaches AUROC 0.70 on WESAD (below persistence, 0.80) and 0.63 on PhysioNet (above persistence, 0.45). In PhysioNet
the rests between tasks are only a few minutes long, so "stress within 5 minutes" is true most of the time and the task
is ill-posed. The app therefore keeps the WESAD-validated onset model (AUROC 0.88) and labels early warnings as
experimental.""")
    if os.path.exists("data/boost/smoothing.csv"):
        st.markdown('<div class="h">3b · Ideas we tested that did not make the cut</div>', unsafe_allow_html=True)
        bs = pd.read_csv("data/boost/smoothing.csv"); bp = pd.read_csv("data/boost/personal_wrist.csv")
        st.dataframe(pd.concat([bs, bp]).set_index("method").round(3), width="stretch")
        st.caption("AUROC per unseen person. Averaging the last 30 s to 3 min helps WESAD (long stress blocks) but "
                   "hurts PhysioNet, whose tasks last only a few minutes. Re-calibrating on a few labelled minutes per "
                   "person helped only with 12 + 12 labels and only on two datasets. Neither is a reliable gain, so "
                   "the app keeps the single-window ensemble.")
    st.markdown('<div class="h">4 · Calibration and operating point (WESAD, final wrist model)</div>',
                unsafe_allow_html=True)
    cal = pd.read_csv("data/watch/calibration.csv")
    op = pd.read_json("data/watch/operating_points.json", typ="series")
    c1, c2 = st.columns(2, gap="large")
    f = go.Figure()
    f.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=GREY), name="perfect"))
    f.add_trace(go.Scatter(x=cal.predicted, y=cal.observed, mode="lines+markers", line=dict(color=BLUE, width=3),
                           name="model"))
    f.update_layout(**PLOT, height=330, xaxis_title="Predicted stress probability", yaxis_title="Observed share stressed",
                    title=f"Calibration (Brier {op['brier']:.3f})")
    c1.plotly_chart(f, width="stretch", theme=None, config=NOZOOM)
    rows = [{"threshold": k, "sensitivity": v["sensitivity"], "specificity": v["specificity"]}
            for k, v in op.items() if isinstance(v, dict)]
    c2.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    c2.caption("The app uses 0.5: about 81% of stress minutes caught, 94% of calm minutes correctly left alone.")
    st.markdown('<div class="h">5 · What the model relies on</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    imp = pd.read_csv("data/watch/importance.csv", index_col=0).iloc[:, 0].sort_values()
    f = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=PURPLE))
    f.update_layout(**PLOT, height=330, title="Permutation importance (AUROC drop)")
    c1.plotly_chart(f, width="stretch", theme=None, config=NOZOOM)
    ab = pd.read_csv("data/watch/ablation.csv")
    f = go.Figure(go.Bar(x=ab.AUROC, y=ab.removed, orientation="h", marker_color=BLUE, text=ab.AUROC.round(3),
                         textposition="outside"))
    f.update_layout(**PLOT, height=330, xaxis_range=[.85, 1], title="Ablation: AUROC after removing a signal group")
    c2.plotly_chart(f, width="stretch", theme=None, config=NOZOOM)
    st.markdown('<div class="h">6 · Manual-entry model ("Check my stress now")</div>', unsafe_allow_html=True)
    if os.path.exists("data/combined/manual_multi.csv"):
        mm6 = pd.read_csv("data/combined/manual_multi.csv").set_index("model")
        st.dataframe(mm6.round(3), width="stretch")
        mv = pd.read_json("data/watch/manual_validation.json")
        st.markdown(f"""The form uses four numbers you can read off a watch (heart rate vs your normal, its 3-minute
trend, HRV vs your normal, skin-temperature trend). On WESAD, separating rest from the stress test, it reaches
AUROC **{mv.loc['AUROC', 'detect']:.2f}**. The table above is the harder test: trained and tested across all three
datasets, including relaxing activities as non-stress. There it drops to about **0.6**, so four hand-typed numbers are
a rough guide, not a measurement. The full wrist model (timeline) uses many more signals and does much better.""")
    else:
        mv = pd.read_json("data/watch/manual_validation.json")
        st.dataframe(mv.T.round(3), width="stretch")
    st.markdown('<div class="h">7 · Intended use, ethics and limits</div>', unsafe_allow_html=True)
    st.markdown("""
- **Intended use:** self-awareness and research. It is not a diagnostic tool for anxiety disorders; acute stress
  in a lab is a proxy for, not the same as, clinical anxiety.
- **Population:** healthy young adults (WESAD mean age ~27; PhysioNet 18–30). Not validated for older adults,
  people with heart conditions, or people on beta-blockers.
- **Privacy:** uploads are processed in memory for the session and not stored.
- **Known failure modes:** long exercise with little arm movement, very loose straps, caffeine and illness
  can all raise stress scores. The reliability and activity checks reduce but do not remove this.
""")

# ======================================================================= METHODS
else:
    st.markdown(hd("file", "Methods", "title"), unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="large")
    c1.markdown(card("db", "Data", "WESAD (Schmidt et al., 2018): 15 adults wearing a wrist Empatica E4 (pulse 64 Hz, "
                     "skin conductance 4 Hz, temperature 4 Hz, motion 32 Hz) and a chest RespiBAN (ECG 700 Hz). "
                     "Full ~90–115 min sessions incl. a Trier Social Stress Test."), unsafe_allow_html=True)
    c2.markdown(card("filter", "Noise handling", "Pulse peaks (NeuroKit2) → robust beat intervals (±20% of the minute's "
                     "median) → reliability model trained on |wrist − chest ECG| < 5 bpm → unreliable minutes held at "
                     "the personal baseline; minutes with motion > 0.1 g not scored. Skin conductance split into "
                     "tonic/phasic."), unsafe_allow_html=True)
    st.write("")
    c1, c2 = st.columns(2, gap="large")
    c1.markdown(card("cpu", "Models", "60 s windows, 10 s step. Features: heart rate, its variability and trend, skin "
                     "conductance level/slope/responses, temperature level/slope, motion. Personal z-scores against the "
                     "person's calm reference. Detection: random forest (LogReg baseline). Onset: random forest on "
                     "current values plus 1- and 3-minute changes (past data only)."), unsafe_allow_html=True)
    c2.markdown(card("flask", "Validation", "Leave-One-Subject-Out throughout (models never see the test person). "
                     "Calibration windows excluded from testing. Metrics: AUROC, PR-AUC, Brier score, lead time; "
                     "baselines: no normalisation, logistic regression, persistence, chance; Wilcoxon signed-rank."),
                 unsafe_allow_html=True)
    st.write("")
    st.markdown("""<div class="note"><b>Limitations.</b> 15 people in a lab; one stress onset each; stress always
    follows baseline; chest ECG only available in the baseline and stress blocks; the sample file is simulated;
    validation on free-living data (e.g. a 24-hour wrist dataset) is the next step. Not a medical device.</div>""",
                unsafe_allow_html=True)
    st.markdown("**References** · Schmidt et al., *Introducing WESAD*, ICMI 2018 · Makowski et al., *NeuroKit2*, "
                "2021 · Kirschbaum et al., *The Trier Social Stress Test*, 1993.")

# ---- cross-device sync: write only when something changed
try:
    cloud_sync.save_if_changed(st.session_state)
except Exception:
    st.toast("Sync is offline. Your latest change is kept on this device.", icon=":material/cloud_off:")
