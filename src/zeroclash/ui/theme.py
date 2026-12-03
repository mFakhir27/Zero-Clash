"""Matte Studio design system CSS styling for native Streamlit components."""

STITCH_DASHBOARD_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

:root {
    --zc-bg-canvas: #0E0F11;
    --zc-bg-surface: #141619;
    --zc-bg-elevated: #1B1E22;
    --zc-bg-hover: #22262C;
    --zc-border-hairline: rgba(255, 255, 255, 0.08);
    --zc-border-strong: rgba(255, 255, 255, 0.16);
    --zc-text-primary: #F4F4F5;
    --zc-text-secondary: #A1A1AA;
    --zc-text-muted: #8E8E98;
    --zc-emerald: #10B981;
    --zc-amber: #F59E0B;
    --zc-rose: #F43F5E;
    --zc-ease-studio: cubic-bezier(0.16, 1, 0.3, 1);
}

@keyframes zcFadeSlideIn {
    from {
        opacity: 0;
        transform: translateY(6px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* Global canvas & typography (preserve Material icon fonts) */
html,
body,
[data-testid="stAppViewContainer"],
.stApp {
    background-color: var(--zc-bg-canvas);
    color: var(--zc-text-primary);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    -webkit-font-smoothing: antialiased;
}

[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] h4,
[data-testid="stAppViewContainer"] h5,
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] li {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: var(--zc-text-primary);
}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: var(--zc-text-secondary) !important;
    font-size: 0.82rem;
}

code,
pre,
.zc-mono {
    font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
}

/* Compact top chrome without clipping hero header */
[data-testid="stHeader"] {
    background: rgba(14, 15, 17, 0.82) !important;
    backdrop-filter: blur(12px);
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
}

.block-container {
    padding-top: 2.75rem;
    padding-bottom: 2.75rem;
    max-width: 1440px;
    padding-left: 2rem;
    padding-right: 2rem;
}

@media (max-width: 640px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
}

/* Buttons and tabs wrap only between words */
.stButton button p,
.stDownloadButton button p,
.stFormSubmitButton button p,
[data-testid="stTab"] p {
    word-break: normal;
    overflow-wrap: normal;
}

/* Sidebar Matte Studio surface */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {
    background-color: var(--zc-bg-surface);
    border-right: 1px solid var(--zc-border-hairline);
}

/* Elevated Matte Studio cards & containers */
div[class*="st-key-zc_card_"],
[data-testid="stForm"],
[data-testid="stExpander"] details {
    background: var(--zc-bg-surface);
    border: 1px solid var(--zc-border-hairline);
    border-radius: 10px;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.45);
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {
    color: var(--zc-text-primary);
    font-weight: 500;
}

div.st-key-zc_card_command {
    padding: 1.15rem 1.25rem;
    background: var(--zc-bg-surface);
    border: 1px solid rgba(255, 255, 255, 0.11);
    border-radius: 12px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.42);
}

/* Prompt form sits seamlessly inside the command card */
.st-key-zc_card_command [data-testid="stForm"] {
    background: transparent;
    border: none;
    box-shadow: none;
    padding: 0;
}

/* KPI stat cards on Overview */
div[class*="st-key-zc_card_stat_"] {
    padding: 0.85rem 1rem;
    animation: zcFadeSlideIn 320ms var(--zc-ease-studio) both;
    transition: transform 200ms var(--zc-ease-studio),
        border-color 200ms var(--zc-ease-studio),
        background-color 200ms var(--zc-ease-studio);
}

div[class*="st-key-zc_card_stat_"]:hover {
    transform: translateY(-2px);
    border-color: var(--zc-border-strong);
    background: var(--zc-bg-elevated);
}

div[class*="st-key-zc_card_stat_"] [data-testid="stMarkdownContainer"] p strong {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--zc-text-primary);
}

/* Equal-height Setup starter cards */
[data-testid="stHorizontalBlock"]:has([class*="st-key-zc_card_start_"]) {
    align-items: stretch !important;
}

[data-testid="stHorizontalBlock"]:has([class*="st-key-zc_card_start_"]) > [data-testid="stColumn"] {
    display: flex !important;
    flex-direction: column !important;
}

[data-testid="stHorizontalBlock"]:has([class*="st-key-zc_card_start_"]) > [data-testid="stColumn"] > div,
[data-testid="stHorizontalBlock"]:has([class*="st-key-zc_card_start_"]) [data-testid="stVerticalBlock"],
[class*="st-key-zc_card_start_"] {
    flex: 1 1 auto;
    height: 100%;
}

div[class*="st-key-zc_card_start_"] {
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
    min-height: 215px;
    padding: 0.95rem 1rem;
    transition: border-color 200ms var(--zc-ease-studio),
        background-color 200ms var(--zc-ease-studio);
}

div[class*="st-key-zc_card_start_"] > div[data-testid="stVerticalBlock"] {
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
    min-height: 182px;
    height: 100% !important;
}

div[class*="st-key-zc_card_start_"]:hover {
    border-color: var(--zc-border-strong);
}

/* Elevated inputs, textareas & selects */
[data-baseweb="textarea"] > div,
[data-baseweb="input"] > div,
[data-baseweb="select"] > div,
[data-testid="stNumberInput"] > div > div {
    background-color: var(--zc-bg-elevated) !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    border-radius: 8px !important;
    color: var(--zc-text-primary) !important;
    transition: border-color 160ms var(--zc-ease-studio),
        box-shadow 160ms var(--zc-ease-studio);
}

[data-baseweb="textarea"] > div:focus-within,
[data-baseweb="input"] > div:focus-within,
[data-baseweb="select"] > div:focus-within {
    border-color: rgba(255, 255, 255, 0.30) !important;
    box-shadow: 0 0 0 1px rgba(255, 255, 255, 0.12) !important;
}

textarea,
input,
[data-baseweb="select"] input,
[data-baseweb="select"] span {
    color: var(--zc-text-primary) !important;
}

textarea::placeholder,
input::placeholder {
    color: var(--zc-text-muted) !important;
    opacity: 1 !important;
}

/* Dropdown menu surface & multiselect tags (avoid white-on-white with primaryColor=#FFFFFF) */
[data-baseweb="popover"],
[data-baseweb="menu"],
ul[role="listbox"] {
    background-color: var(--zc-bg-elevated) !important;
    border: 1px solid var(--zc-border-strong) !important;
    color: var(--zc-text-primary) !important;
}

[data-baseweb="menu"] li:hover,
ul[role="listbox"] li:hover,
[aria-selected="true"][role="option"] {
    background-color: var(--zc-bg-hover) !important;
}

[data-testid="stMultiSelect"] [data-baseweb="tag"],
[data-testid="stMultiSelect"] span[data-tag],
[data-baseweb="select"] [data-baseweb="tag"],
span[data-baseweb="tag"],
span[data-tag] {
    background-color: #27272A !important;
    background: #27272A !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    color: #F4F4F5 !important;
    border-radius: 6px !important;
}

[data-testid="stMultiSelect"] [data-baseweb="tag"] span,
[data-testid="stMultiSelect"] span[data-tag] span,
span[data-baseweb="tag"] span,
span[data-tag] span {
    color: #F4F4F5 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.74rem !important;
    font-weight: 600 !important;
}

[data-testid="stMultiSelect"] [data-baseweb="tag"] svg,
[data-testid="stMultiSelect"] span[data-tag] svg,
span[data-baseweb="tag"] svg,
span[data-tag] svg {
    fill: #A1A1AA !important;
    color: #A1A1AA !important;
}

/* Remove white overflow fade inside multiselect input when primaryColor is light */
[data-testid="stMultiSelect"] [data-baseweb="select"] > div > div:first-child::after,
[data-testid="stMultiSelect"] [data-baseweb="select"] > div > div::after {
    background: none !important;
}

/* Checked checkbox dark checkmark & checked radio dark inner dot on #FFFFFF primaryColor */
[data-baseweb="checkbox"]:has(input:checked) svg,
[data-baseweb="checkbox"]:has(input:checked) svg path,
[data-baseweb="checkbox"]:has(input:checked) svg polyline,
[data-testid="stCheckbox"]:has(input:checked) svg,
[data-testid="stCheckbox"]:has(input:checked) svg path,
[data-testid="stCheckbox"]:has(input:checked) svg polyline {
    stroke: #09090B !important;
    color: #09090B !important;
}

[data-baseweb="radio"]:has(input:checked) > div:first-child > div,
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div {
    background-color: #09090B !important;
}

/* Crisp monochrome primary CTAs (#FFFFFF fill, #09090B bold text) */
[data-testid="stBaseButton-primary"]:not(:disabled),
[data-testid="stBaseButton-primaryFormSubmit"]:not(:disabled) {
    background: #FFFFFF !important;
    border: 1px solid #FFFFFF !important;
    color: #09090B !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.35);
    transition: transform 180ms var(--zc-ease-studio),
        background-color 180ms var(--zc-ease-studio),
        border-color 180ms var(--zc-ease-studio);
}

[data-testid="stBaseButton-primary"]:not(:disabled) p,
[data-testid="stBaseButton-primary"]:not(:disabled) span,
[data-testid="stBaseButton-primaryFormSubmit"]:not(:disabled) p,
[data-testid="stBaseButton-primaryFormSubmit"]:not(:disabled) span {
    color: #09090B !important;
    font-weight: 700 !important;
}

[data-testid="stBaseButton-primary"]:not(:disabled):hover,
[data-testid="stBaseButton-primaryFormSubmit"]:not(:disabled):hover {
    background: #E4E4E7 !important;
    border-color: #E4E4E7 !important;
    transform: translateY(-1px);
}

/* Subtle Matte Studio secondary buttons (#1B1E22, 1px hairline border) */
[data-testid="stBaseButton-secondary"]:not(:disabled),
[data-testid="stBaseButton-secondaryFormSubmit"]:not(:disabled),
[data-testid="stPopover"] > button {
    background: var(--zc-bg-elevated) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    color: var(--zc-text-primary) !important;
    border-radius: 8px !important;
    transition: transform 180ms var(--zc-ease-studio),
        background-color 180ms var(--zc-ease-studio),
        border-color 180ms var(--zc-ease-studio);
}

[data-testid="stBaseButton-secondary"]:not(:disabled) p,
[data-testid="stBaseButton-secondaryFormSubmit"]:not(:disabled) p,
[data-testid="stPopover"] > button p {
    color: var(--zc-text-primary) !important;
    font-weight: 500;
}

[data-testid="stBaseButton-secondary"]:not(:disabled):hover,
[data-testid="stBaseButton-secondaryFormSubmit"]:not(:disabled):hover,
[data-testid="stPopover"] > button:hover {
    background: var(--zc-bg-hover) !important;
    border-color: rgba(255, 255, 255, 0.24) !important;
}

/* Prompt example chips */
[class*="st-key-btn_chip_"] button {
    border-radius: 999px !important;
    background: var(--zc-bg-elevated) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    color: #E4E4E7 !important;
    padding: 0.35rem 0.75rem !important;
}

[class*="st-key-btn_chip_"] button p {
    color: #E4E4E7 !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
}

[class*="st-key-btn_chip_"] button:hover {
    background: var(--zc-bg-hover) !important;
    border-color: rgba(255, 255, 255, 0.26) !important;
}

/* Matte segmented tabs (zero indigo) */
[data-testid="stTabs"] [role="tablist"] {
    gap: 0.35rem;
    border-bottom: 1px solid var(--zc-border-hairline);
    padding-bottom: 0.45rem;
}

[data-testid="stTabs"] [data-testid="stTab"] {
    height: auto;
    padding: 0.38rem 0.9rem;
    border-radius: 8px;
    background: transparent;
    border: 1px solid transparent;
    color: var(--zc-text-secondary);
    transition: background-color 180ms var(--zc-ease-studio),
        border-color 180ms var(--zc-ease-studio),
        color 180ms var(--zc-ease-studio);
}

[data-testid="stTabs"] [data-testid="stTab"] p {
    color: var(--zc-text-secondary);
    font-weight: 500;
    font-size: 0.88rem;
}

[data-testid="stTabs"] [data-testid="stTab"] .react-aria-SelectionIndicator {
    display: none;
}

[data-testid="stTabs"] [data-testid="stTab"]:hover {
    background: var(--zc-bg-surface);
    border-color: var(--zc-border-hairline);
}

[data-testid="stTabs"] [data-testid="stTab"]:hover p {
    color: var(--zc-text-primary);
}

[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] {
    background: var(--zc-bg-elevated);
    border-color: var(--zc-border-strong);
}

[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] p {
    color: #FFFFFF;
    font-weight: 600;
}

/* Hero header (matte dark surface, compact single-row at 1366px & 1440px) */
.zc-hero {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.75rem;
    box-sizing: border-box;
    max-width: 100%;
    background: linear-gradient(180deg, #181A1F 0%, #141619 100%);
    border: 1px solid var(--zc-border-hairline);
    border-radius: 12px;
    padding: 0.95rem 1.25rem;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.36);
    animation: zcFadeSlideIn 340ms var(--zc-ease-studio) both;
    transition: border-color 200ms var(--zc-ease-studio);
}

.zc-hero:hover {
    border-color: var(--zc-border-strong);
}

.zc-hero-brand {
    font-size: 1.45rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.15;
    color: #FFFFFF;
}

.zc-hero-sub {
    font-size: 0.84rem;
    color: var(--zc-text-secondary);
    margin-top: 0.12rem;
}

.zc-hero-meta {
    display: flex;
    flex: 1 1 auto;
    flex-wrap: wrap;
    justify-content: flex-end;
    align-items: center;
    gap: 0.45rem;
    min-width: 0;
}

.zc-hero-pill {
    display: inline-flex;
    box-sizing: border-box;
    min-width: 0;
    max-width: 100%;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.42rem;
    padding: 0.32rem 0.68rem;
    border-radius: 8px;
    background: var(--zc-bg-elevated);
    border: 1px solid var(--zc-border-hairline);
    font-size: 0.78rem;
    color: #D4D4D8;
    overflow-wrap: anywhere;
}

.zc-hero-pill strong {
    color: #FFFFFF;
    font-weight: 600;
}

.zc-hero-tag {
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.32);
    color: #FBBF24;
    border-radius: 999px;
    padding: 0.08rem 0.5rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    white-space: nowrap;
}

.zc-hero-badge {
    padding: 0.32rem 0.68rem;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.35);
    color: #34D399;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    white-space: nowrap;
}

/* Setup wizard progress */
.zc-steps {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(11rem, 1fr));
    gap: 0.5rem;
    margin-bottom: 0.5rem;
}

.zc-step {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem;
    background: var(--zc-bg-surface);
    border: 1px solid var(--zc-border-hairline);
    border-top: 2px solid rgba(255, 255, 255, 0.16);
    border-radius: 8px;
    padding: 0.45rem 0.7rem;
    font-size: 0.8rem;
    color: var(--zc-text-primary);
}

.zc-step-done {
    border-top-color: var(--zc-emerald);
}

.zc-step-current {
    border-color: rgba(255, 255, 255, 0.22);
    border-top-color: #FFFFFF;
    background: var(--zc-bg-elevated);
}

.zc-step-label {
    font-weight: 600;
    color: var(--zc-text-primary);
}

.zc-step-status {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--zc-text-secondary);
    white-space: nowrap;
}

/* Semantic status pills (emerald, amber, rose, neutral zinc) */
.zc-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    line-height: 1.25;
    letter-spacing: 0.01em;
    white-space: nowrap;
}

.zc-pill-green {
    background: rgba(16, 185, 129, 0.12);
    color: #34D399;
    border: 1px solid rgba(16, 185, 129, 0.32);
}

.zc-pill-amber {
    background: rgba(245, 158, 11, 0.12);
    color: #FBBF24;
    border: 1px solid rgba(245, 158, 11, 0.32);
}

.zc-pill-red {
    background: rgba(244, 63, 94, 0.12);
    color: #FB7185;
    border: 1px solid rgba(244, 63, 94, 0.32);
}

.zc-pill-blue,
.zc-pill-slate {
    background: var(--zc-bg-elevated);
    color: #E4E4E7;
    border: 1px solid rgba(255, 255, 255, 0.14);
}

/* Sidebar workspace origin label */
.zc-origin {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--zc-text-secondary);
    margin-bottom: 0.35rem;
}

/* Sidebar department card */
.zc-dept-card {
    background: var(--zc-bg-elevated);
    border: 1px solid var(--zc-border-hairline);
    border-radius: 10px;
    padding: 0.85rem 0.95rem;
    margin-bottom: 0.8rem;
}

.zc-dept-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem;
    font-weight: 700;
    font-size: 0.92rem;
    color: var(--zc-text-primary);
    margin-bottom: 0.3rem;
}

.zc-dept-sub {
    font-size: 0.8rem;
    color: var(--zc-text-secondary);
    display: flex;
    justify-content: space-between;
    margin-bottom: 0.55rem;
}

.zc-dept-sub strong {
    font-family: 'JetBrains Mono', monospace;
    color: var(--zc-text-primary);
}

/* Amber staged-proposal banner */
.zc-staged-banner {
    background: rgba(245, 158, 11, 0.08);
    border: 1px solid rgba(245, 158, 11, 0.32);
    border-left: 4px solid var(--zc-amber);
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.85rem;
    color: var(--zc-text-primary);
    animation: zcFadeSlideIn 260ms var(--zc-ease-studio) both;
}

.zc-staged-tag {
    display: inline-block;
    background: rgba(245, 158, 11, 0.20);
    border: 1px solid rgba(245, 158, 11, 0.40);
    color: #FCD34D;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 700;
    padding: 0.14rem 0.48rem;
    border-radius: 4px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-right: 0.5rem;
}

/* Week grid: day columns keep a readable width and scroll sideways when needed */
.zc-week-grid {
    display: grid;
    grid-template-columns: repeat(var(--zc-days), minmax(9.4rem, 1fr));
    gap: 0.65rem;
    overflow-x: auto;
    padding-bottom: 0.5rem;
}

.zc-day-column {
    min-width: 0;
    overflow-wrap: break-word;
    word-break: normal;
}

.zc-day-staged {
    color: #FBBF24;
}

.zc-day-empty {
    font-size: 0.76rem;
    color: var(--zc-text-secondary);
    padding: 0.35rem 0.2rem;
}

/* Timetable headers & cards */
.zc-day-header {
    background: var(--zc-bg-surface);
    border: 1px solid var(--zc-border-hairline);
    border-radius: 8px;
    padding: 0.52rem 0.68rem;
    margin-bottom: 0.55rem;
}

.zc-day-title {
    font-weight: 600;
    font-size: 0.9rem;
    color: var(--zc-text-primary);
}

.zc-day-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    color: var(--zc-text-secondary);
    margin-top: 0.1rem;
}

.zc-session-card {
    background: var(--zc-bg-surface);
    border: 1px solid var(--zc-border-hairline);
    border-left: 3px solid rgba(255, 255, 255, 0.55);
    border-radius: 10px;
    padding: 0.68rem 0.72rem;
    margin-bottom: 0.55rem;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.25);
    animation: zcFadeSlideIn 300ms var(--zc-ease-studio) both;
    transition: transform 180ms var(--zc-ease-studio),
        border-color 180ms var(--zc-ease-studio),
        background-color 180ms var(--zc-ease-studio);
}

.zc-session-card:hover {
    transform: translateY(-2px);
    background: var(--zc-bg-elevated);
    border-color: var(--zc-border-strong);
}

.zc-session-card-bscs2a { border-left: 3px solid #F4F4F5; }
.zc-session-card-bscs4a { border-left: 3px solid #71717A; }
.zc-session-card-bscs6a { border-left: 3px solid #3F3F46; }

.zc-session-card-staged {
    background: rgba(245, 158, 11, 0.08);
    border: 1px dashed rgba(245, 158, 11, 0.55);
    border-left: 3px solid var(--zc-amber);
}

.zc-session-card-moving {
    background: var(--zc-bg-canvas);
    border: 1px dashed rgba(255, 255, 255, 0.20);
    opacity: 0.65;
}

.zc-card-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.3rem;
    font-size: 0.72rem;
    margin-bottom: 0.3rem;
}

.zc-card-time {
    background: var(--zc-bg-elevated);
    border: 1px solid var(--zc-border-hairline);
    border-radius: 6px;
    padding: 0.1rem 0.45rem;
    color: #E4E4E7;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    white-space: nowrap;
}

.zc-group-badge {
    background: #27272A;
    border: 1px solid rgba(255, 255, 255, 0.20);
    color: #F4F4F5;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    padding: 0.1rem 0.42rem;
    border-radius: 4px;
    font-size: 0.68rem;
}

.zc-group-badge-4a {
    background: #1B1E22;
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #D4D4D8;
}

.zc-group-badge-6a {
    background: #0E0F11;
    border: 1px solid rgba(255, 255, 255, 0.08);
    color: #A1A1AA;
}

.zc-card-title {
    font-weight: 600;
    font-size: 0.87rem;
    color: var(--zc-text-primary);
    line-height: 1.3;
    margin-bottom: 0.32rem;
}

.zc-card-place {
    font-size: 0.75rem;
    color: var(--zc-text-secondary);
    margin-bottom: 0.34rem;
}

.zc-card-footer {
    display: flex;
    flex-wrap: wrap;
    gap: 0.25rem;
    justify-content: space-between;
    align-items: center;
    font-size: 0.72rem;
    color: var(--zc-text-secondary);
    border-top: 1px solid var(--zc-border-hairline);
    padding-top: 0.32rem;
}

/* Friday Jummah Prayer Break mandatory lockout card */
.zc-jummah-card {
    background: rgba(16, 185, 129, 0.08);
    border: 1px dashed rgba(16, 185, 129, 0.45);
    border-radius: 8px;
    padding: 0.65rem 0.7rem;
    margin-bottom: 0.55rem;
    text-align: center;
    color: #34D399;
    animation: zcFadeSlideIn 300ms var(--zc-ease-studio) both;
}

.zc-jummah-title {
    font-weight: 700;
    font-size: 0.82rem;
    color: #6EE7B7;
    margin-bottom: 0.15rem;
}

.zc-jummah-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.69rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    color: #34D399;
}

@media (prefers-reduced-motion: reduce) {
    .zc-hero,
    .zc-staged-banner,
    .zc-session-card,
    .zc-jummah-card,
    div[class*="st-key-zc_card_stat_"] {
        animation: none !important;
        transition: none !important;
    }
}
</style>
"""
