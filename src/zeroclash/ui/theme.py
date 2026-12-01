"""Scoped Stitch-inspired CSS styling for native Streamlit components."""

STITCH_DASHBOARD_CSS = """
<style>
/* Clean dashboard spacing & typography */
.block-container {
    padding-top: 3.6rem;
    padding-bottom: 3rem;
    max-width: 1440px;
    padding-left: 2.5rem;
    padding-right: 2.5rem;
}

/* Phones: keep the narrower default gutters */
@media (max-width: 640px) {
    .block-container { padding-left: 1rem; padding-right: 1rem; }
}

/* Buttons and tabs wrap only between words */
.stButton button p,
.stDownloadButton button p,
.stFormSubmitButton button p,
[data-testid="stTab"] p {
    word-break: normal;
    overflow-wrap: normal;
}

/* Soft canvas with elevated white cards */
[data-testid="stAppViewContainer"],
[data-testid="stHeader"] {
    background: #F8FAFC;
}
div[class*="st-key-zc_card_"],
[data-testid="stForm"],
[data-testid="stExpander"] details {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
}
div.st-key-zc_card_command {
    padding: 1.15rem 1.25rem;
    border-top: 3px solid #4F46E5;
    box-shadow: 0 10px 25px rgba(30, 27, 75, 0.09);
}
/* The prompt form already sits inside the command card */
.st-key-zc_card_command [data-testid="stForm"] {
    border: none;
    box-shadow: none;
    padding: 0;
}
[class*="st-key-zc_card_start_"] { height: 100%; }
[class*="st-key-btn_chip_"] button {
    border-radius: 999px;
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    color: #3730A3;
}

/* Indigo primary buttons */
[data-testid="stBaseButton-primary"]:not(:disabled),
[data-testid="stBaseButton-primaryFormSubmit"]:not(:disabled) {
    background: #4F46E5;
    border: 1px solid #4F46E5;
    color: #FFFFFF;
    box-shadow: 0 2px 6px rgba(79, 70, 229, 0.28);
}
[data-testid="stBaseButton-primary"]:not(:disabled):hover,
[data-testid="stBaseButton-primaryFormSubmit"]:not(:disabled):hover {
    background: #4338CA;
    border-color: #4338CA;
    color: #FFFFFF;
}

/* Pill tabs */
[data-testid="stTabs"] [role="tablist"] { gap: 0.4rem; }
[data-testid="stTabs"] [data-testid="stTab"] {
    height: auto;
    padding: 0.4rem 1rem;
    border-radius: 999px;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    color: #334155;
}
[data-testid="stTabs"] [data-testid="stTab"] .react-aria-SelectionIndicator { display: none; }
[data-testid="stTabs"] [data-testid="stTab"]:hover { border-color: #A5B4FC; }
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] {
    background: #4F46E5;
    border-color: #4F46E5;
}
[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] p {
    color: #FFFFFF;
    font-weight: 600;
}

/* Hero header */
.zc-hero {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    box-sizing: border-box;
    max-width: 100%;
    background: linear-gradient(120deg, #0F172A 0%, #1E1B4B 100%);
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    box-shadow: 0 10px 25px rgba(15, 23, 42, 0.18);
}
.zc-hero-brand {
    font-size: 1.65rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.2;
    color: #FFFFFF;
}
.zc-hero-sub { font-size: 0.9rem; color: #C7D2FE; }
.zc-hero-meta {
    display: flex;
    flex: 1 1 18rem;
    flex-wrap: wrap;
    justify-content: flex-end;
    align-items: center;
    gap: 0.6rem;
    min-width: 0;
}
.zc-hero-pill {
    display: flex;
    box-sizing: border-box;
    min-width: 0;
    max-width: 100%;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
    padding: 0.4rem 0.85rem;
    border-radius: 12px;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.18);
    font-size: 0.82rem;
    color: #E2E8F0;
    overflow-wrap: anywhere;
}
.zc-hero-pill strong { color: #FFFFFF; }
.zc-hero-tag {
    background: #FEF3C7;
    color: #92400E;
    border-radius: 999px;
    padding: 0.1rem 0.55rem;
    font-size: 0.7rem;
    font-weight: 700;
}
.zc-hero-badge {
    padding: 0.4rem 0.8rem;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(52, 211, 153, 0.5);
    color: #A7F3D0;
    font-size: 0.76rem;
    font-weight: 700;
}

/* Setup wizard progress */
.zc-steps {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(11rem, 1fr));
    gap: 0.5rem;
    margin-bottom: 0.4rem;
}
.zc-step {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #CBD5E1;
    border-radius: 8px;
    padding: 0.45rem 0.7rem;
    font-size: 0.8rem;
    color: #334155;
}
.zc-step-done { border-top-color: #10B981; }
.zc-step-current { border-color: #4F46E5; border-top-color: #4F46E5; background: #EEF2FF; }
.zc-step-label { font-weight: 700; }
.zc-step-status { font-size: 0.7rem; color: #64748B; white-space: nowrap; }

/* Status pills & badges */
.zc-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 600;
    line-height: 1.2;
    letter-spacing: 0.01em;
    white-space: nowrap;
}
.zc-pill-green {
    background: #DCFCE7;
    color: #166534;
    border: 1px solid #86EFAC;
}
.zc-pill-amber {
    background: #FEF3C7;
    color: #92400E;
    border: 1px solid #FCD34D;
}
.zc-pill-red {
    background: #FEE2E2;
    color: #991B1B;
    border: 1px solid #FCA5A5;
}
.zc-pill-blue {
    background: #DBEAFE;
    color: #1E40AF;
    border: 1px solid #93C5FD;
}
.zc-pill-slate {
    background: #E2E8F0;
    color: #334155;
    border: 1px solid #CBD5E1;
}

/* Sidebar demo / own-institution label */
.zc-origin {
    font-size: 0.7rem;
    font-weight: 700;
    color: #4338CA;
    margin-bottom: 0.3rem;
}

/* Sidebar department card */
.zc-dept-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.85rem 0.95rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.zc-dept-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-weight: 700;
    font-size: 0.92rem;
    color: #0F172A;
    margin-bottom: 0.35rem;
}
.zc-dept-sub {
    font-size: 0.8rem;
    color: #475569;
    display: flex;
    justify-content: space-between;
    margin-bottom: 0.5rem;
}

/* Amber staged-proposal banner */
.zc-staged-banner {
    background: #FFFBEB;
    border: 1.5px solid #F59E0B;
    border-left: 5px solid #D97706;
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.85rem;
}
.zc-staged-tag {
    display: inline-block;
    background: #78350F;
    color: #FEF3C7;
    font-size: 0.7rem;
    font-weight: 700;
    padding: 0.15rem 0.5rem;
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
.zc-day-staged { color: #B45309; }
.zc-day-empty {
    font-size: 0.76rem;
    color: #64748B;
    padding: 0.2rem 0.1rem;
}

/* Timetable cards */
.zc-day-header {
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.5rem 0.65rem;
    margin-bottom: 0.55rem;
}
.zc-day-title {
    font-weight: 700;
    font-size: 0.92rem;
    color: #0F172A;
}
.zc-day-meta {
    font-size: 0.74rem;
    color: #64748B;
}

.zc-session-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 5px solid #4F46E5;
    border-radius: 10px;
    padding: 0.65rem 0.7rem;
    margin-bottom: 0.55rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
}
.zc-session-card-bscs2a { border-left-color: #4F46E5; }
.zc-session-card-bscs4a { border-left-color: #D97706; }
.zc-session-card-bscs6a { border-left-color: #7C3AED; }

.zc-session-card-staged {
    background: #FFFBEB;
    border: 1.5px dashed #D97706;
    border-left: 5px solid #D97706;
}
.zc-session-card-moving {
    background: #F8FAFC;
    border: 1px dashed #94A3B8;
    opacity: 0.72;
}

.zc-card-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.3rem;
    font-size: 0.72rem;
    margin-bottom: 0.25rem;
}
.zc-card-time {
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    border-radius: 999px;
    padding: 0.08rem 0.5rem;
    color: #334155;
    font-weight: 700;
    white-space: nowrap;
}
.zc-group-badge {
    background: #EFF6FF;
    color: #1D4ED8;
    font-weight: 700;
    padding: 0.1rem 0.42rem;
    border-radius: 4px;
    font-size: 0.7rem;
}
.zc-group-badge-4a { background: #FEF3C7; color: #92400E; }
.zc-group-badge-6a { background: #F3E8FF; color: #6D28D9; }

.zc-card-title {
    font-weight: 700;
    font-size: 0.88rem;
    color: #0F172A;
    line-height: 1.25;
    margin-bottom: 0.3rem;
}
.zc-card-place {
    font-size: 0.75rem;
    color: #475569;
    margin-bottom: 0.28rem;
}
.zc-card-footer {
    display: flex;
    flex-wrap: wrap;
    gap: 0.25rem;
    justify-content: space-between;
    align-items: center;
    font-size: 0.72rem;
    color: #334155;
    border-top: 1px solid #F1F5F9;
    padding-top: 0.25rem;
}

/* Friday Jummah Prayer Break mandatory lockout card */
.zc-jummah-card {
    background: #ECFDF5;
    border: 1.5px dashed #10B981;
    border-radius: 8px;
    padding: 0.65rem 0.7rem;
    margin-bottom: 0.5rem;
    text-align: center;
    color: #065F46;
}
.zc-jummah-title {
    font-weight: 700;
    font-size: 0.82rem;
    margin-bottom: 0.15rem;
}
.zc-jummah-sub {
    font-size: 0.71rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}
</style>
"""
