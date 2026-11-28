"""Scoped Stitch-inspired CSS styling for native Streamlit components."""

STITCH_DASHBOARD_CSS = """
<style>
/* Clean dashboard spacing & typography */
.block-container {
    padding-top: 1.4rem;
    padding-bottom: 2rem;
    max-width: 1440px;
}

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

/* Sidebar department card */
.zc-dept-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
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
    border-left: 4px solid #2563EB;
    border-radius: 8px;
    padding: 0.6rem 0.7rem;
    margin-bottom: 0.5rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.zc-session-card-bscs2a { border-left-color: #2563EB; }
.zc-session-card-bscs4a { border-left-color: #D97706; }
.zc-session-card-bscs6a { border-left-color: #7C3AED; }

.zc-session-card-staged {
    background: #FFFBEB;
    border: 1.5px dashed #D97706;
    border-left: 4px solid #D97706;
}
.zc-session-card-moving {
    background: #F8FAFC;
    border: 1px dashed #94A3B8;
    opacity: 0.72;
}

.zc-card-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.3rem;
    font-size: 0.72rem;
    margin-bottom: 0.25rem;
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
    font-size: 0.84rem;
    color: #0F172A;
    line-height: 1.25;
    margin-bottom: 0.2rem;
}
.zc-card-person {
    font-size: 0.75rem;
    color: #475569;
    margin-bottom: 0.28rem;
}
.zc-card-footer {
    display: flex;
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

/* Dark-navy Autonomous Co-Pilot & Trace Strip */
.zc-copilot-banner {
    background: #0F172A;
    color: #F8FAFC;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin-top: 0.85rem;
    margin-bottom: 0.65rem;
}
.zc-copilot-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.55rem;
}
.zc-copilot-title {
    font-size: 1rem;
    font-weight: 700;
    color: #F8FAFC;
}
.zc-copilot-sub {
    font-size: 0.75rem;
    color: #94A3B8;
}
.zc-trace-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.5rem;
}
.zc-trace-chip {
    background: #1E293B;
    border: 1px solid #334155;
    color: #E2E8F0;
    border-radius: 6px;
    padding: 0.22rem 0.55rem;
    font-size: 0.74rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.zc-trace-chip-ok {
    background: #064E3B;
    border-color: #059669;
    color: #A7F3D0;
}
.zc-trace-chip-warn {
    background: #78350F;
    border-color: #D97706;
    color: #FDE68A;
}
.zc-trace-chip-err {
    background: #7F1D1D;
    border-color: #DC2626;
    color: #FECACA;
}
</style>
"""
