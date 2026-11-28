"""Cavern-themed look for the Streamlit app (inspired by the mood of underground, blue-lit caves; original shapes only).

Pure HTML/CSS string builders with no streamlit import, so they can be unit-tested. Every dynamic string is HTML-escaped.
Verdicts always carry a text label, never colour alone. Self-confidence / flags are marked experimental.
"""

import html
from typing import Any, Dict, List, Optional

CSS = """
<style>
.stApp { background: #0c1117; color: #d6e4ec; }
[data-testid="stSidebar"] { background: #101820; border-right: 0.5px solid #26364a; }
h1, h2, h3, h4 { font-family: Georgia, 'Times New Roman', serif !important; color: #d6e4ec !important; font-weight: 500 !important; }
[data-testid="stMetric"] { background: #141c26; border: 0.5px solid #2c4058; border-radius: 8px; padding: 0.6rem 0.9rem; }
[data-testid="stMetricLabel"] { color: #7f95a6 !important; }
div[data-testid="stAlert"] { background: #141c26; border: 0.5px solid #2c4058; color: #d6e4ec; }
button[kind="primary"] { background: #1d3a47 !important; border: 0.5px solid #6fb7c9 !important; color: #d6e4ec !important; }
.hk-sub { font-family: Georgia, serif; color: #7f95a6; font-size: 1rem; margin: 0 0 1.2rem; }
.hk-title { font-family: Georgia, serif; color: #d6e4ec; font-size: 2rem; font-weight: 500; letter-spacing: 0.5px; margin: 0.2rem 0 0.2rem; }
.hk-card { background: #141c26; border: 0.5px solid #2c4058; border-radius: 8px; padding: 14px 16px; margin: 0 0 10px; }
.hk-card.oos { border-style: dashed; }
.hk-row { display: flex; justify-content: space-between; align-items: center; gap: 10px; }
.hk-claim { font-family: Georgia, serif; font-size: 1rem; color: #d6e4ec; }
.hk-muted { font-size: 0.8rem; color: #7f95a6; margin-top: 6px; }
.hk-badge { display: inline-flex; align-items: center; gap: 6px; font-size: 0.78rem; font-weight: 500; padding: 3px 10px; border-radius: 4px; border: 0.5px solid; white-space: nowrap; }
.hk-supports { color: #bfeadf; border-color: #3f9a8c; background: #10282a; }
.hk-refutes { color: #f0c19a; border-color: #b86a30; background: #33200f; }
.hk-nei { color: #b8c6d3; border-color: #56677a; background: #1a232d; }
.hk-vein { display: flex; align-items: center; margin: 10px 0; }
.hk-vein i { display: block; width: 7px; height: 7px; border-radius: 50%; background: #6fb7c9; flex: none; }
.hk-vein b { display: block; height: 0; border-top: 1px dotted #6fb7c9; flex: 1; }
.hk-ev { font-size: 0.85rem; line-height: 1.6; color: #b9ccd8; border-left: 2px solid #6fb7c9; padding-left: 10px; margin: 6px 0; }
.hk-flag { font-size: 0.8rem; color: #d8b56f; margin-top: 8px; }
.hk-orb { width: 13px; height: 13px; border-radius: 50%; border: 1px solid #6fb7c9; display: inline-block; margin-right: 6px; }
.hk-orb.on { background: #cfe6ef; }
.hk-meter { display: flex; justify-content: space-between; align-items: center; }
</style>
"""

_ORBS = 8
_LEVEL_COLOR = {"LOW": "#4fb3a4", "MODERATE": "#d8b56f", "HIGH": "#e0905a", "UNVERIFIABLE": "#8aa0b0"}


def esc(x: Any) -> str:
    return html.escape("" if x is None else str(x), quote=True)


def header_html(title: str, subtitle: str) -> str:
    """Cave ceiling (flat stalactite silhouettes and a few motes) followed by the title."""
    svg = (
        '<svg viewBox="0 0 680 90" preserveAspectRatio="xMidYMin slice" role="img" aria-label="Cave ceiling" '
        'style="width:100%;height:90px;display:block">'
        '<rect width="680" height="90" fill="#0c1117"/>'
        '<path d="M0 0H680V24L655 24L645 58L634 24L600 24L588 80L575 24L520 24L508 46L497 24L440 24L428 88L414 24L350 24L340 56L330 24'
        'L270 24L256 74L243 24L180 24L170 50L160 24L110 24L98 86L85 24L40 24L30 42L20 24L0 24Z" fill="#17212d"/>'
        '<path d="M0 0H680V10L610 10L600 30L590 10L470 10L458 38L446 10L300 10L290 26L280 10L150 10L138 42L126 10L0 10Z" fill="#101820"/>'
        '<circle cx="120" cy="70" r="2" fill="#6fb7c9"/><circle cx="215" cy="56" r="1.5" fill="#cfe6ef"/>'
        '<circle cx="330" cy="78" r="2" fill="#6fb7c9"/><circle cx="470" cy="62" r="1.5" fill="#cfe6ef"/>'
        '<circle cx="560" cy="80" r="2" fill="#6fb7c9"/><circle cx="640" cy="68" r="1.5" fill="#cfe6ef"/></svg>'
    )
    return f'{svg}<div class="hk-title">{esc(title)}</div><div class="hk-sub">{esc(subtitle)}</div>'


def risk_meter_html(score: float, level: str, action: str) -> str:
    score = max(0.0, min(1.0, float(score or 0.0)))
    filled = round(score * _ORBS)
    orbs = "".join(f'<span class="hk-orb{" on" if i < filled else ""}"></span>' for i in range(_ORBS))
    color = _LEVEL_COLOR.get(str(level).upper(), "#8aa0b0")
    return (
        f'<div class="hk-card hk-meter" role="img" aria-label="Hallucination risk {esc(level)}, score {score:.2f}">'
        f'<div><div class="hk-muted" style="margin:0 0 8px">Hallucination risk</div>{orbs}</div>'
        f'<div style="text-align:right"><div style="font-family:Georgia,serif;font-size:1.2rem;color:{color}">{esc(str(level).capitalize())}</div>'
        f'<div class="hk-muted" style="margin:2px 0 0">{esc(str(action).replace("_", " ").capitalize())} · score {score:.2f}</div></div></div>'
    )


def verdict_kind(label: Optional[str], out_of_scope: bool = False) -> Dict[str, str]:
    """Maps a verifier label to css class, text label and glyph. The text label is always present."""
    if out_of_scope:
        return {"css": "hk-nei", "text": "Out of scope", "glyph": "?"}
    lab = str(label or "").upper().strip()
    if lab in ("SUPPORTS", "SUPPORT"):
        return {"css": "hk-supports", "text": "Supports", "glyph": "✓"}
    if lab in ("REFUTES", "CONTRADICT", "CONTRADICTED"):
        return {"css": "hk-refutes", "text": "Refutes", "glyph": "✗"}
    return {"css": "hk-nei", "text": "Not enough info", "glyph": "?"}


def claim_card_html(claim: Dict[str, Any], assessed: Optional[Dict[str, Any]] = None) -> str:
    """One claim card. `assessed` is the matching entry of risk_scoring's evaluated_claims (carries the experimental flags)."""
    oos = bool(claim.get("out_of_scope"))
    kind = verdict_kind(claim.get("predicted_label"), oos)
    conf = float(claim.get("confidence") or 0.0)
    head = (
        f'<div class="hk-row"><div class="hk-claim">{esc(claim.get("claim_text", ""))}</div>'
        f'<span class="hk-badge {kind["css"]}"><span aria-hidden="true">{kind["glyph"]}</span>{kind["text"]}</span></div>'
    )
    if oos:
        return (f'<div class="hk-card oos">{head}<div class="hk-muted">Beyond the map: this claim looks unrelated to the biomedical '
                f'corpus, so no verdict is given.</div></div>')
    body = f'<div class="hk-muted">Verifier confidence: {conf:.0%}</div>'
    docs: List[Dict[str, Any]] = claim.get("retrieved_documents") or []
    if docs:
        for d in docs:
            passage = (d.get("selected_passage") or d.get("full_abstract") or "")[:600]
            body += (f'<div class="hk-vein"><i></i><b></b><i></i></div><div class="hk-ev"><strong>[Doc {esc(d.get("doc_id"))}]</strong> '
                     f'<em>{esc(d.get("title", ""))}</em><br>{esc(passage)}</div>')
    else:
        body += '<div class="hk-muted">No document in the corpus was relevant enough. That is a coverage gap, not proof the claim is false.</div>'
    if assessed and assessed.get("self_confidence") is not None:
        sc = float(assessed["self_confidence"])
        if assessed.get("confident_but_unsupported"):
            body += (f'<div class="hk-flag">⚠ Confident but unsupported: the model gave this {sc:.0f} out of 100 without seeing evidence. '
                     f'Experimental, not yet validated.</div>')
        else:
            body += f'<div class="hk-muted">Model confidence without evidence: {sc:.0f} out of 100 (experimental)</div>'
    return f'<div class="hk-card">{head}{body}</div>'
