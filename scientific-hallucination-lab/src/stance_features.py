"""Hand-crafted stance cues (negation / direction / 'no effect' / numbers) for claim-vs-evidence pairs.

These are cheap proxies for the semantic reasoning a fine-tuned NLI model would do. They matter:
removing them lowered dev macro-F1 from 0.661 to 0.619 in our ablation.
"""

import re
from typing import List

import numpy as np

NEG = set("not no without neither nor never fail failed failure lack lacked absent absence unable none cannot negative nonsignificant insignificant unaffected unchanged".split())
INC = set("increase increased increases increasing higher elevated enhance enhanced improve improved promote promoted upregulated greater rise rose more induce induced activate activated raise raised boost gain gained associated positive risk".split())
DEC = set("decrease decreased decreases decreasing reduced reduce reduces lower declined decline suppress suppressed inhibit inhibited impair impaired downregulated less loss depleted block blocked attenuated diminished drop fell prevent prevented protect protective negative".split())
HEDGE = set("however but although whereas despite contrast unlike except only".split())
NO_EFFECT = re.compile(
    r"\b(no (?:significant |statistically significant )?(?:difference|effect|association|change|increase|decrease|improvement|benefit|relationship|evidence)"
    r"|did not|does not|was not|were not|not (?:significantly )?(?:associated|affect|differ|change|improve|reduce|increase))\b",
    re.I,
)
_NUM = re.compile(r"\d+(?:\.\d+)?")

STANCE_NAMES = [
    "c_neg", "c_inc", "c_dec", "c_hedge", "e_neg", "e_inc", "e_dec", "e_hedge", "c_dir", "e_dir", "dir_agree",
    "neg_xor", "neg_diff", "c_nums", "num_overlap", "num_cov", "c_noeff", "e_noeff", "noeff_e_only", "noeff_c_only", "ev_len",
]


def _counts(text: str):
    w = re.findall(r"[a-z][a-z-]*|n't", text.lower())
    return (
        sum(x in NEG or x == "n't" for x in w),
        sum(x in INC for x in w),
        sum(x in DEC for x in w),
        sum(x in HEDGE for x in w),
    )


def stance_feats(claim: str, ev: str) -> List[float]:
    cn, ci, cd, ch = _counts(claim)
    en, ei, ed, eh = _counts(ev)
    cdir, edir = ci - cd, ei - ed
    cnums, enums = set(_NUM.findall(claim)), set(_NUM.findall(ev))
    ne_c, ne_e = len(NO_EFFECT.findall(claim)), len(NO_EFFECT.findall(ev))
    return [
        cn, ci, cd, ch, en, ei, ed, eh, cdir, edir, float(np.sign(cdir) * np.sign(edir)), (cn % 2) ^ (en % 2), cn - en,
        len(cnums), len(cnums & enums), (len(cnums & enums) / len(cnums)) if cnums else -1,
        ne_c, ne_e, int(ne_e > 0 and ne_c == 0), int(ne_c > 0 and ne_e == 0), len(ev.split()),
    ]
