"""Bind the unmodified official CSV wrapper to the selected project UniAD agent.

The official wrapper imports ``uniad_b2d_agent.UniadAgent``. This module is
put on PYTHONPATH only for that worker, so official CSV-writing methods remain
byte-for-byte unchanged while our selected student/shadow control stays active.
"""
from __future__ import annotations

import os

mode = os.environ.get("ONSITE_DRIVE_MODE")
if mode == "uniad":
    from uniad_b2d_trajectory_agent import UniadAgent as OfficialUniadAgent
    from src.onsite_uniad.collection.supervision.agent import SupervisionMixin

    class UniadAgent(SupervisionMixin, OfficialUniadAgent):
        pass
elif mode == "shadow":
    from src.onsite_uniad.collection.shadow_agent import UniADShadowAgent as UniadAgent
else:
    raise RuntimeError("official UniAD trajectory wrapper requires uniad or shadow mode")
