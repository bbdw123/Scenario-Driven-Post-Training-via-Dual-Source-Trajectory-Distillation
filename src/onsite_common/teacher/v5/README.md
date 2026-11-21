# teacher_v5_pdm_lite

This version binds the pinned native Bench2Drive PDM-Lite `AutoPilot` and its
`PrivilegedRoutePlanner` to the project-owned `UniADControllerFrame`. The native
planner proposes and validates route shifts; the final selected control is
computed by the same UniAD PID/controller used by the Student.

The upstream source is immutable at commit `72f39a63423a5edef6904b1487e0360a64bcf445`.
This adapter does not copy or modify upstream code and is selected only when
`ONSITE_TEACHER_SHADOW_VERSION=teacher_v5_pdm_lite` is set explicitly.
