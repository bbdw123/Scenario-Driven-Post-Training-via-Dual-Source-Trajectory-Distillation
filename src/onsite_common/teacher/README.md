# Active Teacher

The selected Teacher bundle is teacher_v4_multimodal. Its active planning,
control adapter, shadow observation, takeover decision and scorer live under
v4/; the pinned external planner entrypoint is separately hash-verified.
The registry selects and validates the complete bundle, including the takeover
source SHA-256. A behavioral revision gets a new version directory; episodes
record the selected version and collection commit. Git preserves code history.
