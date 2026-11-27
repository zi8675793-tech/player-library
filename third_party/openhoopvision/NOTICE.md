# OpenHoopVision SVTRv2 adapter attribution

`app/features/models/svtrv2.py` adapts the inference architecture from
https://github.com/feifeifei85/OpenHoopVision-core/blob/33100c37d69bbef83a9d4769a4e1dda66e772972/models/jersey_number.py.

The publisher identifies original code and project-trained model artifacts as
Apache License 2.0 in that revision's README. The architecture acknowledges
OpenOCR (SVTRv2). This copy removes unused reader/imports, adds attribution,
and applies project formatting; parameter names and mathematical operations
are retained. The adapter and benchmark are new project code.

Checkpoint: basketball_jersey_number.ckpt, 79,108,911 bytes,
SHA-256 c80048eaa1fb746dae88e71c208ef543d10f0427729e928aee84c3af34e73cbf.
Weights are kept in experiment artifacts and are not bundled in Git.
The publisher does not document training image/game provenance sufficiently
for a held-out basketball generalization claim.
