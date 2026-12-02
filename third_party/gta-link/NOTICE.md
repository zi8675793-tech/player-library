# GTA Tracklet Splitter (adapted)

- Upstream: https://github.com/sjc042/gta-link
- Paper: GTA: Global Tracklet Association for Multi-Object Tracking in Sports (ACCV 2024 Workshop)
- Upstream commit reviewed: `e4d5cc4065ceb1ec3fa9dc7478455f13a8d7f9ca`
- License: MIT (see `LICENSE`)
- Adapted in: `app/features/gta_split.py`

The DBSCAN-over-per-crop-embeddings suspicion step follows upstream
`refine_tracklets.py::detect_id_switch`. This project deliberately deviates:

- temporal runs are preserved; clusters are never emitted as non-contiguous tracklets;
- DBSCAN noise is not assigned to the nearest cluster;
- a boundary look-closer pass and an explicit transition buffer isolate uncertain frames;
- both sides are verified independently (appearance cohesion/separation and strong-OCR consensus);
- ambiguous or ping-pong tracks are deferred whole instead of split;
- the connector component is not adopted; the existing gallery handles association.

Thresholds are local mechanism defaults, not a reproduction of the published
SportsMOT numbers, and are not claimed to be calibrated for gallery purity.
