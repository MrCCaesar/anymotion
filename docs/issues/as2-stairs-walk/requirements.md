# AS2 stair walk — revision 1
2026-12-23. User expressly confirmed implementation and acceptance criteria in the preceding restatement.

- Optimize AS2 only on the same six 0.30 m deep, 0.15 m high steps from rest to rest. Retain the single-level full-body AnyTO contact-implicit framework. No predefined contact phases, gait, footholds or leg order. Preserve previous outputs, save the new run separately and leave the AS2W model unchanged.
- Primary requirement: at least two effectively supporting feet at every instant, with zero flight and single-support time (old 0.532 s and 0.744 s). Hard lower total load and upper per-foot load share. Address phantom support and between-node penetration.
- Peak total vertical load <=1.5 body weights, absolute pitch <=35 degrees, no environment or self penetration (0 mm), duration <=12 s. Aim to reduce largest unloaded horizontal stride to <=45 cm as a soft objective, not a mandatory tread sequence.
- Soft front/rear and left/right load distribution, reduced instantaneous mirror symmetry, CoM vertical acceleration, posture, angular velocity, contact force rate and swing length terms.
- Interactive before/after page with side-by-side replay, contact timelines, per-foot normal forces, live support count, CoM height and vertical acceleration, trunk pitch and roll, dynamics residuals, comparison table, play/pause/speed/seek.
## History
2026-12-23 — initial AS2 implementation scope and thresholds explicitly confirmed. Separate from completed theory-only analysis.
