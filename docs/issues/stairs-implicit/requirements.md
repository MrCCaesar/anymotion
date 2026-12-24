# Stair ascent — revision 1
2026-12-23. User explicitly confirmed the full preceding scope and the order below.

- Prefer existing AnyMotion robots. First solve a quadruped ascent, then a four-wheeled quadruped ascent, then compare results. If necessary consider Go2 and Go2-W.
- Six stairs, tread depth 0.30 m, rise 0.15 m, total run 1.80 m and rise 0.90 m. Stand at rest at bottom and finish standing at rest on top.
- Use AnyTO single-level full-body contact-implicit trajectory optimization, free motion duration. No reduced model to choose contacts, prescribed gait, footholds, swing order, contact times or phases.
- Include friction, joint and motor limits, environment and self-collision. Address step edges, phantom support and between-node dynamic consistency. Smooth geometry may assist optimization, verify against actual stairs.
- Allow rolling, stepping, combinations and jumping for wheel legs. Include wheel spin, rolling and lateral no-slip.
- Acceptance evidence for each robot: solve and visualize motion, contact forces, inferred phases and dynamics residuals. Compare the two results.

## History
2026-12-23 — initial scope explicitly confirmed by the user, including preference for library models and quadruped first.
