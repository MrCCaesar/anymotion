# AnyTerrain Phase 2 AS2W | Revision 1
2026-12-24 | User explicitly approved the Phase 2 restatement and choices 1B and 2B.
- Use AnyTerrain and AnyTO for AS2W on the same six 0.30 m treads and 0.15 m rises, same endpoints. Single-level full-body contact-implicit optimization. No preassigned phases, wheel lift order, contact times, rolling windows or landing positions.
- Primary: 3/3 reach the top and maintain their minimum effective support continuously. Free 0 (flight permitted), Hybrid 2, Crawl 3. Effective wheel support >5 N and 0 to 1 mm gap. Zero environment and self penetration. Hybrid and Crawl peak vertical load <=1.5 body weights and absolute pitch <=35 degrees. Duration caps Free 12 s, Hybrid 15 s, Crawl 25 s.
- Balance rolling, stepping, smoothness and efficiency, letting the optimizer choose rolling fraction. Soft goals for Hybrid and Crawl: effective rolling fraction >=40% and peak loaded slip <=0.05 m/s.
- Finite-width cylinder, true hubs/axes/contact points, rolling kinematics and contact moments, load-dependent no-slip, reward useful rolling and discourage airborne spin. Continuous support validation. Synchronized interactive comparison including per-wheel speeds, cumulative rolling distance, rolling/holding/swing/slip, support count, rolling ratio, forces, attitude, dynamics residuals and metrics. Preserve earlier results.
## History
2026-12-24 | r1 | Approved in chat.
