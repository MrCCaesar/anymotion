# AnyTerrain design | Revision 1

Approved 2026-12-24. User explicitly confirmed 1B, 2B, 3C, 4B, 5A and requested a complete technical design, interface design and rollout plan grounded in the current AnyMotion codebase.

- Design AnyTerrain traversal tasks and trajectory optimization for every AnyFlip robot, adapted to morphology and capabilities. The goal is to move from one end of the terrain to the other without prescribing a contact schedule. Build on the stepping stone and stair experiments and use task definition and solving conventions similar to AnyTO.
- Support individual and freely composed terrain segments including stairs, uphill ramps, random rough ground and stepping stones.
- Include configurable simultaneous minimum supporting feet, flight, duration, stride, forces and posture, style presets, and user-defined costs and constraints.
- Default to single-level full-body contact-implicit optimization with extension points for alternative initializers and solvers.
- Deliver the design inline only. Cover architecture and package boundaries, terrain queries, formulation and morphology adaptation, styles and extension interfaces, Python/config/CLI, initialization and convergence, visualization and physical feasibility validation, implementation phases and acceptance. No business code changes in this phase.

## History
2026-12-24 | r1 | Initial scope explicitly approved in chat.
