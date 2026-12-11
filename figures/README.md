# Figures

Vector sources (`.svg`) and 2x raster exports (`.png`) for the diagrams, plus
the LaTeX-rendered pair used in the report.

| File | What it shows | Where it is used |
|---|---|---|
| `fig1_graph_architecture.*` | The three graph transformers (sigma, phi, psi), their node types and the `to` / `ctx` / `hist` / `act` relations. Extension A's `hist` relation is the dashed orange edge. | deck slide `graph`; same content as Figure 1 of the report |
| `fig2_loss_decomposition.*` | Dumbbell on a log axis: flow term vs gripper term for each of the four variants. Shows the ~3-orders-of-magnitude imbalance and that Extension A's gain sits almost entirely in the gripper term. | deck slide `res-val`; panel (a) of Figure 2 of the report |
| `fig3_attention_lag.*` | Where the `hist` relation attends, by lag, for the `history` variant: share of attention mass and share of argmax picks. | deck slide `attention`; panel (c) of Figure 2 of the report |
| `fig4_collision_demo.*` | Extension B made visible: one pseudo-task rendered twice, top and side view, from the same scene and the same endpoints. Left/top row is the straight interpolation with its colliding waypoints marked and the struck object tinted; bottom row is the repaired path. Regenerate with `./docker/run.sh python3 scripts/demo_collision.py --out figures`. | deck, and available for the report |
| `fig5_attention_graph.*` | The learned attention laid over the graph itself, in the style of the paper's Figure 5: every `ctx` edge (2 demos x 10 waypoints -> the current gripper) and every `hist` edge (3 past frames, chained and shortcut), coloured by attention relative to uniform on one shared scale. Regenerate with `./docker/run.sh python3 scripts/demo_attention.py --out figures`. | deck, and available for the report |
| `report_figures.pdf` | The two report figures as LaTeX renders them (TikZ + pgfplots), at final column width. | `report/report.tex` |

`fig4` is generated rather than hand-drawn: the script searches seeds for a scene
whose straight-line path actually collides and whose repair succeeds, so the figure
is a real sample of the generator rather than an illustration of it. `--seed` fixes
the search; the committed figure is scene seed 1.

`fig5` is read off the trained `history` checkpoint on a validation task, not drawn:
attention weights are averaged over heads and over both layers of the phi transformer,
then divided by the uniform share for that destination, so 1.0 means "exactly uniform"
and 0 means "ignored". `--variant`, `--task` and `--vmax` change the checkpoint, the
scene and the top of the colour scale. The task-snapshot column renders the sample's
own 2048-point clouds with the gripper at its pose; the pseudo-demonstration split is
generated geometry, so no camera image of those scenes exists.

Read the `ctx` panel with the report's mechanistic section beside it. The bright/dark
split is not the model picking out the useful part of the demonstration: demo waypoints
are encoded without their pose, so every `ctx` edge is identical except for the gripper
bit, and the attention takes exactly two values with the boundary at the grasp.
`tests/test_context_capacity.py` pins this.

The other `.svg` files are the authoritative source — they are the exact markup embedded in
the deck slides. To regenerate a `.png`, open the `.svg` in a browser at its native
viewBox size and screenshot at 2x device scale.

Palette: `#2F6FED` (blue) and `#E8833A` (orange) on `#EAEDE6` / `#F7F8F4` surfaces.
Checked for CVD separation (worst adjacent pair: deltaE 30.6 protan, 30.3 tritan);
the orange falls below 3:1 contrast against the surface, which is why every orange
mark carries a direct value label rather than relying on colour alone.
