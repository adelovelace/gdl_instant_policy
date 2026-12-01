"""RLBench evaluation harness.

    run_eval.py   rollout loop, success accounting, CLI
    obs_config.py what the cameras render (the main performance knob)
    recording.py  episode video, enabled by --record
    metrics.py    Wilson intervals
    policies.py   policy interface; the graph-diffusion model plugs in here

Default observation config is front + wrist, point cloud + mask, no RGB:
measured 2.4x faster than set_all(True), and the model never reads RGB.
--record enables RGB for the recording camera and costs that speedup back, so
score runs and video runs are kept separate.
"""
