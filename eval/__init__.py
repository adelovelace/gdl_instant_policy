"""RLBench evaluation harness.

Always build observations with the minimal ObservationConfig (front + wrist,
point cloud + mask, no RGB): measured 2.4x faster than set_all(True), and the
model never reads RGB. See docker/bench_sim.py.
"""
