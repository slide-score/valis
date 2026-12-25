"""
Download pytorch model weights when building Docker container.
Weights get downloaded during initialization
"""

import torch
import kornia
from valis import feature_detectors, feature_matcher#, non_rigid_registrars



print("Downloading DiskFD weights")
disk_fd = feature_detectors.DiskFD(backend="torch")
print("Downloading DeDoDeFD weights")
dedode_fd = feature_detectors.DeDoDeFD()

# Models are loaded lazily: use them once so the weights are downloaded
disk_fd.disk
dedode_fd.dedode
feature_matcher.LightGlueMatcher(disk_fd, backend="torch").lg_matcher
feature_matcher.LightGlueMatcher(dedode_fd).lg_matcher

# raft_nr = non_rigid_registrars.RAFTWarper()
