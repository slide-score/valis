__version__ = "1.2.0"

import os as _os

# Idle OpenCV and OpenBLAS worker threads busy-wait for new work by default, which
# burns CPU between the many short parallel calls VALIS makes. Let them sleep instead:
# on 20 CPUs this saved roughly 10-20% of the CPU time of a registration at about the
# same wall time. Both libraries read these settings when they are loaded, so they only
# take effect if cv2 / numpy have not been imported yet; set them in the environment
# to be sure. Values already in the environment are kept.
for _k, _v in (("OPENCV_THREAD_POOL_ACTIVE_WAIT_WORKER", "0"),
               ("OPENCV_THREAD_POOL_ACTIVE_WAIT_MAIN", "0"),
               ("OPENBLAS_THREAD_TIMEOUT", "4")):
    _os.environ.setdefault(_k, _v)
del _k, _v

from . import affine_optimizer
from . import feature_detectors
from . import feature_matcher
from . import non_rigid_registrars
from . import preprocessing
from . import registration
from . import serial_non_rigid
from . import serial_rigid
from . import slide_io
from . import slide_tools
from . import valtils
from . import viz
from . import warp_tools
from . import micro_rigid_registrar

__all__ = ["affine_optimizer",
           "feature_detectors",
           "feature_matcher",
           "non_rigid_registrars",
           "preprocessing",
           "registration",
           "serial_non_rigid",
           "serial_rigid",
           "slide_io",
           "slide_tools",
           "valtils",
           "viz",
           "warp_tools",
           "micro_rigid_registrar"
           ]