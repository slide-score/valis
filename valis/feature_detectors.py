"""Functions and classes to detect and describe image features

Bundles OpenCV feature detectors and descriptors into the FeatureDD class

Also makes it easier to mix and match feature detectors and descriptors
from different pacakges (e.g. skimage and OpenCV). See CensureVggFD for
an example

"""

import cv2
from skimage import feature, exposure
from skimage import color as skcolor
import numpy as np
import traceback
import threading
from . import valtils
from . import warp_tools
from . import preprocessing
from . import ort_models


DEFAULT_FEATURE_DETECTOR = cv2.BRISK_create()
"""The default OpenCV feature detector"""

MAX_FEATURES = 7500

"""Maximum number of image features that will be recorded. If the number
of features exceeds this value, the MAX_FEATURES features with the
highest response will be returned."""


def select_keypoints_spread(xy, response, n_keep, shape_rc, per_cell=4):
    """Choose n_keep keypoints spread over the image.

    The image is split into a grid with about n_keep / per_cell cells. Keypoints are
    taken round by round: first the strongest keypoint of every cell, then the second
    strongest, and so on, strongest first within a round. Cells with few keypoints
    leave their share to the others. Without this, the strongest responses can cluster
    in a few high-contrast places (bright blobs, scan stripes, tissue edges).

    Returns the indices of the kept keypoints.
    """
    n_cells = max(1, int(np.ceil(n_keep / per_cell)))
    h, w = shape_rc
    n_rows = max(1, int(round(np.sqrt(n_cells * h / w))))
    n_cols = max(1, int(np.ceil(n_cells / n_rows)))
    row = np.clip((xy[:, 1] * n_rows / h).astype(int), 0, n_rows - 1)
    col = np.clip((xy[:, 0] * n_cols / w).astype(int), 0, n_cols - 1)
    cell = row * n_cols + col
    # rank of each keypoint within its cell, 0 = strongest
    order = np.lexsort((-response, cell))
    rank = np.empty(len(xy), dtype=int)
    starts = np.r_[0, np.flatnonzero(np.diff(cell[order])) + 1]
    run_start = np.repeat(starts, np.diff(np.r_[starts, len(order)]))
    rank[order] = np.arange(len(order)) - run_start
    return np.lexsort((-response, rank))[:n_keep]


def filter_features(kp, desc, n_keep=MAX_FEATURES):
    """Get keypoints with highest response

    Parameters
    ----------
    kp : list
        List of cv2.KeyPoint detected by an OpenCV feature detector.

    desc : ndarray
        2D numpy array of keypoint descriptors, where each row is a keypoint
        and each column a feature.

    n_keep : int
        Maximum number of features that are retained.

    Returns
    -------
    Keypoints and and corresponding descriptors that the the n_keep highest
    responses.

    """

    response = np.array([x.response for x in kp])
    keep_idx = np.argsort(response)[::-1][0:n_keep]
    return [kp[i] for i in keep_idx], desc[keep_idx, :]


class FeatureDD(object):
    """Abstract class for feature detection and description.

    User can create other feature detectors as subclasses, but each must
    return keypoint positions in xy coordinates along with the descriptors
    for each keypoint.

    Note that in some cases, such as KAZE, kp_detector can also detect
    features. However, in other cases, there may need to be a separate feature
    detector (like BRISK or ORB) and feature descriptor (like VGG).

    Attributes
    ----------
        kp_detector : object
            Keypoint detetor, by default from OpenCV

        kp_descriptor : object
            Keypoint descriptor, by default from OpenCV

        kp_detector_name : str
            Name of keypoint detector

        kp_descriptor : str
            Name of keypoint descriptor

    Methods
    -------
    detectAndCompute(image, mask=None)
        Detects and describes keypoints in image

    """

    def __init__(self, kp_detector=None, kp_descriptor=None, rgb=False, n_levels=1, num_features=None,
                 kp_selection="response"):
        """
        Parameters
        ----------
            kp_detector : object
                Keypoint detetor, by default from OpenCV

            kp_descriptor : object
                Keypoint descriptor, by default from OpenCV

        """

        self.kp_detector = kp_detector
        self.kp_descriptor = kp_descriptor
        self.rgb = rgb
        self.n_levels = n_levels
        # Maximum number of keypoints to describe (strongest responses first). Only used when
        # there is a separate detector, so the descriptor isn't computed for keypoints that are
        # dropped anyway. None keeps the previous behaviour (cap at MAX_FEATURES after describing).
        self.num_features = num_features
        # How num_features keypoints are chosen: "response" keeps the strongest responses,
        # "grid" spreads them over the image (see select_keypoints_spread).
        self.kp_selection = kp_selection

        if kp_descriptor is not None and kp_detector is not None:
            # User provides both a detector and descriptor #
            self.kp_descriptor_name = kp_descriptor.__class__.__name__
            self.kp_detector_name = kp_detector.__class__.__name__

        if kp_descriptor is None and kp_detector is not None:
            # Will be using kp_descriptor for detectAndCompute #
            kp_descriptor = kp_detector
            kp_detector = None

        if kp_descriptor is not None and kp_detector is None:
            # User provides a descriptor, which must also be able to detect #
            self.kp_descriptor_name = kp_descriptor.__class__.__name__
            self.kp_detector_name = self.kp_descriptor_name

            try:
                _img = np.zeros((10, 10), dtype=np.uint8)
                kp_descriptor.detectAndCompute(_img, mask=None)

            except:
                traceback_msg = traceback.format_exc()
                msg = f"{self.kp_descriptor_name} unable to both detect and compute features. Setting to {DEFAULT_FEATURE_DETECTOR.__class__.__name__}"
                valtils.print_warning(msg, traceback_msg=traceback_msg)

                self.kp_detector = DEFAULT_FEATURE_DETECTOR

    def _detect_and_compute(self, image, mask=None):
        """Detect the features in the image

        Detect the features in the image using the defined kp_detector, then
        describe the features using the kp_descriptor. The user can override
        this method so they don't have to use OpenCV's Keypoint class.

        Parameters
        ----------
        image : ndarray
            Image in which the features will be detected. Should be a 2D uint8
            image if using OpenCV

        mask : ndarray, optional
            Binary image with same shape as image, where foreground > 0,
            and background = 0. If provided, feature detection  will only be
            performed on the foreground.

        Returns
        -------
        kp : ndarry
            (N, 2) array positions of keypoints in xy corrdinates for N
            keypoints

        desc : ndarry
            (N, M) array containing M features for each of the N keypoints

        """

        image = exposure.rescale_intensity(image, out_range=(0, 255)).astype(np.uint8)
        if self.kp_detector is not None:
            detected_kp = self.kp_detector.detect(image)
            n_keep = getattr(self, "num_features", None)
            if n_keep is not None and len(detected_kp) > n_keep:
                response = np.array([k.response for k in detected_kp])
                if getattr(self, "kp_selection", "response") == "grid":
                    xy = np.array([k.pt for k in detected_kp])
                    keep_idx = select_keypoints_spread(xy, response, n_keep, image.shape[:2])
                else:
                    keep_idx = np.argsort(response, kind="stable")[::-1][:n_keep]
                detected_kp = tuple(detected_kp[i] for i in np.sort(keep_idx))
            kp, desc = self.kp_descriptor.compute(image, detected_kp)

        else:
            kp, desc = self.kp_descriptor.detectAndCompute(image, mask=mask)

        if desc.shape[0] > MAX_FEATURES:

            kp, desc = filter_features(kp, desc)

        kp_pos_xy = np.array([k.pt for k in kp])

        return kp_pos_xy, desc

    def detect_and_compute(self, image, mask=None):

        all_kp = []
        all_desc = []

        s = 0.5
        detect_img = image
        for i in range(self.n_levels):
            print(f"detecting features in level {i} with image shape {detect_img.shape}")
            kp_pos_xy, desc = self._detect_and_compute(detect_img, mask)
            kp_pos_xy *= 1/(s**i)
            all_kp.append(kp_pos_xy)
            all_desc.append(desc)
            if self.n_levels > 1:
                detect_img = warp_tools.rescale_img(detect_img, s)

        all_kp = np.vstack(all_kp)
        all_desc = np.vstack(all_desc)

        return all_kp, all_desc

# Thin wrappers around OpenCV detectors and descriptors #


class OrbFD(FeatureDD):
    """Uses ORB for feature detection and description"""
    def __init__(self, kp_descriptor=cv2.ORB_create(MAX_FEATURES), *args, **kwargs):
        super().__init__(kp_descriptor=kp_descriptor, *args, **kwargs)


class BriskFD(FeatureDD):
    """Uses BRISK for feature detection and description"""
    def __init__(self, kp_descriptor=cv2.BRISK_create(), *args, **kwargs):
        super().__init__(kp_descriptor=kp_descriptor, *args, **kwargs)


class KazeFD(FeatureDD):
    """Uses KAZE for feature detection and description"""
    def __init__(self, kp_descriptor=cv2.KAZE_create(extended=False), *args, **kwargs):
        super().__init__(kp_descriptor=kp_descriptor, *args, **kwargs)


class AkazeFD(FeatureDD):
    """Uses AKAZE for feature detection and description"""
    def __init__(self, kp_descriptor=cv2.AKAZE_create(), *args, **kwargs):
        super().__init__(kp_descriptor=kp_descriptor, *args, **kwargs)


class DaisyFD(FeatureDD):
    """Uses BRISK for feature detection and DAISY for feature description"""
    def __init__(self, kp_detector=DEFAULT_FEATURE_DETECTOR,
                 kp_descriptor=cv2.xfeatures2d.DAISY_create(), *args, **kwargs):
        super().__init__(kp_detector=kp_detector, kp_descriptor=kp_descriptor, *args, **kwargs)


class LatchFD(FeatureDD):
    """Uses BRISK for feature detection and LATCH for feature description"""
    def __init__(self, kp_detector=DEFAULT_FEATURE_DETECTOR,
                 kp_descriptor=cv2.xfeatures2d.LATCH_create(rotationInvariance=True), *args, **kwargs):
        super().__init__(kp_detector=kp_detector, kp_descriptor=kp_descriptor, *args, **kwargs)


class BoostFD(FeatureDD):
    """Uses BRISK for feature detection and Boost for feature description"""
    def __init__(self, kp_detector=DEFAULT_FEATURE_DETECTOR,
                 kp_descriptor=cv2.xfeatures2d.BoostDesc_create(), *args, **kwargs):
        super().__init__(kp_detector=kp_detector, kp_descriptor=kp_descriptor, *args, **kwargs)


class VggFD(FeatureDD):
    """Uses BRISK for feature detection and VGG for feature description"""
    def __init__(self,  kp_detector=DEFAULT_FEATURE_DETECTOR,
                 kp_descriptor=cv2.xfeatures2d.VGG_create(scale_factor=5.0),
                 *args, **kwargs):
        super().__init__(kp_detector=kp_detector, kp_descriptor=kp_descriptor, *args, **kwargs)


class OrbVggFD(FeatureDD):
    """Uses ORB for feature detection and VGG for feature description"""
    def __init__(self,  kp_detector=cv2.ORB_create(nfeatures=MAX_FEATURES, fastThreshold=0), kp_descriptor=cv2.xfeatures2d.VGG_create(scale_factor=0.75), *args, **kwargs):
        super().__init__(kp_detector=kp_detector, kp_descriptor=kp_descriptor, *args, **kwargs)


class SKOrbVggFD(FeatureDD):
    """Uses ORB for feature detection and VGG for feature description"""
    def __init__(self,  kp_detector=cv2.ORB_create(nfeatures=MAX_FEATURES, fastThreshold=0), kp_descriptor=cv2.xfeatures2d.VGG_create(scale_factor=0.75), *args, **kwargs):
        super().__init__(kp_detector=kp_detector, kp_descriptor=kp_descriptor, *args, **kwargs)


# Example of a custom detector that uses the Censure feature detector
# from scikit-image along with the KAZE descriptor (OpenCV)
class FeatureDetector(object):
    """Abstract class that detects features in an image

    Features should be returned in a list of OpenCV cv2.KeyPoint objects.
    Useful if wanting to use a non-OpenCV feature detector

    Attributes
    ----------
    detector : object
        Object that can detect image features.

    Methods
    -------
    detect(image)

    Interface
    ---------
    Required methods are: detect

    """
    def __init__(self):
        self.detector = None

    def detect(self, image):
        """
        Use detector to detect features, and return keypoints as XY

        Returns
        ---------
        kp : KeyPoints
            List of OpenCV KeyPoint objects

        """
        pass


# Example of how to create a feature detector using OpenCV + skimage #

class SkCensureDetector(FeatureDetector):
    """A CENSURE feature detector from scikit image

    This scikit-image feature detecotr can be used with an
    OpenCV feature descriptor

    """
    def __init__(self, **kwargs):
        super().__init__()
        self.kp_detector = feature.CENSURE(**kwargs)

    def detect(self, image):
        """
        Detect keypoints in image using CENSURE.
        See https://scikit-image.org/docs/dev/api/skimage.feature.html#skimage.feature.CENSURE

        Uses keypoint info to create KeyPoint objects for OpenCV

        Paramters
        ---------
        image : ndarray
            image from keypoints will be detected


        Returns
        ---------
        kp : KeyPoints
            List of OpenCV KeyPoint objects


        """
        self.kp_detector.detect(image)
        self.kp_detector.keypoints = self.kp_detector.keypoints.astype(np.float32)
        base_patch_size = 31
        kp_scales = self.kp_detector.scales
        unique_scales = np.unique(kp_scales)
        scale_diff = np.min(np.diff(unique_scales))
        kp_ocatves = np.digitize(kp_scales, np.linspace(kp_scales.min(), kp_scales.max()+scale_diff, len(unique_scales)))
        cv_kp = [cv2.KeyPoint(x=self.kp_detector.keypoints[i][1],
                              y=self.kp_detector.keypoints[i][0],
                              size=int(base_patch_size*kp_ocatves[i]),
                              octave=kp_ocatves[i]
                          )
                    for i in range(self.kp_detector.keypoints.shape[0])
                    ]
        return cv_kp


class CensureVggFD(FeatureDD):
    def __init__(self, kp_detector=SkCensureDetector(mode="Octagon",
                 max_scale=8, non_max_threshold=0.02),
                 kp_descriptor=cv2.xfeatures2d.VGG_create(scale_factor=6.25), *args, **kwargs):

        super().__init__(kp_detector=kp_detector, kp_descriptor=kp_descriptor, *args, **kwargs)
        self.kp_descriptor_name = self.__class__.__name__
        self.kp_detector_name = self.__class__.__name__


# Example of a custom detector and descriptor using scikit-image #
class SkDaisy(FeatureDD):
    def __init__(self, dasiy_arg_dict=None, *args, **kwargs):
        """
        Create FeatureDD that uses scikit-image's dense DASIY
        https://scikit-image.org/docs/dev/auto_examples/features_detection/plot_daisy.html#sphx-glr-auto-examples-features-detection-plot-daisy-py

        """
        self.dasiy_arg_dict = {"step": 4,
                               "radius": 15,
                               "rings": 3,
                               "histograms": 8,
                               "orientations": 8,
                               "normalization": "l1",
                               "sigmas": None,
                               "ring_radii": None,
                               "visualize": False
                               }

        if dasiy_arg_dict is not None:
            self.dasiy_arg_dict.update(dasiy_arg_dict)

        self.kp_descriptor_name = self.__class__.__name__
        self.kp_detector_name = self.__class__.__name__

    def detect_and_compute(self, image, mask=None):
        descs = feature.daisy(image, **self.dasiy_arg_dict)

        # Keypoints in a regular grid, and each point has a feature array #
        # Below determines grid and then gets features
        rows = np.arange(0, descs.shape[0])
        cols = np.arange(0, descs.shape[1])
        all_rows, all_cols = np.meshgrid(rows, cols)

        all_rows = all_rows.reshape(-1)
        all_cols = all_cols.reshape(-1)
        n_samples = len(all_rows)

        flat_desc = [descs[all_rows[i]][all_cols[i]] for i in range(n_samples)]
        desc2d = np.vstack(flat_desc)

        step = self.dasiy_arg_dict["step"]
        radius = self.dasiy_arg_dict["radius"]
        feature_x = all_cols * step + radius
        feature_y = all_rows * step + radius
        kp_xy = np.dstack([feature_x, feature_y])[0]

        return kp_xy, desc2d


class KorniaFD(FeatureDD):
    """
    Abstract class for feature detectors whose features are matched with
    `feature_matcher.LightGlueMatcher` (kornia's pretrained models, exported to ONNX)
    """
    def __init__(self, num_features=MAX_FEATURES, rgb=False, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.rgb = rgb
        self.num_features = num_features


class DiskFD(KorniaFD):
    """
    DISK feature detector and descriptor.

    Runs kornia's pretrained DISK ('depth' weights), exported to ONNX, on onnxruntime
    (see `valis.ort_models`).

    Citation
    --------
    Michał Tyszkiewicz, Pascal Fua, and Eduard Trulls.
    Disk: learning local features with policy gradient.
    Advances in Neural Information Processing Systems, 33:14254–14265, 2020.

    """

    def __init__(self, num_features=MAX_FEATURES, quant_image=True, rgb=False, *args, **kwargs):
        """
        Parameters
        ----------
        num_features : int
            Maximum number of features to detect

        Notes
        -----
        onnxruntime providers are selected with the VALIS_ORT_PROVIDERS environment variable.
        """
        super().__init__(rgb=rgb, num_features=num_features, *args, **kwargs)
        self.kp_descriptor_name = "DISK"
        self.kp_detector_name = "DISK"
        self.light_glue_feature_name = "disk"
        self.quant_img = quant_image

    def __setstate__(self, state):
        # Pickles made with the removed PyTorch backend
        for k in ("disk", "_disk", "_model_cls", "backend", "device"):
            state.pop(k, None)
        self.__dict__.update(state)

    def _detect_and_compute(self, image, *args, **kwargs):
        """Detect the features in the image

        Parameters
        ----------
        image : ndarray
            Image in which the features will be detected. Can be
            single channel or RGB

        Returns
        -------
        kp : ndarry
            (N, 2) array positions of keypoints in xy corrdinates for N
            keypoints

        desc : ndarry
            (N, M) array containing M features for each of the N keypoints

        """

        img = preprocessing.img_to_array(image).astype(np.float32)
        kp_pos_xy, desc, _ = ort_models.disk_detect(img, n=self.num_features)

        return kp_pos_xy, desc
