"""Methods and classes to read and write slides in the .ome.tiff format

"""

import os
from skimage import io, transform
import pyvips
import numpy as np
from PIL import Image
import pathlib
import re
import multiprocessing
from scipy import stats
from statistics import mode
import time
import sys
import re
import itertools
import xml.etree.ElementTree as elementTree
import unicodedata
from tqdm import tqdm
from difflib import get_close_matches
import traceback
import requests
import math
import cv2

# Optional import for SlideScore SDK
try:
    import slidescore
    SLIDESCORE_AVAILABLE = True
except ImportError:
    SLIDESCORE_AVAILABLE = False
    slidescore = None

from . import valtils
from . import slide_tools
from . import warp_tools
from . import valtils
from . import xml_tools


pyvips.cache_set_max(0)


# Optional dependencies #
#-----------------------#
# OME-XML writing (ome-types) is an optional extra, imported only when needed.
#
# The Bio-Formats (jpype1 + scyjava) and CZI (aicspylibczi) readers live in
# bioformats_io.py, which is left out of the wheel because those libraries are GPL.
# In a source checkout they work once the `bioformats` / `czi` dependency groups are
# installed. slide_io reaches them only through `_bf()`.

def _import_optional(module_name, extra):
    """Import an optional dependency, or raise an ImportError naming the extra"""
    import importlib
    try:
        return importlib.import_module(module_name)
    except ImportError as e:
        if extra in ("bioformats", "czi"):
            how = f"Install the `{extra}` dependency group (source checkout only)"
        else:
            how = f"Install it with `pip install valis-wsi[{extra}]`"
        msg = f"{module_name} is required for this operation but is not installed. {how}"
        raise ImportError(msg) from e


_BF_NOT_INCLUDED = ("Bio-Formats and CZI support is not included in this build of VALIS. "
                    "It is only available in a source checkout, with the `bioformats` "
                    "and/or `czi` dependency groups installed")


def _bf_module_present():
    """Whether bioformats_io.py is present (a source checkout, not the wheel)"""
    import importlib.util
    return importlib.util.find_spec(f"{__package__}.bioformats_io") is not None


def _bf():
    """The bioformats_io module with the Bio-Formats and CZI readers"""
    if not _bf_module_present():
        raise ImportError(_BF_NOT_INCLUDED)

    from . import bioformats_io
    return bioformats_io


def bioformats_available():
    """Whether Bio-Formats can be used: bioformats_io.py is present and jpype1 and scyjava are installed"""
    if not _bf_module_present():
        return False
    try:
        import jpype
        import scyjava
    except ImportError:
        return False

    return True


def jvm_started():
    """Whether the Bio-Formats JVM is running. Never imports jpype"""
    jpype = sys.modules.get("jpype")
    return jpype is not None and jpype.isJVMStarted()


def init_jvm(jar=None, mem_gb=10):
    """Initialize JVM for BioFormats (source checkout with the `bioformats` group only)"""
    _bf().init_jvm(jar=jar, mem_gb=mem_gb)


def kill_jvm():
    """Kill JVM for BioFormats. Does nothing if the JVM was never started"""
    if not jvm_started():
        return

    _bf().kill_jvm()


_BF_NAMES = frozenset(["BioFormatsSlideReader", "CziJpgxrReader", "get_bioformats_version",
                       "get_bf_readable_formats", "bf_to_numpy_dtype", "check_czi_jpegxr",
                       "check_to_use_bioformats", "get_bioformats_reader_and_meta",
                       "FormatTools", "BF_UNIT", "BF_MICROMETER", "ome", "loci"])


def __getattr__(name):
    # Names that moved to bioformats_io stay reachable as slide_io.<name>, so that
    # existing code and pickled registrars that refer to them still work
    if name in _BF_NAMES:
        return getattr(_bf(), name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


CMAP_AUTO = "auto"
"""
str: Default argument to get channel colors.
"""

DEFAULT_COMPRESSION = pyvips.enums.ForeignTiffCompression.DEFLATE
"""
Default tiff compression method
"""

MAX_TILE_SIZE = 2**10
"""int: maximum tile used to read or write images"""

BF_RDR = "bioformats"
"""str: Name of Bioformats reader."""

VIPS_RDR = "libvips"
"""str: Name of pyvips reader"""

OPENSLIDE_RDR = "openslide"
"""str: Name of OpenSlide reader"""

IMG_RDR = "skimage"
"""str: Name of image reader"""

PIXEL_UNIT = "pixel"
"""str: Physical unit when the unit can't be found in the metadata"""

MICRON_UNIT = u'\u00B5m'
"""str: Phyiscal unit for micron/micrometers"""

ALL_OPENSLIDE_READABLE_FORMATS = [".svs", ".tif", ".vms", ".vmu", ".ndpi", ".scn", ".mrxs", ".tiff", ".svslide", ".bif"]
"""list: File extensions that OpenSlide can read"""


# VIPS_READABLE_FORMATS = [".jpg", ".jpeg", ".jpe", ".jif", ".jfif", ".jfi",
#                            ".tif", ".tiff", ".png", ".webp", ".heif", ".heifs",
#                            ".heic", ".heics", ".avci", ".avcs", ".avif", ".hif", ".avif",
#                            ".fits", ".fit", ".fts", ".exr", ".pdf", ".svg", ".hdr",
#                            ".pbm", ".pgm", ".ppm", ".pfm",
#                            ".csv", ".gif", ".img", ".vips",
#                            ".nii", ".nii.gz",
#                            ".dzi" ".xml", ".dcm", ".ome.tiff", ".ome.tif"]

VIPS_READABLE_FORMATS = [*pyvips.get_suffixes(), *ALL_OPENSLIDE_READABLE_FORMATS, ".ome.tiff", ".ome.tif"]
"""list: File extensions that libvips can read. See https://github.com/libvips/libvips
"""


VIPS_RGB_FORMATS = [x.lower() for x in dir(pyvips.enums.Interpretation) if re.search("rgb", x.lower()) is not None]
"""list: List of libvips rgb formats
"""

BF_FORMAT_F = os.path.join(os.path.split(__file__)[0], "data/bf_formats.txt")


def read_bf_formats():
    bf_formats = open(BF_FORMAT_F, "r").read().split("\n")

    return bf_formats


if os.path.exists(BF_FORMAT_F):
    BF_READABLE_FORMATS = read_bf_formats()
else:
    BF_READABLE_FORMATS = None
"""list: File extensions that Bioformats can read.
   Filled in after initializing JVM"""

ALL_READABLE_FORMATS = list(set([*VIPS_READABLE_FORMATS, *BF_READABLE_FORMATS]))
OPENSLIDE_ONLY = None
"""list: File extensions that OpenSlide can read but Bioformats can't.
   Filled in after initializingJVM"""

OME_TYPES_PARSER = "lxml"


def vips2bf_dtype(vips_format):
    """Get bioformats equivalent of the pyvips pixel type

    Parameters
    ----------
    vips_format : str
        Format of the pyvips.Image

    Returns
    -------
    bf_dtype : str
        String format of Bioformats datatype

    """

    np_dtype = slide_tools.VIPS_FORMAT_NUMPY_DTYPE[vips_format]
    bf_dtype = slide_tools.NUMPY_FORMAT_BF_DTYPE[str(np_dtype().dtype)]

    return bf_dtype


def bf2vips_dtype(bf_dtype):
    """Get bioformats equivalent of the pyvips pixel type

    Parameters
    ----------
    bf_dtype : str
        String format of Bioformats datatype

    Returns
    -------
    vips_format : str
        Format of the pyvips.Image

    """

    np_type = slide_tools.BF_FORMAT_NUMPY_DTYPE[bf_dtype]
    vips_format = slide_tools.NUMPY_FORMAT_VIPS_DTYPE[np_type]

    return vips_format


def check_to_use_openslide(src_f):
    """Determine if OpenSlide can be used to read the slide

    Parameters
    ----------
    src_f : str
        Path to slide

    Returns
    -------
    use_openslide : bool
        Whether or not OpenSlide can be used to read the slide.
        This can happen if the file format is not readable by
        OpenSlide, or if pyvips wasn't installed with OpenSlide
        support.

    """

    use_openslide = False
    img_format = slide_tools.get_slide_extension(src_f)
    if img_format in ALL_OPENSLIDE_READABLE_FORMATS:
        try:
            vips_img = pyvips.Image.new_from_file(src_f)
            vips_fields = vips_img.get_fields()
            if "openslide.level-count" in vips_fields:
                use_openslide = True
        except pyvips.error.Error as e:
            traceback_msg = traceback.format_exc()
            valtils.print_warning(e, traceback_msg=traceback_msg)

    return use_openslide


def _ome_xml_from_tiff(src_f):
    """ImageDescription of the first page of a tiff, like `ome_types.from_tiff` reads"""
    vips_img = pyvips.Image.tiffload(src_f)
    if "image-description" not in vips_img.get_fields():
        raise ValueError(f"{src_f} has no ImageDescription")

    return vips_img.get("image-description")


def get_ome_info(x):
    """Get read-only OME-XML metadata (`xml_tools.OmeInfo`)

    Lightweight replacement for `get_ome_obj` when the metadata is only
    read, so that reading slides does not require ome-types.

    Paramters
    ---------
    x: str
        Either OME-XML or path to ome.tiff

    Returns
    -------
    ome_info : xml_tools.OmeInfo
        Has the same `images[i].pixels...` attributes as an
        ome_types.model.ome.OME object, and `to_xml()` returns the xml.
        None if the OME-XML could not be read.

    """

    x = str(x)
    is_file = os.path.exists(x)
    ome_info = None
    try:
        if is_file:
            ome_info = xml_tools.ome_from_xml(_ome_xml_from_tiff(x))
        else:
            ome_info = xml_tools.ome_from_xml(x)

    except Exception as e:
        # Sometimes the image description does not contain the ome-xml.
        # Seems to be the case for ImageJ exports, at least
        if is_file:
            try:
                if not bioformats_available():
                    raise ImportError(_BF_NOT_INCLUDED)
                bf_rdr, bf_meta = _bf().get_bioformats_reader_and_meta(x)
                meta_xml = str(bf_meta.dumpXML())
                ome_info = xml_tools.ome_from_xml(meta_xml)

            except Exception as e:
                valtils.print_warning(f"Could not get OME-XML for image {x}, due to the following error: {e}")

    return ome_info


def get_ome_obj(x):
    """Get ome_types.model.ome.OME object

    Requires the optional `ometiff` extra (ome-types). Use `get_ome_info`
    if the metadata only needs to be read.

    Paramters
    ---------
    x: str
        Either OME-XML or path to ome.tiff

    Returns
    -------
    ome_obj : ome_types.model.ome.OME

    """
    ome_types = _import_optional("ome_types", "ometiff")

    x = str(x)
    is_file = os.path.exists(x)
    ome_obj = None
    try:
        # Try to use ome-types
        if is_file:
            ome_fxn = ome_types.from_tiff
        else:
            ome_fxn = ome_types.from_xml

        ome_obj = ome_fxn(x)

        if len(ome_obj.images) == 0:
            ome_obj = ome_fxn(x, parser=OME_TYPES_PARSER)

    except Exception as e:
        # Sometimes the image description found by `ome_types.from_tiff`
        # does not contain the ome-xml. Seems to be the case for ImageJ exports, at least
        if is_file:
            try:
                bf_rdr, bf_meta = _bf().get_bioformats_reader_and_meta(x)
                meta_xml = bf_meta.dumpXML()
                meta_xml = str(meta_xml)
                ome_obj = ome_types.from_xml(meta_xml)
                if len(ome_obj.images) == 0:
                    ome_obj = ome_types.from_xml(meta_xml, parser=OME_TYPES_PARSER)

            except Exception as e:
                if ome_fxn == ome_types.from_tiff:
                    valtils.print_warning(f"Could not get OME-XML for image {x}, due to the following error: {e}")
                else:
                    valtils.print_warning(f"Could not get OME-XML, due to the following error: {e}")

    return ome_obj


def check_is_ome(src_f):
    is_ome = re.search(".ome", src_f) is not None and re.search(".tif*", src_f) is not None
    if is_ome:
        # Verify that image is valid ome.tiff
        ome_obj = get_ome_info(src_f)
        if ome_obj is None:
            is_ome = False

    return is_ome


def check_to_use_vips(src_f):

    f_extension = slide_tools.get_slide_extension(src_f)
    can_use_pyvips = f_extension.lower() in VIPS_READABLE_FORMATS

    return can_use_pyvips


def check_flattened_pyramid_tiff(src_f, check_with_bf=False):
    """Determine if a tiff is a flattened pyramid

    Determines if a slide is pyramid where each page/plane is a channel
    in the pyramid. An example would be one where the plane dimensions are
    something like
    [(600, 600), (600, 600), (600, 600), (300, 300), (300, 300), (300, 300)]
    for a 3 channel image with  2  pyramid levels. It seems that bioformats
    does not recognize these as pyramid images.

    Parameters
    ----------
    src_f : str
        Path to slide

    Returns
    -------
    is_flattended_pyramid : bool
        Whether  or not the slide is a flattened pyramid

    can_use_bf : bool
        Whether or not Bioformats will read the slide in the same way

    slide_dimensions : ndarray
        Dimensions (width, height) for each level in the  pyramid

    levels_start_idx : ndarray
        The indices indicating which pages/planes start the next
        pyramid level

    n_channels : int
        Number of channels in the slide

    """

    vips_img = pyvips.Image.new_from_file(src_f)
    vips_fields = vips_img.get_fields()

    is_flattended_pyramid = False
    can_use_bf = False

    if 'n-pages' in vips_fields:
        n_pages = vips_img.get("n-pages")
        all_areas = []
        all_dims = []
        all_n_channels = []
        level_starts = []
        prev_area = None
        for i in range(n_pages):
            try:
                page = pyvips.Image.new_from_file(src_f, page=i)
            except pyvips.error.Error as e:
                print(f"error at page {i}: {e}")
                continue

            w = page.width
            h = page.height
            nc = page.bands
            img_area = w*h*nc

            all_areas.append(img_area)
            all_dims.append([w, h])
            all_n_channels.append(nc)

            if prev_area is None:
                prev_area = img_area
                level_starts.append(0)

            else:
                if prev_area != img_area:
                    level_starts.append(i)

            prev_area = img_area

        level_starts = np.array(level_starts)
        area_diff = np.diff(all_areas)
        most_common_channel_count = mode(all_n_channels)

        unique_areas, _ = np.unique(all_areas, return_index=True)
        n_zero_diff = len(np.where(area_diff == 0)[0])
        if most_common_channel_count == 1 and n_zero_diff >= len(unique_areas):
            is_flattended_pyramid = True

        if is_flattended_pyramid:
            nchannels_per_each_level = np.diff(level_starts)
            last_level_channel_count = np.sum(all_n_channels[level_starts[-1]:])
            nchannels_per_each_level = np.hstack([nchannels_per_each_level,
                                                  last_level_channel_count])

            if last_level_channel_count == 3 and nchannels_per_each_level[0] != 3:
                # last level is probably a thumbnail
                nchannels_per_each_level = nchannels_per_each_level[:-1]
            n_channels = mode(nchannels_per_each_level)
            levels_start_idx = level_starts[np.where(nchannels_per_each_level==n_channels)[0]]
            slide_dimensions = np.array(all_dims)[levels_start_idx]

        else:
            slide_dimensions = all_dims
            levels_start_idx = np.arange(0, len(slide_dimensions))
            n_channels = most_common_channel_count

    else:
        return is_flattended_pyramid, can_use_bf, None, None, None
    # Now check if Bioformats reads it similarly #
    if check_with_bf:
        with valtils.HiddenPrints():
            bf_reader = _bf().BioFormatsSlideReader(src_f)
        bf_levels = len(bf_reader.metadata.slide_dimensions)
        bf_channels = bf_reader.metadata.n_channels
        can_use_bf = bf_levels >= len(slide_dimensions) and bf_channels == n_channels

    return is_flattended_pyramid, can_use_bf, slide_dimensions, levels_start_idx, n_channels


def check_xml_img_match(xml, vips_img, metadata, series=0):
    """ Make sure that provided xml and image match.
    If there is a mismatch (i.e. channel number), the values in the image take precedence
    """
    ome_obj = get_ome_info(xml)
    if len(ome_obj.images) > 0:
        ome_img = ome_obj.images[series].pixels
        ome_nc = ome_img.size_c
        ome_nt = ome_img.size_t
        ome_nz = ome_img.size_z
        ome_size_x = ome_img.size_x
        ome_size_y = ome_img.size_y
        ome_dtype = ome_img.type.name.lower()

        total_pages = ome_nc*ome_nt*ome_nz
    else:
        msg = f"ome-xml for {metadata.name} does not contain any metadata for any images"
        valtils.print_warning(msg)
        ome_nc = None
        ome_nt = None
        ome_nz = None
        ome_size_x = None
        ome_size_y = None
        ome_dtype = None
        total_pages = vips_img.bands

    vips_nc = vips_img.bands
    vips_size_x = vips_img.width
    vips_size_y = vips_img.height
    np_dtype = slide_tools.VIPS_FORMAT_NUMPY_DTYPE[vips_img.format]
    vips_bf_dtype = slide_tools.NUMPY_FORMAT_BF_DTYPE[str(np_dtype().dtype)].lower()

    if total_pages != vips_img.bands:
            msg = (f"For {metadata.name}, the ome-xml states there should be {total_pages} pages, but there is/are {vips_img.bands} pages in the image",
                   f"Assuming that all pages are channels (not time points or Z-axes), so updating the metadata to have {total_pages} channels")
            metadata.n_channels = vips_nc
            metadata.n_t = 1
            metadata.n_z = 1
            if ome_nc is not None :
                valtils.print_warning(msg)

    if ome_size_x != vips_size_x:
        msg = f"For {metadata.name}, the ome-xml states the width should be {ome_size_x}, but the image has a width of {vips_size_x}"
        if ome_size_x is not None:
            valtils.print_warning(msg)

    if ome_size_y != vips_size_y:
        msg = f"For {metadata.name}, the ome-xml states the height should be {ome_size_y}, but the image has a width of {vips_size_y}"
        if ome_size_y is not None:
            valtils.print_warning(msg)

    if ome_dtype != vips_bf_dtype:
        msg = f"For {metadata.name}, the ome-xml states the image type should be {ome_dtype}, but the image has type of {vips_bf_dtype}"
        metadata.bf_datatype = vips_bf_dtype
        metadata.bf_pixel_type = slide_tools.BF_DTYPE_PIXEL_TYPE[vips_bf_dtype]

        if ome_dtype is not None:
            valtils.print_warning(msg)

    return metadata


def metadata_from_xml(xml, name, server, series=0, metadata=None):
    """
    Extract metadata from OME-XML.
    """

    ome_info = get_ome_info(xml)
    ome_img = ome_info.images[series]

    if metadata is None:
        metadata = MetaData(name=name, server=server, series=series)

    if ome_img.pixels.big_endian is not None:
        metadata.is_little_endian = ome_img.pixels.big_endian == False

    has_channel_info = len(ome_img.pixels.channels) > 0

    if has_channel_info:
        samples_per_pixel = ome_img.pixels.channels[0].samples_per_pixel
        if samples_per_pixel is None:
            samples_per_pixel = ome_img.pixels.size_c
        metadata.is_rgb = samples_per_pixel == 3 and \
            ome_img.pixels.type.value == 'uint8' and \
            len(ome_img.pixels.channels) == 1
    else:
        # No channel info, so guess based on image shape and datatype
        metadata.is_rgb = ome_img.pixels.type.value == 'uint8' and ome_img.pixels.size_c == 3

    if ome_img.pixels.physical_size_x is not None:
        metadata.pixel_physical_size_xyu = (ome_img.pixels.physical_size_x, ome_img.pixels.physical_size_y, MICRON_UNIT)
    else:
        metadata.pixel_physical_size_xyu = (1, 1, PIXEL_UNIT)

    metadata.n_channels = ome_img.pixels.size_c
    metadata.n_z = ome_img.pixels.size_z
    metadata.n_t = ome_img.pixels.size_t
    metadata.original_xml = ome_info.to_xml()
    metadata.bf_datatype = ome_img.pixels.type.value
    metadata.bf_pixel_type = slide_tools.BF_DTYPE_PIXEL_TYPE[metadata.bf_datatype]

    if not metadata.is_rgb:
        if has_channel_info:
            metadata.channel_names = [ome_img.pixels.channels[i].name for i in range(metadata.n_channels)]
            metadata.channel_names = check_channel_names(metadata.channel_names, metadata.is_rgb, metadata.n_channels, src_f=name)
        else:
            metadata.channel_names = get_default_channel_names(metadata.n_channels, src_f=name)

    return metadata


def openslide_desc_2_omexml(vips_img):
    """Get basic metatad using openslide and convert to ome-xml

    """
    assert "openslide.vendor" in vips_img.get_fields(), "image does not appear to be openslide metadata"
    ome_types = _import_optional("ome_types", "ometiff")
    img_shape_wh = warp_tools.get_shape(vips_img)[0:2][::-1]
    x, y, z, c, t = get_shape_xyzct(shape_wh=img_shape_wh, n_channels=vips_img.bands)

    np_dtype = slide_tools.VIPS_FORMAT_NUMPY_DTYPE[vips_img.format]
    bf_datatype = slide_tools.NUMPY_FORMAT_BF_DTYPE[str(np_dtype().dtype)]

    new_img = ome_types.model.Image(
        id=f"Image:0",
        pixels=ome_types.model.Pixels(
            id="Pixels:0",
            size_x=x,
            size_y=y,
            size_z=z,
            size_c=c,
            size_t=t,
            type=bf_datatype,
            dimension_order='XYZCT',
            physical_size_x = eval(vips_img.get('openslide.mpp-x')),
            physical_size_x_unit = MICRON_UNIT,
            physical_size_y = eval(vips_img.get('openslide.mpp-y')),
            physical_size_y_unit = MICRON_UNIT,
            metadata_only=True
        )
    )

    # Should always be rgb, but checking anyway
    is_rgb = vips_img.interpretation in VIPS_RGB_FORMATS
    if is_rgb:
        rgb_channel = ome_types.model.Channel(id='Channel:0:0', samples_per_pixel=3)
        new_img.pixels.channels = [rgb_channel]

    new_ome = ome_types.OME()
    new_ome.images.append(new_img)

    img_xml = new_ome.to_xml()

    return img_xml



# Read slides #
class MetaData(object):
    """Store slide metadata

    To be filled in by a SlideReader object

    Attributes
    ----------

    name : str
        Name of slide.

    series : int
        Series number.

    server : str
        String indicating what was used to read the metadata.

    slide_dimensions :
        Dimensions of all images in the pyramid (width, height).

    is_rgb : bool
        Whether or not the image is RGB.

    pixel_physical_size_xyu :
        Physical size per pixel and the unit.

    channel_names : list
        List of channel names. None if image is RGB

    n_channels : int
        Number of channels.

    original_xml : str
        Xml string created by bio-formats

    bf_datatype : str
        String indicating bioformats image datatype

    optimal_tile_wh : int
        Tile width and height used to open and/or save image

    """

    def __init__(self, name, server, series=0):
        """

        Parameters
        ----------
        name : str
            Name of slide.

        server : str, optional
            String indicating what was used to read the metadata.

        series : int, optional
            Series number.

        """

        self.name = name
        self.series = series
        self.server = server
        self.slide_dimensions = []
        self.is_rgb = None
        self.pixel_physical_size_xyu = []
        self.channel_names = None
        self.n_channels = 0
        self.n_z = 1
        self.n_t = 1
        self.original_xml = None
        self.bf_datatype = None
        self.bf_pixel_type = None
        self.is_little_endian = None
        self.optimal_tile_wh = 1024


class SlideReader(object):
    """Read slides and get metadata

    Attributes
    ----------
    slide_f : str
        Path to slide

    metadata : MetaData
        MetaData containing some basic metadata about the slide

    series : int
        Image series

    """

    def __init__(self, src_f, *args, **kwargs):
        """
        Parameters
        -----------
        src_f : str
            Path to slide

        """

        self.src_f = str(src_f)
        self.metadata = None
        self.series = 0

    def slide2vips(self, level, xywh=None, *args, **kwargs):
        """Convert slide to pyvips.Image

        Parameters
        -----------
        level : int
            Pyramid level

        xywh : tuple of int, optional
            The region to be sliced from the slide. If None,
            then the entire slide will be converted. Otherwise
            xywh is the (top left x, top left y, width, height) of
            the region to be sliced.

        Returns
        -------
        vips_slide : pyvips.Image
            An  of the slide or the region defined by xywh

        """

    def slide2image(self, level, xywh=None, *args, **kwargs):
        """Convert slide to image

        Parameters
        -----------
        level : int
            Pyramid level

        xywh : tuple of int, optional
            The region to be sliced from the slide. If None,
            then the entire slide will be converted. Otherwise
            xywh is the (top left x, top left y, width, height) of
            the region to be sliced.

        Returns
        -------
        img : ndarray
            An image of the slide or the region defined by xywh

        """

    def guess_image_type(self):
        f"""Guess if image is {slide_tools.IHC_NAME} or {slide_tools.IF_NAME}

            Brightfield : RGB or uint8 + 3 channels (after removing alpha)
            Immunofluorescence: != 3 channels and not RGB

        Returns
        -------
        img_type : str
            Image type

        """

        if self.metadata.is_rgb:
            img_type = slide_tools.IHC_NAME
        else:
            img_type = slide_tools.IF_NAME

        return img_type

    def scale_physical_size(self, level):
        """Get resolution pyramid level

        Scale resolution to be for requested pyramid level

        Parameters
        ----------
        level : int
            Pyramid level

        Returns
        -------
        level_xy_per_px: tuple

        """

        level_0_shape = self.metadata.slide_dimensions[0]
        level_shape = self.metadata.slide_dimensions[level]
        scale_x = level_0_shape[0]/level_shape[0]
        scale_y = level_0_shape[1]/level_shape[1]

        level_xy_per_px = (scale_x * self.metadata.pixel_physical_size_xyu[0],
                           scale_y * self.metadata.pixel_physical_size_xyu[1],
                           self.metadata.pixel_physical_size_xyu[2])

        return level_xy_per_px

    def create_metadata(self):
        """ Create and fill in a MetaData object

        Returns
        -------
        metadata : MetaData
            MetaData object containing metadata about slide

        """

    def get_channel_index(self, channel):

        if isinstance(channel, int):
            matching_channel_idx = channel

        elif isinstance(channel, str):
            cnames = [x.upper() for x in self.metadata.channel_names]
            try:
                best_match = get_close_matches(channel.upper(), cnames)[0]
                matching_channel_idx = cnames.index(best_match)
                if best_match.upper() != channel.upper():
                    msg = f"Cannot find exact match to channel '{channel}' in {valtils.get_name(self.src_f)}. Using channel {best_match}"
                    valtils.print_warning(msg)
            except Exception as e:
                traceback_msg = traceback.format_exc()
                matching_channel_idx = 0
                msg = (f"Cannot find channel '{channel}' in {valtils.get_name(self.src_f)}."
                       f" Available channels are {self.metadata.channel_names}."
                       f" Using channel number {matching_channel_idx}, which has name {self.metadata.channel_names[matching_channel_idx]}")

                valtils.print_warning(msg)

        else:
            matching_channel_idx = 0

        return matching_channel_idx

    def get_channel(self, level, series, channel):
        """Get channel from slide

        Parameters
        ----------
        level : int
            Pyramid level

        series  : int
            Series number

        channel : str, int
            Either the name of the channel (string), or the index of the channel (int)

        Returns
        -------
        img_channel : ndarray
            Specified channel sliced from the slide/image

        """

        matching_channel_idx = self.get_channel_index(channel)
        image = self.slide2image(level=level, series=series)
        img_channel = image[..., matching_channel_idx]

        return img_channel

    def _check_rgb(self, *args, **kwargs):
        """Determine if image is RGB

        Returns
        -------
        is_rgb : bool
            Whether or not the image is RGB

        """

    def _get_channel_names(self, *args, **kwargs):
        """Get names of each channel

        Get list of channel names

        Returns
        -------
        channel_names : list
            List of channel names

        """

    def _get_slide_dimensions(self, *args, **kwargs):
        """Get dimensions of slide at all pyramid levels

        Returns
        -------
        slide_dims : ndarray
            Dimensions of all images in the pyramid (width, height).

        """

    def _get_pixel_physical_size(self, *args, **kwargs):
        """Get resolution of slide

        Returns
        -------
        res_xyu : tuple
            Physical size per pixel and the unit, e.g. u'\u00B5m'

        Notes
        -----
            If physical unit is micron, it must be u'\u00B5m',
            not mu (u'\u03bcm') or u.

        """


class VipsSlideReader(SlideReader):
    """Read slides using pyvips
    Pyvips includes OpenSlide and so can read those formats as well.

    Attributes
    ----------
    use_openslide : bool
        Whether or not openslide can be used to read this slide.

    is_ome : bool
        Whether ot not the side is an ome.tiff.

    Notes
    -----
    When using openslide, lower levels can only be read without distortion,
    if pixman version 0.40.0 is installed. As of Oct 7, 2021, Macports only has
    pixman version 0.38, which produces distorted lower level images. If using
    macports may need to install from source do  "./configure --prefix=/opt/local/"
    when installing from source.

    """
    def __init__(self, src_f, *args, **kwargs):
        super().__init__(src_f=src_f, *args, **kwargs)
        self.use_openslide = check_to_use_openslide(self.src_f)
        self.is_ome = check_is_ome(self.src_f)
        self.metadata = self.create_metadata()
        self.verify_xml()

    def create_metadata(self):

        vips_img = pyvips.Image.new_from_file(self.src_f)

        if "image-description" in vips_img.get_fields():
            is_image_J = re.search("imagej", vips_img.get("image-description").lower()) is not None
            if is_image_J and bioformats_available():
                slide_meta = self._get_metadata_bf()
                return slide_meta

        if self.use_openslide:
            server = OPENSLIDE_RDR
        else:
            server = VIPS_RDR

        meta_name = f"{os.path.split(self.src_f)[1]}_Series(0)".strip("_")
        slide_meta = MetaData(meta_name, server)

        slide_meta.is_rgb = self._check_rgb(vips_img)
        slide_meta.n_channels = vips_img.bands
        if (slide_meta.is_rgb and vips_img.hasalpha() >= 1) or self.use_openslide:
            # Will also remove alpha channel after reading
            slide_meta.n_channels = vips_img.bands - vips_img.hasalpha()
            vips_img = vips_img[0:3]

        slide_meta.slide_dimensions = self._get_slide_dimensions(vips_img)
        img_xml = self._get_xml(vips_img)
        if img_xml is not None:
            try:
               slide_meta = metadata_from_xml(xml=img_xml,
                                              name=slide_meta.name,
                                              server=server,
                                              metadata=slide_meta)
            except Exception as e:
                slide_meta = self._get_metadata_vips(slide_meta, vips_img)

        else:
            slide_meta = self._get_metadata_vips(slide_meta, vips_img)

        if slide_meta.is_rgb:
            slide_meta.channel_names = None

        if self.is_ome:
            toilet_roll = pyvips.Image.new_from_file(self.src_f, n=-1, subifd=-1)
            page = pyvips.Image.new_from_file(self.src_f, n=1, subifd=-1, access='random')
            n_pages = toilet_roll.height/page.height
            if n_pages > 1:
                slide_meta.n_channels = int(n_pages)

        return slide_meta

    def verify_xml(self):
        img_xml = self.metadata.original_xml
        if img_xml is not None and not self.use_openslide:
            # Don't check openslide images, as metadata counts alpha channel
            try:
                ome_info = get_ome_info(img_xml)
                assert len(ome_info.images) > 0
            except:
                return None
            read_img = self.slide2vips(0)
            self.metadata = check_xml_img_match(xml=img_xml, vips_img=read_img, metadata=self.metadata, series=self.series)

    def _get_metadata_vips(self, slide_meta, vips_img):
        slide_meta.n_channels = vips_img.bands
        slide_meta.channel_names = self._get_channel_names(vips_img, n_channels=slide_meta.n_channels)
        slide_meta.pixel_physical_size_xyu = self._get_pixel_physical_size(vips_img)
        np_dtype = slide_tools.VIPS_FORMAT_NUMPY_DTYPE[vips_img.format]
        slide_meta.bf_datatype = slide_tools.NUMPY_FORMAT_BF_DTYPE[str(np_dtype().dtype)]
        slide_meta.bf_pixel_type = slide_tools.BF_DTYPE_PIXEL_TYPE[slide_meta.bf_datatype]
        slide_meta.is_little_endian = sys.byteorder.startswith("l")
        slide_meta.original_xml = self._get_xml(vips_img)
        slide_meta.optimal_tile_wh = get_tile_wh(self, 0, warp_tools.get_shape(vips_img)[0:2][::-1])

        return slide_meta

    def _get_metadata_bf(self):
        with valtils.HiddenPrints():
            bf_reader = _bf().BioFormatsSlideReader(self.src_f)


        return bf_reader.metadata

    def _slide2vips_ome_one_series(self, level, *args, **kwargs):
        """Use pyvips to read an ome.tiff image that has only 1 series

        Pyvips throws an error when trying to read other series
        because they may have a different shape than the 1st one
        https://github.com/libvips/pyvips/issues/262

        Parameters
        -----------
        level : int
            Pyramid level

        xywh : tuple of int, optional
            The region to be sliced from the slide. If None,
            then the entire slide will be converted. Otherwise
            xywh is the (top left x, top left y, width, height) of
            the region to be sliced.

        Returns
        -------
        vips_slide : pyvips.Image
            An  of the slide or the region defined by xywh

        """

        toilet_roll = pyvips.Image.new_from_file(self.src_f, n=-1, subifd=level-1)
        page = pyvips.Image.new_from_file(self.src_f, n=1, subifd=level-1, access='random')
        if page.interpretation in VIPS_RGB_FORMATS:
            vips_slide = page
        else:
            page_height = page.height
            pages = [toilet_roll.crop(0, y, toilet_roll.width, page_height) for
                     y in range(0, toilet_roll.height, page_height)]

            vips_slide = pages[0].bandjoin(pages[1:])
            if vips_slide.bands == 1:
                vips_slide = vips_slide.copy(interpretation="b-w")
            else:
                vips_slide = vips_slide.copy(interpretation="multiband")

        return vips_slide

    def slide2vips(self, level, xywh=None, *args, **kwargs):
        """Convert slide to pyvips.Image

        Parameters
        -----------
        level : int
            Pyramid level

        xywh : tuple of int, optional
            The region to be sliced from the slide. If None,
            then the entire slide will be converted. Otherwise
            xywh is the (top left x, top left y, width, height) of
            the region to be sliced.

        Returns
        -------
        vips_slide : pyvips.Image
            An  of the slide or the region defined by xywh

        """
        if level < 0:
            valtils.print_warning(f"level is negative {level} for {self.src_f}")
        level = max(0, level)

        if self.use_openslide:
            # Keep rgb=False returns rgba. Makes it possible to avoid having black pixels for background. Can remove alpha channel after
            vips_slide = pyvips.Image.new_from_file(self.src_f, level=level, autocrop=True, rgb=False, access='random')[0:3]

        elif self.is_ome:
            vips_slide = self._slide2vips_ome_one_series(level=level, *args, **kwargs)

        else:
            try:
                vips_slide = pyvips.Image.new_from_file(self.src_f, subifd=level-1, access='random')
            except Exception as e:
                if level > 0 and len(self.metadata.slide_dimensions) > 1:
                    # Pyramid image but each level is a page, not a SubIFD
                    vips_slide = pyvips.Image.new_from_file(self.src_f, page=level, access='random')
                else:
                    # Regular images like png or jpeg don't have SubIFD or pages
                    vips_slide = pyvips.Image.new_from_file(self.src_f, access='random')

        if self.metadata.is_rgb and vips_slide.hasalpha() >= 1:
            # Remove alpha channel
            vips_slide = vips_slide.flatten()

        if xywh is not None:
            vips_slide = vips_slide.extract_area(*xywh)

        return vips_slide

    def slide2image(self, level, xywh=None, *args, **kwargs):
        """Convert slide to image

        Parameters
        -----------
        level : int
            Pyramid level.

        xywh : tuple of int, optional
            The region to be sliced from the slide. If None,
            then the entire slide will be converted. Otherwise
            xywh is the (top left x, top left y, width, height) of
            the region to be sliced.

        Returns
        -------
        img : ndarray
            An image of the slide or the region defined by xywh

        """
        if level < 0:
            valtils.print_warning(f"level is negative {level} for {self.src_f}. Should be >= 0")
        level = max(0, level)

        vips_slide = self.slide2vips(level=level, xywh=xywh, *args, **kwargs)
        vips_img = slide_tools.vips2numpy(vips_slide)

        return vips_img

    def _check_rgb(self, vips_img):
        """Determine if image is RGB

        See https://github.com/libvips/libvips/issues/580#issuecomment-272804812
        3 types of RGB
        srgb = 0-255, uint8
        rgb16 =  0-65535, uint16
        scrgb = 0-1, float

        Parameters
        ----------
        vips_img : pyvips.Image
            pyvips.Image of slide.

        Returns
        -------
        is_rgb : bool
            Whether or not the image is RGB.

        """

        is_rgb = vips_img.interpretation in VIPS_RGB_FORMATS

        return is_rgb

    def _get_xml(self, vips_img):
        img_desc = None
        vips_fields = vips_img.get_fields()

        if "openslide.vendor" in vips_fields:
            try:
                img_desc = openslide_desc_2_omexml(vips_img)
            except ImportError:
                # ome-types not installed. Metadata will be read with pyvips instead
                img_desc = None

        elif "image-description" in vips_fields:
            img_desc = vips_img.get("image-description")

        return img_desc

    def _get_channel_names(self, vips_img, *args, **kwargs):
        """Get names of each channel

        Get list of channel names.

        Parameters
        ----------
        vips_img : pyvips.Image
            pyvips.Image of slide.

        Returns
        -------
        channel_names : list
            List of channel naames.

        """

        vips_fields = vips_img.get_fields()
        channel_names = None
        if 'n-pages' in vips_fields and "image-description" in vips_fields:
            n_pages = vips_img.get("n-pages")
            channel_names = []
            for i in range(n_pages):
                page = pyvips.Image.new_from_file(self.src_f, page=i)
                page_fields = page.get_fields()
                if "image-description" not in page_fields:
                    continue

                page_metadata = page.get("image-description")

                with valtils.HiddenPrints():
                    page_soup = xml_tools.parse_html_like(page_metadata)

                cname = page_soup.find("name")

                if cname is not None:
                    if cname.text not in channel_names:
                        channel_names.append(cname.text)

        is_vips_rgb = vips_img.interpretation in VIPS_RGB_FORMATS
        if (channel_names is None or len(channel_names) == 0) and not is_vips_rgb:
            channel_names = get_default_channel_names(vips_img.bands,
                                                      src_f=self.src_f)
        return channel_names

    def _get_slide_dimensions(self, vips_img):
        """Get dimensions of slide at all pyramid levels using openslide.

        Parameters
        ----------
        vips_img : pyvips.Image
            pyvips.Image of slide.

        Returns
        -------
        slide_dims : ndarray
            Dimensions of all images in the pyramid (width, height).

        """

        if self.use_openslide:
            slide_dimensions = self._get_slide_dimensions_openslide(vips_img)

        elif self.is_ome:
            slide_dimensions = self._get_slide_dimensions_ometiff(vips_img)

        else:
            slide_dimensions = self._get_slide_dimensions_vips(vips_img)

        return slide_dimensions

    def _get_slide_dimensions_ometiff_bf(self, *args):
        with valtils.HiddenPrints():
            bf_reader = _bf().BioFormatsSlideReader(self.src_f)

        return np.array(bf_reader.metadata.slide_dimensions)

    def _get_slide_dimensions_ometiff(self, vips_img, *args):

        if "n-subifds" not in vips_img.get_fields():
            # non-pyramid ome.tiff
            slide_dims_wh = self._get_slide_dimensions_vips(vips_img)
            _, unique_dim_idx = np.unique(slide_dims_wh, axis=0, return_index=True)
            slide_dims_wh = np.array([slide_dims_wh[i] for i in sorted(unique_dim_idx)])

            return slide_dims_wh

        n_levels = vips_img.get("n-subifds") + 1
        slide_dims_wh = [None] * n_levels
        for i in range(0, n_levels):
            page = pyvips.Image.new_from_file(self.src_f, n=1, subifd=i-1)
            slide_dims_wh[i] = np.array([page.width, page.height])

        slide_dims_wh = np.array(slide_dims_wh)

        return slide_dims_wh

    def _get_slide_dimensions_openslide(self, vips_img):
        """Get dimensions of slide at all pyramid levels using openslide and autocrop option

        Parameters
        ----------
        vips_img : pyvips.Image
            pyvips.Image of slide

        Returns
        -------
        slide_dims : ndarray
            Dimensions of all images in the pyramid (width, height).

        """

        n_levels = eval(vips_img.get('openslide.level-count'))
        slide_dims = np.array([warp_tools.get_shape(pyvips.Image.new_from_file(self.src_f, level=i, autocrop=True, rgb=True))[0:2][::-1] for i in range(n_levels)])

        return slide_dims

    def _get_slide_dimensions_vips(self, vips_img):
        """Get dimensions of slide at all pyramid levels using vips

        Parameters
        ----------
        vips_img : pyvips.Image
            pyvips.Image of slide

        Returns
        -------
        slide_dims : ndarray
            Dimensions of all images in the pyramid (width, height).

        """

        vips_fields = vips_img.get_fields()
        if 'n-pages' in vips_fields:
            n_pages = vips_img.get("n-pages")
            all_dims = []
            all_channels = []
            for i in range(n_pages):
                try:
                    page = pyvips.Image.new_from_file(self.src_f, page=i)
                except pyvips.error.Error as e:
                    print(f"error at page {i}: {e}")

                w = page.width
                h = page.height
                c = page.bands

                all_dims.append([w, h])
                all_channels.append(c)

            try:
                most_common_channel_count = stats.mode(all_channels, keepdims=True)[0][0]
            except:
                most_common_channel_count = stats.mode(all_channels)[0][0]

            all_dims = np.array(all_dims)
            keep_idx = np.where(all_channels == most_common_channel_count)[0]
            slide_dims = all_dims[keep_idx]

        else:
            slide_dims = [[vips_img.width, vips_img.height]]

        return np.array(slide_dims)

    def _get_pixel_physical_size(self, vips_img):
        """Get resolution of slide

        Parameters
        ----------
        vips_img : pyvips.Image
            pyvips.Image of slide

        Returns
        -------
        res_xyu : tuple
            Physical size per pixel and the unit, e.g. u'\u00B5m'

        Notes
        -----
            If physical unit is micron, it must be u'\u00B5m',
            not mu (u'\u03bcm') or u.

        """

        res_xyu = None
        if self.use_openslide:
            x_res = eval(vips_img.get('openslide.mpp-x'))
            y_res = eval(vips_img.get('openslide.mpp-y'))
            vips_img.get('slide-associated-images')
            phys_unit = MICRON_UNIT
        else:
            x_res = vips_img.get("xres")
            y_res = vips_img.get("yres")
            has_units = "resolution-unit" in vips_img.get_fields()
            if x_res != 0 and y_res != 0 and has_units:
                # in vips, x_res and y_res are px/mm (https://www.libvips.org/API/current/VipsImage.html#VipsImage--xres)
                # Need to convert to um/px
                x_res = (1/x_res)*(10**3)
                y_res = (1/y_res)*(10**3)
                phys_unit = MICRON_UNIT
            else:
                # Default value is 0, so not provided
                x_res = 1
                y_res = 1
                phys_unit = PIXEL_UNIT

        res_xyu = (x_res, y_res, phys_unit)

        return res_xyu


class FlattenedPyramidReader(VipsSlideReader):
    """Read flattened pyramid using pyvips
    Read slide pyramids where each page/plane is a channel in the pyramid.
    An example would be one where the plane dimensions are
    something like
    [(600, 600), (600, 600), (600, 600), (300, 300), (300, 300), (300, 300)]
    for a 3 channel image with  2  pyramid levels. It seems that bioformats
    does not recognize these as pyramid images.

    """

    def __init__(self, src_f, *args, **kwargs):
        super().__init__(src_f, *args, **kwargs)
        # BF Datatype may not match min/max values in the image
        # e.g. datatype is uint32, but min and max are floats
        self.metadata.img_dtype = None
        self.metadata.img_dtype = self._get_dtype()


    def create_metadata(self):
        is_flattended_pyramid, bf_reads_flat, slide_dimensions,\
        levels_start_idx, n_channels = \
            check_flattened_pyramid_tiff(self.src_f)

        assert is_flattended_pyramid and not bf_reads_flat, "Trying to use FlattenedPyramidReader but slide is not a flattened pyramid"

        meta_name = f"{os.path.split(self.src_f)[1]}_Series(0)".strip("_")
        server = VIPS_RDR
        slide_meta = MetaData(meta_name, server)
        slide_meta.slide_dimensions = slide_dimensions
        slide_meta.n_channels = n_channels
        slide_meta.levels_start_idx = levels_start_idx

        vips_img = pyvips.Image.new_from_file(self.src_f)
        slide_meta.is_rgb = self._check_rgb(vips_img)
        slide_meta.n_pages = self._get_page_count(vips_img)

        img_xml = self._get_xml(vips_img)
        can_read_xml = False
        if img_xml is not None:
            try:
               slide_meta = metadata_from_xml(xml=img_xml,
                                              name=slide_meta.name,
                                              server=server,
                                              metadata=slide_meta)
               can_read_xml = True
            except Exception as e:
                slide_meta = self._get_metadata_vips(slide_meta, vips_img)

        else:
            slide_meta = self._get_metadata_vips(slide_meta, vips_img)

        if slide_meta.is_rgb:
            slide_meta.channel_names = None

        if can_read_xml:
            # Verify basic info of read image matches xml
            read_img = self.slide2vips(0)
            slide_meta = check_xml_img_match(img_xml, read_img, slide_meta, series=self.series)

        return slide_meta

    def slide2vips(self, level, xywh=None, *args, **kwargs):
        """Convert slide to pyvips.Image

        Parameters
        -----------
        level : int
            Pyramid level

        xywh : tuple of int, optional
            The region to be sliced from the slide. If None,
            then the entire slide will be converted. Otherwise
            xywh is the (top left x, top left y, width, height) of
            the region to be sliced.

        Returns
        -------
        vips_slide : pyvips.Image
            An  of the slide or the region defined by xywh

        """
        if level < 0:
            valtils.print_warning(f"level is negative {level} for {self.src_f}. Should be >= 0")
        level = max(0, level)

        level_start = self.metadata.levels_start_idx[level]
        vips_slide = None
        level_shape = self.metadata.slide_dimensions[level]
        for i in range(level_start, self.metadata.n_pages):
            page = pyvips.Image.new_from_file(self.src_f, page=i, access='random')
            page_shape = np.array([page.width, page.height])
            if not np.all(page_shape == level_shape):
                continue

            if vips_slide is None:
                vips_slide = page
            else:
                vips_slide = vips_slide.bandjoin(page)

        if xywh is not None:
            vips_slide = vips_slide.extract_area(*xywh)

        if self.metadata.bf_datatype != self.metadata.img_dtype and self.metadata.img_dtype is not None:
            # Min/max/response datatypes in xml don't match values image.
            msg = (f"Bio-formats datatype is {self.metadata.bf_datatype}, "
                   f"but min/max/response values in xml are {self.metadata.img_dtype}. "
                   f"Converting to {self.metadata.img_dtype}"
                   )
            valtils.print_warning(msg)
            vips_dtype = bf2vips_dtype(self.metadata.img_dtype)
            vips_slide = vips_slide.copy(format=vips_dtype)
            self.bf_datatype = self.metadata.img_dtype

        if vips_slide.bands == 1:
            vips_slide = vips_slide.copy(interpretation="b-w")
        elif vips_slide.bands == 3 and vips_slide.format == 'uchar':
            vips_slide = vips_slide.copy(interpretation="srgb")
        else:
            vips_slide = vips_slide.copy(interpretation="multiband")

        return vips_slide

    def slide2image(self, level, xywh=None, *args, **kwargs):
        if level < 0:
            valtils.print_warning(f"level is negative {level} for {self.src_f}. Should be >= 0")
        level = max(0, level)

        vips_slide = self.slide2vips(level=level, xywh=xywh, *args, **kwargs)
        try:
            vips_img = slide_tools.vips2numpy(vips_slide)
        except pyvips.error.Error as e:
            # Big hack for when get the error "tiff2vips: out of order read" even with random access
            out_shape_wh = self.metadata.slide_dimensions[level]
            msg1 = f"pyvips.error.Error: {e} when converting pvips.Image to numpy array"
            msg2 = f"Will try to resize level 0 to have shape {out_shape_wh} and convert"
            valtils.print_warning(msg1)
            valtils.print_warning(msg2, None)

            s = np.mean(out_shape_wh/self.metadata.slide_dimensions[0])
            l0_slide = self.slide2vips(level=0, xywh=xywh, *args, **kwargs)
            resized = l0_slide.resize(s)
            vips_img = slide_tools.vips2numpy(resized)
            if not np.all(vips_img.shape[0:2][::-1] == out_shape_wh):
                vips_img = transform.resize(vips_img, output_shape=out_shape_wh[::-1], preserve_range=True)

        return vips_img

    def _get_channel_names(self, vips_img, *args, **kwargs):
        """Get names of each channel

        Get list of channel names.

        Parameters
        ----------
        vips_img : pyvips.Image
            pyvips.Image of slide.

        Returns
        -------
        channel_names : list
            List of channel naames.

        """

        def cname_from_tag_name(soup):
            "Ex .qptiff"

            cnames = soup.findAll(re.compile("^Name$", re.I))
            if len(cnames) > 0:
                cnames = [c.text for c in cnames]

            return cnames

        def cname_from_tag_channel(soup):
            "Ex. Indica labs HALO"

            cnames = soup.findAll(re.compile("^Channel$", re.I))

            name_tags = ["Name", "name"]
            name_tag = [t for t in name_tags if cnames[0].has_attr(t)]
            if len(name_tag) == 1:
                name_tag = name_tag[0]
                names = [c.get(name_tag) for c in cnames]
            else:
                names = []

            return names

        default_channel_names = get_default_channel_names(vips_img.bands,
                                                          src_f=self.src_f)

        vips_fields = vips_img.get_fields()
        if "image-description" in vips_fields:
            img_desc = vips_img.get("image-description")
            soup = xml_tools.parse_xml_like(img_desc)

            channel_names = cname_from_tag_name(soup)
            if len(channel_names) == 0:
                channel_names = cname_from_tag_channel(soup)

            if len(channel_names) == 0:
                channel_names = default_channel_names

        else:
            channel_names = default_channel_names

        return channel_names

    def _get_page_count(self, vips_img):
        vips_fields = vips_img.get_fields()
        if 'n-pages' in vips_fields:
            n_pages = vips_img.get("n-pages")
        else:
            n_pages = 0

        return n_pages

    def _get_dtype(self):
        """Get Bio-Formats datatype from values in metadata.

        For example, BF metadata may have image datatype as
        uint32, but in the image descriiption, min/max/resppnse,
        are floats. This will determine if the slide should be cast
        to a different dataatype to match values in metadata.

        """
        smallest_level = len(self.metadata.slide_dimensions) - 1
        vips_img = self.slide2vips(smallest_level)
        vips_fields = vips_img.get_fields()
        current_bf_dtype = vips2bf_dtype(vips_img.format)
        bf_type = current_bf_dtype
        if 'n-pages' in vips_fields:
            page = pyvips.Image.new_from_file(self.src_f, page=0)
            page_metadata = page.get("image-description")

            page_soup = xml_tools.parse_html_like(page_metadata)
            # channels = page_soup.findAll("channel") # deprecated
            # response = page_soup.findAll("response") # deprecated
            channels = page_soup.find_all("channel")
            response = page_soup.find_all("response")
            if len(channels) > 0:
                # Indica Labs tiff
                dtypes = [None] * len(channels)
                for i, chnl in enumerate(channels):
                    if chnl.has_attr("max"):
                        max_v = eval(chnl["max"])
                        dtypes[i] = max_v.__class__.__name__

            elif len(response) > 0:
                # PerkinElmer-QPI tiff
                dtypes = [None] * len(response)
                for i, r in enumerate(response):
                    v = eval(r.getText("response"))
                    dtypes[i] = np.array([v]).dtype
                    dtypes[i] = v.__class__.__name__
            else:
                return current_bf_dtype

            unique_dtypes = set(dtypes)
            if len(unique_dtypes) > 1:
                msg = "More than 1 datatype. Will not try to scale values"
                valtils.print_warning(msg)
                img_dtype = None
            else:
                img_dtype = dtypes[0]

            vals_are_floats = re.search("float", img_dtype) is not None
            img_is_int = re.search("int", current_bf_dtype) is not None
            if vals_are_floats and img_is_int:
                max_v = vips_img.max()

                # Float of the same width as the integer type (8-, 16- and 32-bit ints -> float32).
                # Pure numpy, so it works without the Bio-Formats JVM (FormatTools)
                int_np_type = np.dtype(slide_tools.BF_FORMAT_NUMPY_DTYPE[self.metadata.bf_datatype])
                np_type = "float32" if int_np_type.itemsize <= 4 else "float64"

                bf_type = slide_tools.NUMPY_FORMAT_BF_DTYPE[np_type]
            else:
                bf_type = current_bf_dtype
        else:
            bf_type = current_bf_dtype

        return bf_type


class ImageReader(SlideReader):
    """Read image using scikit-image

    """

    def __init__(self, src_f, *args, **kwargs):
        super().__init__(src_f, *args, **kwargs)
        self.metadata = self.create_metadata()

    def create_metadata(self):
        server = IMG_RDR
        meta_name = f"{os.path.split(self.src_f)[1]}_Series(0)".strip("_")
        slide_meta = MetaData(meta_name, server)
        pil_img = Image.open(self.src_f)

        slide_meta.is_rgb = self._check_rgb(pil_img)
        slide_meta.channel_names = self._get_channel_names(pil_img)
        slide_meta.n_channels = self._get_n_channels(pil_img)
        slide_meta.pixel_physical_size_xyu = [1, 1, PIXEL_UNIT]
        slide_meta.slide_dimensions = self._get_slide_dimensions(pil_img)

        f_extension = slide_tools.get_slide_extension(self.src_f)
        if f_extension in BF_READABLE_FORMATS and bioformats_available():
            with valtils.HiddenPrints():
                bf_reader = _bf().BioFormatsSlideReader(self.src_f)

            slide_meta.original_xml = bf_reader.metadata.original_xml
            slide_meta.bf_datatype = bf_reader.metadata.bf_datatype
        pil_img.close()

        return slide_meta

    def slide2vips(self, xywh=None, *args, **kwargs):
        img = self.slide2image(xywh=xywh, *args, **kwargs)
        vips_img = slide_tools.numpy2vips(img)

        return vips_img

    def slide2image(self, xywh=None, *args, **kwargs):
        img = io.imread(self.src_f)

        if xywh is not None:
            xywh = np.array(xywh)
            start_c, start_r = xywh[0:2]
            end_c, end_r = xywh[0:2] + xywh[2:]
            img = img[start_r:end_r, start_c:end_c]

        return img

    def _get_slide_dimensions(self, pil_img, *args, **kwargs):
        """
        """
        img_dims = np.array([[pil_img.width, pil_img.height]])

        return img_dims

    def _get_n_channels(self, pil_img, *args, **kwargs):

        n_channels = len(pil_img.getbands())

        return n_channels

    def _check_rgb(self, pil_img, *args, **kwargs):

        is_rgb = pil_img.mode == 'RGB'

        return is_rgb

    def _get_channel_names(self, pil_img, *args, **kwargs):
        is_rgb = pil_img.mode == 'RGB'
        if is_rgb:
            channel_names = None
        else:
            channel_names = pil_img.getbands()
        return channel_names


import collections as _ss_collections
import concurrent.futures as _ss_futures
import random as _ss_random
import threading as _ss_threading
from requests.adapters import HTTPAdapter as _RequestsHTTPAdapter

_SS_SSL_CONTEXT = None
_SS_SSL_CONTEXT_LOCK = _ss_threading.Lock()


def _ss_ssl_context():
    """One SSL context with the default CA bundle loaded, shared by all SlideScore readers"""
    global _SS_SSL_CONTEXT
    if _SS_SSL_CONTEXT is None:
        with _SS_SSL_CONTEXT_LOCK:
            if _SS_SSL_CONTEXT is None:
                from requests.utils import DEFAULT_CA_BUNDLE_PATH, extract_zipped_paths
                from urllib3.util.ssl_ import create_urllib3_context
                ctx = create_urllib3_context()
                ctx.load_verify_locations(extract_zipped_paths(DEFAULT_CA_BUNDLE_PATH))
                _SS_SSL_CONTEXT = ctx
    return _SS_SSL_CONTEXT


class _SSHTTPAdapter(_RequestsHTTPAdapter):
    """HTTPAdapter that verifies TLS with a CA bundle loaded once per process.

    requests (2.32.3+) gives every new connection the path of its CA bundle, and urllib3
    then parses the whole bundle again for each connection (about 20 ms of CPU each).
    With dozens of tile connections opening at once, OpenSSL 3 lock contention made
    this cost about 10 CPU-seconds per registration. Custom `verify` values (a bundle
    path, or False) and client certificates still go through requests' own handling,
    as does everything on requests versions without `build_connection_pool_key_attributes`.
    """

    def build_connection_pool_key_attributes(self, request, verify, cert=None):
        host_params, pool_kwargs = super().build_connection_pool_key_attributes(request, verify, cert)
        if verify is True and cert is None and host_params.get("scheme") == "https":
            pool_kwargs["ssl_context"] = _ss_ssl_context()
        return host_params, pool_kwargs

    def cert_verify(self, conn, url, verify, cert):
        super().cert_verify(conn, url, verify, cert)
        shared = _SS_SSL_CONTEXT
        if shared is not None and getattr(conn, "conn_kw", {}).get("ssl_context") is shared:
            # The shared context already holds the default bundle
            conn.ca_certs = None
            conn.ca_cert_dir = None


_SS_DEFAULT_MAX_WORKERS = 16
_SS_DEFAULT_MAX_RETRIES = 3
_SS_DEFAULT_RETRY_BACKOFF_S = 0.5
_SS_DEFAULT_TIMEOUT_S = (10, 60)  # (connect, read)
_SS_DEFAULT_TILE_CACHE_MB = 256
_SS_RETRY_STATUS = frozenset([429, 500, 502, 503, 504])
_SS_AUTH_STATUS = frozenset([401, 403])
# Process-wide cap on concurrent tile requests over all readers (VALIS may read several
# slides at once); keeps load on the SlideScore server polite.
_SS_MAX_INFLIGHT = int(os.environ.get("VALIS_SLIDESCORE_MAX_INFLIGHT", 32))
_SS_INFLIGHT = _ss_threading.BoundedSemaphore(max(1, _SS_MAX_INFLIGHT))


class _SlideScoreTileError(Exception):
    """Tile could not be fetched or decoded after all retries"""


class _TileLRUCache(object):
    """Thread-safe LRU of decoded tiles, bounded by total bytes"""

    def __init__(self, max_bytes):
        self.max_bytes = int(max(0, max_bytes))
        self._data = _ss_collections.OrderedDict()
        self._nbytes = 0
        self._lock = _ss_threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key):
        if self.max_bytes <= 0:
            return None
        with self._lock:
            val = self._data.get(key)
            if val is None:
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return val

    def put(self, key, arr):
        nb = arr.nbytes
        if self.max_bytes <= 0 or nb > self.max_bytes:
            return
        with self._lock:
            old = self._data.pop(key, None)
            if old is not None:
                self._nbytes -= old.nbytes
            self._data[key] = arr
            self._nbytes += nb
            while self._nbytes > self.max_bytes and self._data:
                _, ev = self._data.popitem(last=False)
                self._nbytes -= ev.nbytes

    def clear(self):
        with self._lock:
            self._data.clear()
            self._nbytes = 0

    @property
    def nbytes(self):
        return self._nbytes

    def __len__(self):
        return len(self._data)


class SlideScoreSlideReader(SlideReader):
    """Read slides from SlideScore using DeepZoom tile fetching

    Tiles are fetched concurrently over a pooled keep-alive ``requests.Session``,
    retried with exponential backoff on connection errors / 5xx / 429 (and with
    refreshed tile-server auth on 401/403), decoded in the worker threads, and
    written straight into a preallocated output array. Decoded tiles are kept in a
    byte-bounded LRU cache so repeated reads of the same level/region (VALIS reads
    each slide several times during registration) do not hit the network again.
    Tiles that still fail after all retries are left black and a single warning
    with the failure count is printed per read.

    Extra keyword-only parameters (all optional)
    --------------------------------------------
    max_workers : int
        Concurrent tile requests per reader (default 16).
    max_retries : int
        Retries per tile after the first attempt (default 3).
    retry_backoff_s : float
        Base of the exponential backoff between retries (default 0.5 s).
    request_timeout : float or (float, float)
        ``requests`` timeout (default (10, 60)).
    tile_cache_mb : float
        Size of the decoded-tile LRU cache in MB (default 256, 0 disables).
    """

    def __init__(self, src_f, slidescore_client=None, study_id=None, image_id=None,
                 use_tiles=True, temp_dir=None, slidescore_host=None, *args,
                 max_workers=_SS_DEFAULT_MAX_WORKERS, max_retries=_SS_DEFAULT_MAX_RETRIES,
                 retry_backoff_s=_SS_DEFAULT_RETRY_BACKOFF_S, request_timeout=_SS_DEFAULT_TIMEOUT_S,
                 tile_cache_mb=_SS_DEFAULT_TILE_CACHE_MB, **kwargs):
        if not SLIDESCORE_AVAILABLE:
            raise ImportError("SlideScore-python-sdk is not installed")

        # Parse slidescore:// URL if provided
        if isinstance(src_f, str) and src_f.startswith("slidescore://"):
            parts = src_f.replace("slidescore://", "").split("/")
            if len(parts) >= 2:
                study_id = int(parts[0])
                image_id = int(parts[1])

        if slidescore_client is None or study_id is None or image_id is None:
            raise ValueError("slidescore_client, study_id, and image_id must be provided")

        self.slidescore_client = slidescore_client
        self.study_id = study_id
        self.image_id = image_id
        self.use_tiles = use_tiles
        self.temp_dir = temp_dir

        # Store host URL (same as fetch_tiles.py)
        if slidescore_host is None:
            end_point = self.slidescore_client.end_point
            if end_point.endswith("/Api/"):
                self.slidescore_host = end_point[:-5]
            else:
                self.slidescore_host = end_point.replace("/Api/", "").rstrip('/')
        else:
            self.slidescore_host = slidescore_host.rstrip('/')

        self.max_workers = max(1, int(max_workers))
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_s = float(retry_backoff_s)
        self.request_timeout = request_timeout
        self.tile_cache_mb = float(tile_cache_mb)

        # Cache for metadata and auth
        self._img_metadata = None
        self._img_auth = None
        self._init_runtime()

        super().__init__(src_f=src_f, *args, **kwargs)
        self.metadata = self.create_metadata()

    # ------------------------------------------------------------------
    # Runtime state (session, pool, cache) -- not pickled
    # ------------------------------------------------------------------
    _RUNTIME_ATTRS = ("_session", "_executor", "_runtime_lock", "_auth_lock", "_tile_cache")

    def _init_runtime(self):
        self._session = None
        self._executor = None
        self._runtime_lock = _ss_threading.RLock()
        # Held only while refreshing tile-server auth, never while waiting on tiles
        self._auth_lock = _ss_threading.Lock()
        self._tile_cache = _TileLRUCache(self.tile_cache_mb * 1024 ** 2)
        self.n_tile_requests = 0
        self.n_failed_tiles = 0

    def __getstate__(self):
        state = self.__dict__.copy()
        for k in self._RUNTIME_ATTRS:
            state.pop(k, None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Readers pickled before these options existed
        for k, v in (("max_workers", _SS_DEFAULT_MAX_WORKERS), ("max_retries", _SS_DEFAULT_MAX_RETRIES),
                     ("retry_backoff_s", _SS_DEFAULT_RETRY_BACKOFF_S),
                     ("request_timeout", _SS_DEFAULT_TIMEOUT_S), ("tile_cache_mb", _SS_DEFAULT_TILE_CACHE_MB)):
            if not hasattr(self, k):
                setattr(self, k, v)
        self._init_runtime()

    def _get_session(self):
        if self._session is None:
            with self._runtime_lock:
                if self._session is None:
                    session = requests.Session()
                    adapter = _SSHTTPAdapter(pool_connections=4, pool_maxsize=self.max_workers,
                                             max_retries=0, pool_block=False)
                    session.mount("http://", adapter)
                    session.mount("https://", adapter)
                    self._session = session
        return self._session

    def _get_executor(self):
        if self._executor is None:
            with self._runtime_lock:
                if self._executor is None:
                    self._executor = _ss_futures.ThreadPoolExecutor(
                        max_workers=self.max_workers,
                        thread_name_prefix=f"slidescore-{self.image_id}")
        return self._executor

    def close(self):
        """Release the HTTP connection pool, worker threads and tile cache"""
        with self._runtime_lock:
            if self._executor is not None:
                self._executor.shutdown(wait=False)
                self._executor = None
            if self._session is not None:
                self._session.close()
                self._session = None
            self._tile_cache.clear()

    def clear_tile_cache(self):
        self._tile_cache.clear()

    def __del__(self):
        try:
            ex = self.__dict__.get("_executor")
            if ex is not None:
                ex.shutdown(wait=False)
            sess = self.__dict__.get("_session")
            if sess is not None:
                sess.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # SlideScore API
    # ------------------------------------------------------------------
    @staticmethod
    def _dz_level_wh(img_width, img_height, valis_level):
        """Size of VALIS level `valis_level` (DeepZoom level max_level - valis_level).

        DeepZoom's coarsest level is 1x1, never 0 px; a 0-px level made scale
        factors 0 and warped points NaN downstream.
        """
        scale = 2 ** valis_level
        return max(1, img_width // scale), max(1, img_height // scale)

    def _api_get(self, request, data):
        """GET a SlideScore API endpoint, like ``APIClient.perform_request``, but
        with ``request_timeout``. The SDK sets no timeout, so a stalled response
        would block the calling thread (and anyone waiting on it) forever.
        Clients without ``end_point``/``api_token`` go through the SDK as before.
        """
        client = self.slidescore_client
        end_point = getattr(client, "end_point", None)
        api_token = getattr(client, "api_token", None)
        if end_point is None or api_token is None:
            return client.perform_request(request, data, method="GET")
        response = self._get_session().get(
            f"{end_point}{request}", data=data, timeout=self.request_timeout,
            headers={"Accept": "application/json", "Authorization": f"Bearer {api_token}"},
            verify=not getattr(client, "disable_cert_checking", False))
        if response.status_code != 200:
            response.raise_for_status()
        return response

    def _get_image_metadata(self):
        """Fetch image metadata (same as fetch_tiles.py)"""
        if self._img_metadata is None:
            response = self._api_get("GetImageMetadata", {"imageid": self.image_id})
            self._img_metadata = response.json()["metadata"]
        return self._img_metadata

    def _get_image_auth(self, stale=None):
        """Get tile server auth (same as fetch_tiles.py).

        Pass the auth that was rejected as `stale` to refresh it. Threads that
        were rejected with the same auth refresh it only once.
        """
        auth = self._img_auth
        if auth is not None and (stale is None or auth is not stale):
            return auth
        with self._auth_lock:
            auth = self._img_auth
            if auth is None or (stale is not None and auth is stale):
                response = self._api_get("GetTileServer", {"imageid": self.image_id})
                self._img_auth = auth = response.json()
        return auth

    def _fetch_tile(self, level, col, row):
        """Fetch the JPEG bytes of a single DeepZoom tile.

        Uses the pooled session and retries with exponential backoff on
        connection errors, timeouts, 429 and 5xx. On 401/403 the tile-server
        auth is refreshed once. Raises on final failure.
        """
        session = self._get_session()
        refreshed = False
        attempt = 0
        while True:
            img_auth = self._get_image_auth()
            url = f'{self.slidescore_host}/i/{self.image_id}/{img_auth["urlPart"]}/i_files/{level}/{col}_{row}.jpeg'
            retryable = False
            try:
                self.n_tile_requests += 1
                with _SS_INFLIGHT:
                    response = session.get(url, cookies={"t": img_auth["cookiePart"]},
                                           timeout=self.request_timeout)
                status = response.status_code
                if status < 400:
                    return response.content
                if status in _SS_AUTH_STATUS and not refreshed:
                    refreshed = True
                    self._get_image_auth(stale=img_auth)
                    continue
                retryable = status in _SS_RETRY_STATUS
                response.raise_for_status()
            except (requests.ConnectionError, requests.Timeout,
                    requests.exceptions.ChunkedEncodingError) as e:
                retryable = True
                err = e
            except requests.HTTPError as e:
                err = e
            if not retryable or attempt >= self.max_retries:
                raise err
            delay = self.retry_backoff_s * (2 ** attempt)
            time.sleep(delay * (0.5 + _ss_random.random()))
            attempt += 1

    def _get_tile(self, level, col, row):
        """Decoded BGR tile from cache or server. Raises _SlideScoreTileError on failure."""
        key = (level, col, row)
        tile = self._tile_cache.get(key)
        if tile is not None:
            return tile
        try:
            tile_bytes = self._fetch_tile(level, col, row)
        except Exception as e:
            raise _SlideScoreTileError(f"Error fetching tile ({col}, {row}) at level {level}: {e}")
        tile = cv2.imdecode(np.frombuffer(tile_bytes, dtype=np.uint8), flags=1)
        if tile is None:
            raise _SlideScoreTileError(f"Failed to decode tile ({col}, {row}) at level {level}")
        tile.flags.writeable = False  # shared via the cache
        self._tile_cache.put(key, tile)
        return tile

    def _read_region_bgr(self, level, x0, y0, x1, y1, tile_size):
        """Assemble [y0:y1, x0:x1] of a SlideScore (DeepZoom) level as a BGR array.

        The region must already be clipped to the level bounds. Tiles are fetched
        concurrently and each worker writes its tile's intersection straight into
        the preallocated output. Failed tiles stay black.
        """
        out = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint8)
        if x1 <= x0 or y1 <= y0:
            return out
        col0, col1 = x0 // tile_size, math.ceil(x1 / tile_size)
        row0, row1 = y0 // tile_size, math.ceil(y1 / tile_size)

        def _place(col, row):
            tile = self._get_tile(level, col, row)
            tx0, ty0 = col * tile_size, row * tile_size
            # Tile pixels outside its tile_size x tile_size grid cell are ignored
            th, tw = min(tile.shape[0], tile_size), min(tile.shape[1], tile_size)
            ix0, iy0 = max(x0, tx0), max(y0, ty0)
            ix1, iy1 = min(x1, tx0 + tw), min(y1, ty0 + th)
            if ix1 > ix0 and iy1 > iy0:
                out[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = tile[iy0 - ty0:iy1 - ty0, ix0 - tx0:ix1 - tx0]

        coords = [(c, r) for r in range(row0, row1) for c in range(col0, col1)]
        errors = []
        if len(coords) == 1 or self.max_workers == 1:
            for c, r in coords:
                try:
                    _place(c, r)
                except _SlideScoreTileError as e:
                    errors.append(e)
        else:
            ex = self._get_executor()
            futures = [ex.submit(_place, c, r) for c, r in coords]
            for f in futures:
                try:
                    f.result()
                except _SlideScoreTileError as e:
                    errors.append(e)

        if errors:
            self.n_failed_tiles += len(errors)
            valtils.print_warning(
                f"SlideScore image {self.image_id}: {len(errors)} of {len(coords)} tiles at level "
                f"{level} could not be fetched after {self.max_retries} retries and were filled "
                f"with black. First error: {errors[0]}")
        return out

    def fetch_tiles(self, level, tile_col_start, tile_col_end, tile_row_start, tile_row_end):
        """Fetch tiles in a grid (kept for backwards compatibility).

        Returns a list of ``(tile_row, tile_heights)`` like the original
        implementation. Tiles are fetched concurrently and cached.
        """
        img_meta = self._get_image_metadata()
        tile_size = img_meta.get("osdTileSize", 256)
        coords = [(c, r) for r in range(tile_row_start, tile_row_end)
                  for c in range(tile_col_start, tile_col_end)]

        def _one(c, r):
            try:
                return self._get_tile(level, c, r)
            except _SlideScoreTileError as e:
                valtils.print_warning(str(e))
                return np.zeros((tile_size, tile_size, 3), dtype=np.uint8)

        if len(coords) > 1 and self.max_workers > 1:
            imgs = list(self._get_executor().map(lambda cr: _one(*cr), coords))
        else:
            imgs = [_one(c, r) for c, r in coords]

        n_cols = tile_col_end - tile_col_start
        tiles = []
        for i in range(tile_row_end - tile_row_start):
            tile_row = imgs[i * n_cols:(i + 1) * n_cols]
            tiles.append((tile_row, [t.shape[0] for t in tile_row]))
        return tiles

    def stitch_tiles(self, tiles):
        """Stitch tiles together (exact same as fetch_tiles.py lines 81-94)"""
        stitched_rows = []

        for tile_row, tile_heights in tiles:
            if tile_row:
                if tile_heights:
                    max_height = max(tile_heights)
                    resized_row = []
                    for tile in tile_row:
                        if tile.shape[0] != max_height:
                            tile = cv2.resize(tile, (tile.shape[1], max_height), interpolation=cv2.INTER_LINEAR)
                        resized_row.append(tile)
                    stitched_rows.append(np.hstack(resized_row))
                else:
                    stitched_rows.append(np.hstack(tile_row))

        if not stitched_rows:
            raise ValueError("No tiles to stitch")

        return np.vstack(stitched_rows)

    def create_metadata(self):
        """Create metadata from SlideScore image metadata"""
        server = "slidescore"
        meta_name = f"SlideScore_Study{self.study_id}_Image{self.image_id}"
        
        slide_meta = MetaData(meta_name, server)
        
        # Get image metadata
        img_meta = self._get_image_metadata()
        
        # Extract dimensions
        img_width = img_meta.get("level0Width", 0)
        img_height = img_meta.get("level0Height", 0)
        tile_size = img_meta.get("osdTileSize", 256)
        
        if img_width == 0 or img_height == 0:
            # If metadata doesn't have dimensions, try downloading and reading
            if self.use_tiles:
                # Try to get a tile to determine if RGB
                # Use a high level (zoomed out) to get a sample tile
                try:
                    # Try level 10 as a reasonable zoomed-out level
                    tile_bytes = self._fetch_tile(level=10, col=0, row=0)
                    jpeg_as_np = np.frombuffer(tile_bytes, dtype=np.uint8)
                    img = cv2.imdecode(jpeg_as_np, flags=1)
                    if img is not None:
                        # Estimate full dimensions (this is approximate)
                        tile_h, tile_w = img.shape[:2]
                        # Rough estimate: assume we got a tile from a reasonable level
                        # This is just to get channel info, not exact dimensions
                        slide_meta.is_rgb = len(img.shape) == 3 and img.shape[2] == 3
                        slide_meta.n_channels = img.shape[2] if len(img.shape) == 3 else 1
                        # Set default dimensions if not available
                        img_width = img_width if img_width > 0 else 10000
                        img_height = img_height if img_height > 0 else 10000
                except Exception as e:
                    valtils.print_warning(f"Could not fetch tile to determine dimensions: {e}")
                    # Defaults
                    img_width = 10000
                    img_height = 10000
                    slide_meta.is_rgb = True
                    slide_meta.n_channels = 3
            else:
                # Download and read with PIL
                slide_path = self._download_slide()
                pil_img = Image.open(slide_path)
                img_width, img_height = pil_img.size
                slide_meta.is_rgb = self._check_rgb(pil_img)
                slide_meta.n_channels = self._get_n_channels(pil_img)
                pil_img.close()
        else:
            # Assume RGB if dimensions are available but channel info is not
            slide_meta.is_rgb = True
            slide_meta.n_channels = 3
        
        # Calculate pyramid levels
        # SlideScore uses: level 0 = lowest res, max_level = highest res
        # VALIS uses: level 0 = highest res, higher levels = lower res
        # So we need to map VALIS levels to SlideScore levels
        max_level = math.ceil(math.log2(max(img_width, img_height))) if img_width > 0 and img_height > 0 else 10
        num_levels = max_level + 1
        
        # Create slide dimensions for each level
        # VALIS level 0 = highest res = SlideScore level max_level
        slide_dimensions = []
        for valis_level in range(num_levels):
            slide_dimensions.append(list(self._dz_level_wh(img_width, img_height, valis_level)))
        
        slide_meta.slide_dimensions = np.array(slide_dimensions)
        slide_meta.pixel_physical_size_xyu = [1, 1, PIXEL_UNIT]  # Default, can be updated if available
        slide_meta.channel_names = None if slide_meta.is_rgb else [f"Channel_{i}" for i in range(slide_meta.n_channels)]
        
        return slide_meta
    
    def slide2image(self, level=0, xywh=None, *args, **kwargs):
        """Convert slide to numpy image array
        
        Parameters
        ----------
        level : int
            Pyramid level (0 is highest resolution)
        
        xywh : tuple, optional
            Region to extract (x, y, width, height)
        
        Returns
        -------
        img : ndarray
            Image array
        """
        if self.use_tiles:
            return self._slide2image_from_tiles(level, xywh)
        else:
            return self._slide2image_from_file(level, xywh)
    
    def _slide2image_from_file(self, level, xywh):
        """Read image from downloaded file"""
        slide_path = self._download_slide()
        
        # Use VipsSlideReader or ImageReader to read the downloaded file
        try:
            # Try using VipsSlideReader first
            vips_reader = VipsSlideReader(slide_path)
            img = vips_reader.slide2image(level=level, xywh=xywh)
        except Exception:
            # Fall back to ImageReader
            img_reader = ImageReader(slide_path)
            img = img_reader.slide2image(xywh=xywh)
        
        return img
    
    def _slide2image_from_tiles(self, level, xywh):
        """Read image by fetching tiles from SlideScore image server"""
        img_meta = self._get_image_metadata()

        img_width = img_meta.get("level0Width", 0)
        img_height = img_meta.get("level0Height", 0)
        tile_size = img_meta.get("osdTileSize", 256)

        if img_width == 0 or img_height == 0:
            raise ValueError("Image dimensions not available in metadata")

        # SlideScore level system: level 0 = lowest res, max_level = highest res
        # VALIS level system: level 0 = highest res, higher levels = lower res
        max_level = math.ceil(math.log2(max(img_width, img_height)))
        valis_level = min(level, max_level)

        # Map VALIS level to SlideScore level
        # VALIS level 0 (highest res) -> SlideScore level max_level (highest res)
        # VALIS level N (lower res) -> SlideScore level (max_level - N)
        slidescore_level = max_level - valis_level
        slidescore_level = max(0, min(slidescore_level, max_level))

        # Calculate dimensions at this VALIS level
        level_width, level_height = self._dz_level_wh(img_width, img_height, valis_level)

        # Determine region to fetch (coordinates at VALIS level)
        if xywh is None:
            x, y, w, h = 0, 0, level_width, level_height
        else:
            x, y, w, h = [int(v) for v in xywh]
            w = max(0, min(w, level_width - x))
            h = max(0, min(h, level_height - y))
        if w <= 0 or h <= 0:
            return np.zeros((0, 0, 3), dtype=np.uint8)

        # Coordinates x/y/w/h are already in the requested VALIS level space,
        # which is exactly SlideScore's tile-indexing space at `slidescore_level`.
        level_width_at_slidescore, level_height_at_slidescore = level_width, level_height

        # Intersect with valid level bounds; outside region stays black.
        clip_x0 = max(0, min(x, level_width_at_slidescore))
        clip_y0 = max(0, min(y, level_height_at_slidescore))
        clip_x1 = max(0, min(x + w, level_width_at_slidescore))
        clip_y1 = max(0, min(y + h, level_height_at_slidescore))

        if clip_x0 == x and clip_y0 == y and clip_x1 - clip_x0 == w and clip_y1 - clip_y0 == h:
            # Whole request inside the level (always the case for full reads)
            img = self._read_region_bgr(slidescore_level, clip_x0, clip_y0, clip_x1, clip_y1, tile_size)
        else:
            img = np.zeros((h, w, 3), dtype=np.uint8)
            if clip_x1 > clip_x0 and clip_y1 > clip_y0:
                patch = self._read_region_bgr(slidescore_level, clip_x0, clip_y0, clip_x1, clip_y1, tile_size)
                dx, dy = clip_x0 - x, clip_y0 - y
                img[dy:dy + patch.shape[0], dx:dx + patch.shape[1]] = patch

        # Convert BGR to RGB (in place, the array is ours)
        cv2.cvtColor(img, cv2.COLOR_BGR2RGB, dst=img)
        return img

    def slide2vips(self, level=0, xywh=None, *args, **kwargs):
        """Convert slide to pyvips.Image
        
        Parameters
        ----------
        level : int
            Pyramid level
        
        xywh : tuple, optional
            Region to extract (x, y, width, height)
        
        Returns
        -------
        vips_img : pyvips.Image
            Vips image
        """
        img = self.slide2image(level=level, xywh=xywh, *args, **kwargs)
        vips_img = slide_tools.numpy2vips(img)
        return vips_img
    
    def _check_rgb(self, pil_img=None, *args, **kwargs):
        """Check if image is RGB"""
        if pil_img is not None:
            return pil_img.mode == 'RGB'
        # Use metadata if available
        if self.metadata is not None:
            return self.metadata.is_rgb
        return True  # Default assumption
    
    def _get_n_channels(self, pil_img=None, *args, **kwargs):
        """Get number of channels"""
        if pil_img is not None:
            return len(pil_img.getbands())
        if self.metadata is not None:
            return self.metadata.n_channels
        return 3  # Default
    
    def _get_channel_names(self, pil_img=None, *args, **kwargs):
        """Get channel names"""
        if self.metadata is not None:
            return self.metadata.channel_names
        return None


def get_slide_reader(src_f, series=None):
    """Get appropriate SlideReader

    If a slide can be read by openslide and bioformats, VipsSlideReader will be used
    because it can be opened as a pyvips.Image.

    Parameters
    ----------
    src_f : str
        Path to slide

    series : int, optional
        The series to be read. If `series` is None, the the `series`
        will be set to the series associated with the largest image.
        In cases where there is only 1 image in the file, `series`
        will be 0.

    Returns
    -------
    reader: SlideReader
        SlideReader class that can read the slide and and convert them to
        images or pyvips.Images at the specified level and series. They
        also contain a `MetaData` object that contains information about
        the slide, like dimensions at each level, physical units, etc...

    Notes
    -----
    pyvips will be used to open ome-tiff images when `series` is 0

    """


    src_f = str(src_f)
    
    # Check for SlideScore URL scheme
    # Note: SlideScoreSlideReader requires slidescore_client, study_id, and image_id
    # which cannot be auto-detected. These readers must be provided explicitly
    # in reader_dict when using VALIS registration.
    if isinstance(src_f, str) and src_f.startswith("slidescore://"):
        if SLIDESCORE_AVAILABLE:
            msg = (f"SlideScore URL detected: {src_f}. "
                   f"SlideScoreSlideReader requires slidescore_client, study_id, and image_id. "
                   f"Please provide the reader instance in reader_dict instead of relying on auto-detection.")
            valtils.print_warning(msg)
            return None
        else:
            msg = f"SlideScore URL detected but SlideScore-python-sdk is not installed: {src_f}"
            valtils.print_warning(msg)
            return None
    
    f_extension = slide_tools.get_slide_extension(src_f)
    if f_extension is None:
        msg = f"Unable to find reader to open {os.path.split(src_f)[-1]}"
        valtils.print_warning(msg)
        return None

    is_ome_tiff = check_is_ome(src_f)
    is_tiff = re.search(".tif*", f_extension) is not None and not is_ome_tiff
    is_czi = f_extension == ".czi"

    is_flattened_tiff = False
    bf_reads_flat = False
    if is_tiff:
        is_flattened_tiff, _ = check_flattened_pyramid_tiff(src_f, check_with_bf=False)[0:2]

    one_series = True
    if is_ome_tiff:
        ome_obj = get_ome_info(src_f)
        one_series = len(ome_obj.images) <= 1

    can_use_vips = check_to_use_vips(src_f)
    can_use_openslide = check_to_use_openslide(src_f) # Checks openslide is installed

    # Give preference to vips/openslide since it will be fastest
    if (can_use_vips or can_use_openslide) and one_series and series in [0, None] and not is_flattened_tiff:
        return VipsSlideReader

    # Bio-Formats and CZI readers: source checkout only (bioformats_io.py, not in the wheel)
    has_bf = bioformats_available()
    has_bf_module = _bf_module_present()

    if is_czi and has_bf_module:
        is_m1_mac = valtils.check_m1_mac()
        try:
            use_czi_rdr = is_m1_mac and _bf().check_czi_jpegxr(src_f)
        except ImportError:
            use_czi_rdr = False  # aicspylibczi not installed
        if use_czi_rdr:
            msg = "Will likely be errors using Bioformats to read a JPEGXR compressed CZI on this Apple M1 machine. Will use CziJpgxrReader instead."
            return _bf().CziJpgxrReader

    # Check to see if Bio-formats will work
    if has_bf:
        init_jvm()
        can_read_meta_bf, can_read_img_bf = _bf().check_to_use_bioformats(src_f, series=series)
    else:
        can_read_meta_bf, can_read_img_bf = False, False
    can_use_bf = can_read_meta_bf and can_read_img_bf
    if is_flattened_tiff:
        if has_bf:
            _, bf_reads_flat = check_flattened_pyramid_tiff(src_f, check_with_bf=True)[0:2]
        # Give preference to BioFormatsSlideReader since it will be faster
        if bf_reads_flat and can_read_img_bf:
            return _bf().BioFormatsSlideReader
        else:
            return FlattenedPyramidReader

    if is_czi:
        if can_read_img_bf:
            # Bio-formats should be able to read CZI
            return _bf().BioFormatsSlideReader
        else:
            # Bio-formats unable to read CZI. Check if it is due to jpgxr compression
            try:
                czi = _bf()._czi_file(src_f)
            except ImportError as e:
                msg = (f"Reading {os.path.split(src_f)[-1]} requires Bio-Formats or aicspylibczi. "
                       f"{_BF_NOT_INCLUDED}")
                raise ImportError(msg) from e
            comp_tree = czi.meta.findall(".//OriginalCompressionMethod")
            if len(comp_tree) > 0:
                is_czi_jpgxr = comp_tree[0].text.lower() == "jpgxr"
            else:
                is_czi_jpgxr = False

            if is_czi_jpgxr:
                return _bf().CziJpgxrReader
            else:
                msg = f"Unable to find reader to open {os.path.split(src_f)[-1]}"
                valtils.print_warning(msg)

                return None

    if can_use_bf:
        return _bf().BioFormatsSlideReader

    # Try using scikit-image. Not ideal if image is large
    try:
        ImageReader(src_f)
        return ImageReader
    except:
        pass

    if not has_bf and BF_READABLE_FORMATS is not None and f_extension in BF_READABLE_FORMATS:
        msg = (f"Unable to find reader to open {os.path.split(src_f)[-1]}. "
               f"It may be readable with Bio-Formats. {_BF_NOT_INCLUDED}")
        raise ImportError(msg)

    msg = f"Unable to find reader to open {os.path.split(src_f)[-1]}"
    valtils.print_warning(msg)

    return None


# Write slides to ome.tiff #

def remove_control_chars(s):
    """Remove control characters

    Control characters shouldn't be in some strings, like channel names.
    This will remove them

    Parameters
    ----------
    s : str
        String to check

    Returns
    -------
    control_char_removed : str
        `s` with control characters removed.

    """

    control_chars = ''.join(map(chr, itertools.chain(range(0x00,0x20), range(0x7f,0xa0))))
    control_char_re = re.compile('[%s]' % re.escape(control_chars))
    control_char_removed = control_char_re.sub('', s)

    return control_char_removed


def get_shape_xyzct(shape_wh, n_channels, nt=1, nz=1):
    """Get image shape in XYZCT format

    Parameters
    ----------
    shape_wh : tuple of int
        Width and heigth of image

    n_channels : int
        Number of channels in the image

    Returns
    -------
    xyzct : tuple of int
        XYZCT shape of the image

    """

    xyzct = (*shape_wh, nz, n_channels, nt)
    return xyzct


def create_channel(channel_id, name=None, color=None, samples_per_pixel=1):
    """Create an ome-xml channel

    Parameters
    ----------
    channel_id : int
        Channel number

    name : str, optinal
        Channel name

    color : tuple of int
        Channel color

    Returns
    -------
    new_channel : ome_types.model.channel.Channel
        Channel object

    """
    ome_types = _import_optional("ome_types", "ometiff")

    if name is not None:
        unicode_name = unicodedata.normalize('NFKD', name).encode('ASCII', 'ignore')
        decoded_name = unicode_name.decode('unicode_escape')
        decoded_name = remove_control_chars(decoded_name)

    else:
        decoded_name = None

    new_channel = ome_types.model.Channel(id=f"Channel:{channel_id}")
    new_channel.samples_per_pixel = samples_per_pixel
    if name is not None:
        new_channel.name = decoded_name
    if color is not None:

        if len(color) == 3:
            new_channel.color = tuple([*color, 1])
        elif len(color) == 4:
            if color[3] == 0:
                # color has alpha, won't be shown because it's 0
                color = tuple([*color[:3], 1])
        new_channel.color = tuple(color)

    return new_channel


def get_colormap(channel_names, is_rgb, series=0, original_xml=None):

    if is_rgb:
        colormap = {None: (255, 255, 255)}

    else:
        nc = len(channel_names)
        channel_colors = slide_tools.get_matplotlib_channel_colors(nc)
        default_colormap = {channel_names[i]: channel_colors[i] for i in range(nc)}

        if original_xml is not None:
            try:
                # Try to get original colors
                og_ome = get_ome_obj(original_xml)

                ome_img = og_ome.images[series]
                colormap = {c.name: c.color.as_rgb_tuple() for c in ome_img.pixels.channels}
                all_rgb = set(list(colormap.values()))
                nc = len(ome_img.pixels.channels)
                if len(all_rgb) < nc:
                    # Channels do not have unique colors
                    colormap = default_colormap
            except Exception as e:
                print(e)
                # Can't get original colors
                colormap = default_colormap
        else:
            colormap = default_colormap

    return colormap


def check_colormap(colormap, channel_names):
    """Make sure colormap is valid
    If colormap is a dictionary, make sure all `channel_names` are in keys of colormap.
    If colormap is a list, create a dictionary colormap

    Returns
    -------
    updated_colormap : dict
        Colormap dictionary or None if colormap was invalid
    """

    msg = None
    updated_colormap = colormap
    if channel_names is None or len(channel_names) == 0:
        return None

    if isinstance(colormap, str) and colormap == CMAP_AUTO:
        updated_colormap = get_colormap(channel_names, is_rgb=False)

    elif isinstance(colormap, list) or isinstance(colormap, np.ndarray) or isinstance(colormap, tuple):
        if np.array(colormap).ndim == 1 and len(channel_names) == 1:
            # colormap is an array for a single channel
            updated_colormap = np.array([updated_colormap])
        if len(updated_colormap) < len(channel_names):
            msg = f"Not enough colors in colormap. Only {len(updated_colormap)} colors provided, but there are {len(channel_names)} channels"
            updated_colormap = {channel_names[i]: updated_colormap[i] for i in range(len(channel_names))}

    elif isinstance(colormap, dict):

        missing_channels = set(channel_names) - set(colormap.keys())

        if len(missing_channels) != 0:
            msg = f"Missing colors in colormap for the following channels: {missing_channels}"

    elif colormap is not None:
        msg = (f"Colormap must be {CMAP_AUTO}, "
               f"a list of colors with the same length as `channel_names`, ",
               f"a dictionary (key=channel name, value=rgb color), ",
               f"or `None`")

    if msg is not None:
        msg += ". Will not try to add channel colors"
        updated_colormap = None
        valtils.print_warning(msg)

    return updated_colormap


def get_default_channel_names(nc, src_f=None):

    if src_f is not None and nc == 1:
        default_channel_names = [valtils.get_name(src_f)]
    else:
        default_channel_names = [f"C{i+1}" for i in range(nc)]

    return default_channel_names


def check_channel_names(channel_names, is_rgb, nc, src_f=None):

    if is_rgb:
        return None

    default_channel_names = get_default_channel_names(nc, src_f=src_f)

    if channel_names is None:
        channel_names = []

    if len(channel_names) == 0 and nc > 0:
        updated_channel_names = default_channel_names
    else:
        updated_channel_names = [channel_names[i] if
                                 (channel_names[i] is not None and channel_names[i] != "None")
                                 else default_channel_names[i] for i in range(nc)]

    renamed_channels = set(updated_channel_names) - set(channel_names)
    if len(renamed_channels) > 0:
        msg = f"some non-RGB channel names were `None` or not provided. Channels that got renamed are: {sorted(list(renamed_channels))}"
        print(msg)

    return updated_channel_names


def create_ome_xml(shape_xyzct, bf_dtype, is_rgb, pixel_physical_size_xyu=None, channel_names=None, colormap=CMAP_AUTO):
    """Create new ome-xmml object

    Parameters
    -------
    shape_xyzct : tuple of int
        XYZCT shape of image

    bf_dtype : str
        String format of Bioformats datatype

    is_rgb : bool
        Whether or not the image is RGB

    pixel_physical_size_xyu : tuple, optional
        Physical size per pixel and the unit.

    channel_names : list, optional
        List of channel names.

    colormap : dict, str, optional
        Dictionary of channel colors, where the key is the channel name, and the value the color as rgb255.
        If "auto" (default), the channel colors from `current_ome_xml_str` will be used, if available.
        If `None`, channel colors will not be assigned.

    Returns
    -------
    new_ome : ome_types.model.OME
        ome_types.model.OME object containing ome-xml metadata

    """
    ome_types = _import_optional("ome_types", "ometiff")

    # Minimal ome-xml
    x, y, z, c, t = shape_xyzct
    new_ome = ome_types.OME()
    new_img = ome_types.model.Image(
        id="Image:0",
        pixels=ome_types.model.Pixels(
            id="Pixels:0",
            size_x=x,
            size_y=y,
            size_z=z,
            size_c=c,
            size_t=t,
            type=bf_dtype,
            dimension_order='XYZCT',
            metadata_only=True
        )
    )

    if pixel_physical_size_xyu is not None:
        phys_x, phys_y, phys_u = pixel_physical_size_xyu
        new_img.pixels.physical_size_x = phys_x
        new_img.pixels.physical_size_x_unit = phys_u
        new_img.pixels.physical_size_y = phys_y
        new_img.pixels.physical_size_y_unit = phys_u

    if is_rgb:
        rgb_channel = ome_types.model.Channel(id='Channel:0:0', samples_per_pixel=3)
        new_img.pixels.channels = [rgb_channel]

    else:
        updated_channel_names = check_channel_names(channel_names, is_rgb, nc=c)
        if isinstance(colormap, str) and colormap == CMAP_AUTO:
            colormap = get_colormap(updated_channel_names, is_rgb)

        if colormap is not None:
            colormap = check_colormap(colormap, updated_channel_names)
            try:
                if isinstance(colormap, dict):
                    channels = [create_channel(i, name=updated_channel_names[i], color=colormap[updated_channel_names[i]]) for i in range(c)]
                elif isinstance(colormap, np.ndarray) or isinstance(colormap, list) or isinstance(colormap, tuple):
                    channels = [create_channel(i, name=updated_channel_names[i], color=colormap[i]) for i in range(c)]
            except KeyError as e:
                msg = f"Mismatch between channel names and keys in colormap. Cannot find channel name {e} in colormap"
                if colormap is not None:
                    msg += f", which has keys: {list(colormap.keys())}"
                msg += ". Saving without colormap. To avoid this error, please provide valid colormap, or set colormap=None."
                valtils.print_warning(msg)
                channels = [create_channel(i, name=updated_channel_names[i]) for i in range(c)]
                #Mismatch between channel names and keys in colormap
        else:
            channels = [create_channel(i, name=updated_channel_names[i]) for i in range(c)]

        new_img.pixels.channels = channels

    new_ome = ome_types.model.OME()
    new_ome.images.append(new_img)

    return new_ome


def get_tile_wh(reader, level, out_shape_wh, default_wh=512):
    """Get tile width and height to write image
    If predefined optimal tile wh is too large, will try to
    find the size that minimizes the overhangs
    """

    if reader.metadata is None:
        tile_wh = default_wh
    else:
        slide_meta = reader.metadata
        if slide_meta.optimal_tile_wh is None:
            tile_wh = default_wh
        else:
            tile_wh = slide_meta.optimal_tile_wh

    if level != 0:
        down_sampling = np.mean(slide_meta.slide_dimensions[level]/slide_meta.slide_dimensions[0])
        tile_wh = int(np.round(tile_wh*down_sampling))
        tile_wh = tile_wh - (tile_wh % 16)  # Tile shape must be multiple of 16
        if tile_wh < 16:
            tile_wh = 16

    if np.any(np.array(out_shape_wh[0:2]) < tile_wh):
        # Tile is too big for the image. Get niggest tile size that fit in image
        if tile_wh < default_wh:
            min_wh = 16
        else:
            min_wh = default_wh

        max_tile_exp = np.floor(np.log2(np.min(out_shape_wh)))
        if max_tile_exp <= np.log2(min_wh):
            min_wh = 16

        possible_wh = 2**np.arange(np.log2(min_wh), max_tile_exp+1)
        overhangs = np.array([np.max(np.ceil(out_shape_wh/wh)*wh - out_shape_wh) for wh in possible_wh])
        min_overhang = np.min(overhangs)
        tile_wh = int(np.max(possible_wh[overhangs == min_overhang]))

    return tile_wh


def update_xml_for_new_img(img, reader, level=0, channel_names=None, colormap=CMAP_AUTO, pixel_physical_size_xyu=None):
    """Update dimensions ome-xml metadata

    Used to create a new ome-xmlthat reflects changes in an image, such as its shape

    If `current_ome_xml_str` is invalid or None, a new ome-xml will be created

    Parameters
    -------
    img : ndarry or pyvips.Image
        Image for which xml will be generated. Used to determine shape and datatype.

    reader : SlideReader
        SlideReader used to open `img`. Will use this to extract other metadata, including
        the original xml.

    channel_names : list, optional
        List of channel names.

    colormap : dict, optional
        Dictionary of channel colors, where the key is the channel name, and the value the color as rgb255.
        If "auto" (the default), the channel colors from `current_ome_xml_str` will be used, if available.
        If None, and there are no channel colors in the `current_ome_xml_str`, then no colors will be added

    Returns
    -------
    new_ome : ome_types.model.OME
        ome_types.model.OME object containing ome-xml metadata

    """

    slide_meta = reader.metadata
    img_h, img_w, _ = warp_tools.get_shape(img)

    nc = slide_meta.n_channels
    new_xyzct = get_shape_xyzct((img_w, img_h), nc, nt=slide_meta.n_t, nz=slide_meta.n_z)
    current_ome_xml_str = slide_meta.original_xml
    is_rgb = slide_meta.is_rgb
    series = slide_meta.series

    if isinstance(img, pyvips.Image):
        bf_dtype = vips2bf_dtype(img.format)
    else:
        bf_dtype = slide_tools.NUMPY_FORMAT_BF_DTYPE[str(img.dtype)]

    if channel_names is None:
        channel_names = slide_meta.channel_names
    updated_channel_names = check_channel_names(channel_names, is_rgb, nc=nc)

    if pixel_physical_size_xyu is None:
        if slide_meta.pixel_physical_size_xyu[2] == PIXEL_UNIT:
            pixel_physical_size_xyu = None
        else:
            pixel_physical_size_xyu = reader.scale_physical_size(level)

    if not is_rgb:
        if isinstance(colormap, str) and colormap == CMAP_AUTO:
            colormap = get_colormap(updated_channel_names, is_rgb=is_rgb, series=series, original_xml=current_ome_xml_str)

        colormap = check_colormap(colormap, channel_names=updated_channel_names)

    og_valid_xml = True
    og_ome = None
    if current_ome_xml_str is not None:
        try:
            elementTree.fromstring(current_ome_xml_str)
            og_ome = get_ome_obj(current_ome_xml_str)
        except elementTree.ParseError as e:
            traceback_msg = traceback.format_exc()
            msg = "xml in original file is invalid or missing. Will create one"
            valtils.print_warning(msg, traceback_msg=traceback_msg)
            og_valid_xml = False

    else:
        og_valid_xml = False

    temp_new_ome = create_ome_xml(shape_xyzct=new_xyzct, bf_dtype=bf_dtype, is_rgb=is_rgb,
                                  pixel_physical_size_xyu=pixel_physical_size_xyu,
                                  channel_names=updated_channel_names, colormap=colormap)

    if og_valid_xml and og_ome is not None:
        new_ome = og_ome.copy()
        new_ome.images = temp_new_ome.images
    else:
        new_ome = temp_new_ome

    return new_ome


@valtils.deprecated_args(perceputally_uniform_channel_colors="colormap")
def warp_and_save_slide(src_f, dst_f, transformation_src_shape_rc, transformation_dst_shape_rc,
                        aligned_slide_shape_rc, M=None, dxdy=None,
                        level=0, series=None, interp_method="bicubic",
                        bbox_xywh=None, bg_color=None, colormap=None, channel_names=None,
                        tile_wh=None, compression=DEFAULT_COMPRESSION, Q=100, pyramid=True, reader=None):

    """ Warp and save a slide

    Warp slide according to `M` and/or `dxdy`, then save as an ome.tiff image.

    Parameters
    ----------
    src_f : str
        Path to slide

    dst_f : str
        Path indicating where the warped slide will be saved.

    transformation_src_shape_rc : (int, int)
        Shape of the image used to find the rigid transformations (row, col)

    transformation_dst_shape_rc : (int, int)
        Shape of image with shape `in_shape_rc`, after being warped,
        i.e. the shape of the registered image.

    aligned_slide_shape_rc : (int, int)
        Shape of the warped slide (row, col)

    M : ndarray, optional
        3x3 Affine transformation matrix to perform rigid warp.
        Found by aligning the target/fixed image to source/moving image.
        If `M` was found the other way around, then `M` will need to be inverted
        using np.linalg.inv()

    dxdy : list, optional
        A list containing the x-axis (column) displacement and y-axis (row) displacements.
        Found by aligning the target/fixed image to source/moving image.
        If `dxdy` was found the other way around, then `dxdy` will need to be inverted,
        which can be done using `warp_tools.get_inverse_field`

    level : int, optional
        Pyramid level to warp an save

    series : int, optional
        Series number of image

    interp_method : str, optional
        Interpolation method

    bbox_xywh : tuple
        Bounding box to crop warped slide. Should be in reference the
        warped slide.

    bg_color : optional, list
        Background color, if `None`, then the background color will be black

    colormap : dict, optional
        Dictionary of channel colors, where the key is the channel name, and the value the color as rgb255.
        If "auto" (default), the channel colors from `current_ome_xml_str` will be used, if available.
        If `None`, no channel colors will be added.

    tile_wh : int, optional
        Tile width and height used to save image

    compression : str
        Compression method used to save ome.tiff .
        be jpeg or jp2k. See https://libvips.github.io/pyvips/enums.html#pyvips.enums.ForeignTiffCompression for more details.

    Q : int
        Q factor for lossy compression

    pyramid : bool
        Whether or not to save an image pyramid.

    reader: SlideReader, optional
        Instantiated SlideReader to use to read image. If `None`,
        `get_slide_reader` will be used to find the appropriate reader.
    """

    warped_slide = slide_tools.warp_slide(src_f=src_f,
                                          transformation_src_shape_rc=transformation_src_shape_rc,
                                          transformation_dst_shape_rc=transformation_dst_shape_rc,
                                          aligned_slide_shape_rc=aligned_slide_shape_rc,
                                          M=M,
                                          dxdy=dxdy,
                                          level=level,
                                          series=series,
                                          interp_method=interp_method,
                                          bbox_xywh=bbox_xywh,
                                          bg_color=bg_color,
                                          reader=reader)

    # Get OMEXML and update with new dimensions
    if reader is None:
        reader_cls = get_slide_reader(src_f, series=series) # Get slide reader class
        reader = reader_cls(src_f, series=series) # Get reader

    ome_xml_obj = update_xml_for_new_img(img=warped_slide,
                                         reader=reader,
                                         level=level,
                                         channel_names=channel_names,
                                         colormap=colormap)

    ome_xml = ome_xml_obj.to_xml()

    out_shape_wh = warp_tools.get_shape(warped_slide)[0:2][::-1]
    tile_wh = get_tile_wh(reader=reader,
                          level=level,
                          out_shape_wh=out_shape_wh)

    save_ome_tiff(warped_slide, dst_f=dst_f, ome_xml=ome_xml,
                  tile_wh=tile_wh, compression=compression, Q=Q, pyramid=pyramid)


def _libvips_older_than(major, minor, micro):
    try:
        return (pyvips.version(0), pyvips.version(1), pyvips.version(2)) < (major, minor, micro)
    except Exception:
        return False


def save_ome_tiff(img, dst_f, ome_xml=None, tile_wh=512, compression=DEFAULT_COMPRESSION, Q=100, pyramid=True):
    """Save an image in the ome.tiff format using pyvips

    Parameters
    ---------
    img : pyvips.Image, ndarray
        Image to be saved. If a numpy array is provided, it will be converted
        to a pyvips.Image.

    ome_xml : str, optional
        ome-xml string describing image's metadata. If None, it will be created

    tile_wh : int
        Tile shape used to save `img`. Used to create a square tile, so `tile_wh`
        is both the width and height.

    compression : str
        Compression method used to save ome.tiff . See pyips for more details.

    Q : int
        Q factor for lossy compression

    pyramid : bool
        Whether or not to save an image pyramid.

    """
    compression = compression.lower()

    dst_dir = os.path.split(dst_f)[0]
    pathlib.Path(dst_dir).mkdir(exist_ok=True, parents=True)

    if not isinstance(img, pyvips.vimage.Image):
        img = slide_tools.numpy2vips(img)

    if img.format in ["float", "double"] and compression in [pyvips.enums.ForeignTiffCompression.JP2K, pyvips.enums.ForeignTiffCompression.JPEG]:
        msg = f"Image has type {img.format} but compression method {compression} will convert image to uint8. To avoid this, change compression 'lzw', 'deflate', or 'none' "
        valtils.print_warning(msg)
        if compression == "jp2k":
            compression = "jpeg"
            msg = f"Float images can't be saved using {compression} compression. Please change to another method, such as 'lzw', 'deflate', or 'none' "
            valtils.print_warning(msg)

            return None

    dst_f_extension = slide_tools.get_slide_extension(dst_f)
    if dst_f_extension != ".ome.tiff":
        dst_dir, out_f = os.path.split(dst_f)
        new_out_f = out_f.split(dst_f_extension)[0] + ".ome.tiff"
        new_dst_f = os.path.join(dst_dir, new_out_f)
        msg = f"{out_f} is not an ome.tiff. Changing dst_f to {new_dst_f}"
        valtils.print_warning(msg)
        dst_f = new_dst_f

    # Get ome-xml metadata #
    xyzct = get_shape_xyzct((img.width, img.height), img.bands)

    og_interpretation = img.interpretation
    is_rgb = og_interpretation in VIPS_RGB_FORMATS

    bf_dtype = vips2bf_dtype(img.format)
    if ome_xml is None:
        # Create minimal ome-xml
        ome_xml_obj = create_ome_xml(shape_xyzct=xyzct, bf_dtype=bf_dtype, is_rgb=is_rgb)
    else:
        # Verify that vips image and ome-xml match
        ome_xml_obj = get_ome_obj(ome_xml)
        ome_img = ome_xml_obj.images[0].pixels
        total_pages = ome_img.size_c*ome_img.size_z*ome_img.size_t

        match_dict = {"same_x": ome_img.size_x == img.width,
                      "same_y": ome_img.size_y == img.height,
                      "total_pages": total_pages == img.bands,
                      "same_type": ome_img.type.name.lower() == bf_dtype
                      }

        if not all(list(match_dict.values())):
            msg = f"mismatch in ome-xml and image: {str(match_dict)}. Will create ome-xml"
            valtils.print_warning(msg)
            ome_xml_obj = create_ome_xml(xyzct, bf_dtype, is_rgb)

    ome_xml_obj.creator = f"pyvips version {pyvips.__version__}"
    ome_metadata = ome_xml_obj.to_xml()

    # Save ome-tiff using vips #
    image_height = img.height
    image_bands = img.bands
    if is_rgb:
        img = img.copy(interpretation=og_interpretation)
    else:
        img = pyvips.Image.arrayjoin(img.bandsplit(), across=1)
        img = img.copy(interpretation="b-w")

    img.set_type(pyvips.GValue.gint_type, "page-height", image_height)
    img.set_type(pyvips.GValue.gstr_type, "image-description", ome_metadata)

    # Set up progress bar #
    bar_len = 100
    if is_rgb:
        total = 100
    else:
        total = 100*image_bands
    tic = time.time()

    save_ome_tiff.n_complete = -1
    save_ome_tiff.current_im = None
    def eval_handler(im, progress):
        if save_ome_tiff.current_im != progress.im:
            save_ome_tiff.n_complete += 1
        save_ome_tiff.current_im = progress.im
        count = save_ome_tiff.n_complete*100 + progress.percent
        filled_len = int(round(bar_len * count / float(total)))
        percents = round(100.0 * count / float(total), 1)
        bar = '=' * filled_len + '-' * (bar_len - filled_len)
        toc = time.time()
        processing_time_h = round((toc - tic)/(60), 3)

        sys.stdout.write('[%s] %s%s %s %s %s\r' % (bar, percents, '%', 'in', processing_time_h, "minutes"))
        sys.stdout.flush()

    try:
        img.set_progress(True)
        img.signal_connect("eval", eval_handler)
    except pyvips.error.Error:
        msg = "Unable to create progress bar for pyvips. May need to update libvips to >= 8.11"
        valtils.print_warning(msg)

    print(f"saving {dst_f} ({img.width} x {image_height} and {image_bands} channels)")

    # Write image #
    tile_wh = tile_wh - (tile_wh % 16)  # Tile shape must be multiple of 16

    if min(xyzct[0:2]) < tile_wh:
        tile = False
    else:
        tile = True

    if np.any(np.array(xyzct[0:2]) < tile_wh):
        # Image is smaller than the tile #
        min_dim = min(xyzct[0:2])
        tile_wh = int((min_dim - min_dim % 16))

    if tile_wh < 16:
        tile_wh = 16

    print("")

    lossless = Q == 100
    rgbjpeg = compression in ["jp2k", "jpeg"] and img.interpretation in VIPS_RGB_FORMATS
    subifd = pyramid # a pyramid will still be created if subifd = True and pyramid = False
    extra_kwargs = {}
    if pyramid and str(compression).lower() in ("deflate", "lzw") and _libvips_older_than(8, 15, 2):
        # libvips < 8.15.2 writes the lower pyramid levels of deflate/lzw TIFFs
        # with a broken horizontal predictor: they read back dark (e.g. mean 202
        # -> 125). Saving without the predictor gives correct levels.
        extra_kwargs["predictor"] = "none"
    img.tiffsave(dst_f, compression=compression, tile=tile,
                 tile_width=tile_wh, tile_height=tile_wh,
                 pyramid=pyramid, subifd=subifd, bigtiff=True,
                 lossless=lossless, Q=Q, rgbjpeg=rgbjpeg, **extra_kwargs)

    # Print total time to completion #
    toc = time.time()
    processing_time_seconds = toc-tic
    processing_time, processing_time_unit = valtils.get_elapsed_time_string(processing_time_seconds)

    bar = '=' * bar_len
    sys.stdout.write('[%s] %s%s %s %s %s\r' % (bar, 100.0, '%', 'in', processing_time, processing_time_unit))
    sys.stdout.flush()
    sys.stdout.write('\nComplete\n')
    print("")


@valtils.deprecated_args(perceputally_uniform_channel_colors="colormap")
def convert_to_ome_tiff(src_f, dst_f, level, series=None, xywh=None,
                        colormap=CMAP_AUTO, tile_wh=None, compression=DEFAULT_COMPRESSION, Q=100, pyramid=True, reader=None):
    """Convert an image to an ome.tiff image

    Saves a new copy of the image as a tiled pyramid ome.tiff with valid ome-xml.
    Uses pyvips to save the image. Currently only writes a single series.

    Parameters
    ----------
    src_f : str
        Path to image to be converted

    dst_f : str
        Path indicating where the image should be saved.

    level : int
        Pyramid level to be converted.

    series : str
        Series to be converted.

    xywh : tuple of int, optional
        The region of the slide to be converted. If None,
        then the entire slide will be converted. Otherwise
        xywh is the (top left x, top left y, width, height) of
        the region to be sliced.

    colormap : dict, optional
        Dictionary of channel colors, where the key is the channel name, and the value the color as rgb255.
        If None (default), the channel colors from `current_ome_xml_str` will be used, if available.
        If None, and there are no channel colors in the `current_ome_xml_str`, then no colors will be added

    tile_wh : int
        Tile shape used to save the image. Used to create a square tile,
        so `tile_wh` is both the width and height.

    compression : str
        Compression method used to save ome.tiff. See pyips for more details.

    Q : int
        Q factor for lossy compression

    pyramid : bool
        Whether or not to save an image pyramid.

    """

    dst_dir = os.path.join(dst_f)[0]
    pathlib.Path(dst_dir).mkdir(exist_ok=True, parents=True)

    if reader is None:
        reader_cls = get_slide_reader(src_f, series)
        reader = reader_cls(src_f, series=series)
    slide_meta = reader.metadata
    if series is None:
        series = reader.metadata.series

    vips_img = reader.slide2vips(level=level, series=series, xywh=xywh)

    ome_obj = update_xml_for_new_img(img=vips_img,
                                     reader=reader,
                                     level=level,
                                     channel_names=slide_meta.channel_names,
                                     colormap=colormap)

    ome_obj.creator = f"pyvips version {pyvips.__version__}"
    ome_xml_str = ome_obj.to_xml()
    if tile_wh is None:
        tile_wh = slide_meta.optimal_tile_wh

    if tile_wh > MAX_TILE_SIZE:
        tile_wh = MAX_TILE_SIZE

    save_ome_tiff(img=vips_img, dst_f=dst_f, ome_xml=ome_xml_str, tile_wh=tile_wh, compression=compression, Q=Q, pyramid=pyramid)
