"""xml_tools (stdlib) must parse slide metadata like the bs4/ome-types code it replaced.

Samples are real ImageDescriptions captured from the bench datasets (Aperio,
Philips, pyvips-written OME) plus small synthetic qptiff / Indica HALO / ImageJ
style descriptions. Comparisons against bs4 and ome-types run only where
those packages are installed.
"""
import glob
import os
import re

import pytest

from valis import xml_tools

OME_IHC = (
    '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" '
    'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" Creator="pyvips version 2.1.14" '
    'xsi:schemaLocation="http://www.openmicroscopy.org/Schemas/OME/2016-06 '
    'http://www.openmicroscopy.org/Schemas/OME/2016-06/ome.xsd">\n'
    '    <Instrument ID="Instrument:0"><Objective ID="Objective:0" NominalMagnification="20.0"/></Instrument>\n'
    '    <Image ID="Image:0">\n'
    '        <InstrumentRef ID="Instrument:0"/>\n'
    '        <Pixels DimensionOrder="XYCZT" ID="Pixels:0" PhysicalSizeX="0.4991" PhysicalSizeXUnit="\u00b5m" '
    'PhysicalSizeY="0.4991" PhysicalSizeYUnit="\u00b5m" SizeC="3" SizeT="1" SizeX="2516" SizeY="2224" '
    'SizeZ="1" Type="uint8" BigEndian="false">\n'
    '            <Channel ID="Channel:0:0" SamplesPerPixel="3"><LightPath/></Channel>\n'
    '            <TiffData IFD="0" PlaneCount="1"/>\n'
    '        </Pixels>\n'
    '    </Image>\n'
    '</OME>'
)

OME_MULTI = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
    '<Image ID="Image:0" Name="cycif"><Pixels DimensionOrder="XYZCT" ID="Pixels:0" SizeC="3" SizeT="1" '
    'SizeX="1000" SizeY="800" SizeZ="1" Type="uint16">'
    '<Channel ID="Channel:0" Name="DAPI" SamplesPerPixel="1" Color="-16776961"/>'
    '<Channel ID="Channel:1" Name="CD3 &amp; CD8" SamplesPerPixel="1"/>'
    '<Channel ID="Channel:2" SamplesPerPixel="1"/>'
    '</Pixels></Image>'
    '<Image ID="Image:1"><Pixels DimensionOrder="XYZCT" ID="Pixels:1" SizeC="1" SizeT="1" '
    'SizeX="100" SizeY="80" SizeZ="1" Type="float"/></Image>'
    '</OME>'
)

APERIO = ('Aperio Image Library v12.0.16 \r\n103632x76963 [0,100 101591x76863] (240x240) J2K/KDU Q=70'
          '|AppMag = 40|StripeWidth = 2032|ScanScope ID = SS7903|MPP = 0.2532|Left = 23.661674')

PHILIPS = ('<?xml version="1.0" encoding="UTF-8" ?>\n<DataObject ObjectType="DPUfsImport">\n'
           '\t<Attribute Name="DICOM_ACQUISITION_DATETIME" Group="0x0008" Element="0x002A" PMSVR="IString">'
           '20220705003911.000000</Attribute>\n'
           '\t<Attribute Name="DICOM_DATE_OF_LAST_CALIBRATION" Group="0x0018" Element="0x1200" '
           'PMSVR="IStringArray">&quot;20220705&quot;</Attribute>\n</DataObject>')

QPTIFF = ('<?xml version="1.0" encoding="utf-16"?>\r\n<PerkinElmer-QPI-ImageDescription>\r\n'
          '  <DescriptionVersion>2</DescriptionVersion>\r\n  <ImageType>FullResolution</ImageType>\r\n'
          '  <Name>DAPI</Name>\r\n  <Responsivity><Filter><Name>DAPI</Name><Response>12.5</Response>'
          '<Date>2020-01-01</Date></Filter></Responsivity>\r\n</PerkinElmer-QPI-ImageDescription>')

HALO = ('<?xml version="1.0"?><IndicaLabsImageDescription><Channels>'
        '<Channel Name="DAPI" max="255.0" min="0"/><Channel Name="CD3" max="1023" min="0"/>'
        '</Channels></IndicaLabsImageDescription>')

IMAGEJ = "ImageJ=1.53t\nimages=3\nchannels=3\nmode=composite\n"

BROKEN = "<root><name>foo<b>bar</b> baz</name><channel max='1.5'>x</channel><br><response>3</response>"

TEXT_SAMPLES = [OME_IHC, OME_MULTI, APERIO, PHILIPS, QPTIFF, HALO, IMAGEJ, BROKEN, "level=1 mag=20 quality=80", ""]


def _example_ome_descriptions():
    pyvips = pytest.importorskip("pyvips")
    here = os.path.dirname(os.path.abspath(__file__))
    files = sorted(glob.glob(os.path.join(here, "..", "examples", "example_datasets", "*", "*.ome.tif*")))
    descs = []
    for f in files:
        img = pyvips.Image.tiffload(f)
        if "image-description" in img.get_fields():
            descs.append(img.get("image-description"))
    return descs


# Standalone behaviour #

def test_html_like_find_name():
    assert xml_tools.parse_html_like(QPTIFF).find("name").text == "DAPI"
    assert xml_tools.parse_html_like(BROKEN).find("name").text == "foobar baz"
    assert xml_tools.parse_html_like(APERIO).find("name") is None
    assert xml_tools.parse_html_like(PHILIPS).find("name") is None


def test_html_like_channels_and_response():
    soup = xml_tools.parse_html_like(HALO)
    channels = soup.find_all("channel")
    assert [c["max"] for c in channels] == ["255.0", "1023"]
    assert all(c.has_attr("name") for c in channels)  # attribute names lower-cased
    soup = xml_tools.parse_html_like(QPTIFF)
    assert [r.getText("response") for r in soup.find_all("response")] == ["12.5"]


def test_xml_like_names():
    soup = xml_tools.parse_xml_like(QPTIFF)
    assert [c.text for c in soup.findAll(re.compile("^Name$", re.I))] == ["DAPI", "DAPI"]
    soup = xml_tools.parse_xml_like(HALO)
    cnames = soup.findAll(re.compile("^Channel$", re.I))
    assert [c.get("Name") for c in cnames] == ["DAPI", "CD3"]


def test_ome_from_xml():
    ome = xml_tools.ome_from_xml(OME_IHC)
    assert len(ome.images) == 1
    px = ome.images[0].pixels
    assert (px.size_x, px.size_y, px.size_z, px.size_c, px.size_t) == (2516, 2224, 1, 3, 1)
    assert px.type.value == "uint8" and px.type.name == "UINT8"
    assert px.big_endian is False
    assert px.physical_size_x == pytest.approx(0.4991)
    assert [c.samples_per_pixel for c in px.channels] == [3]
    assert ome.to_xml() == OME_IHC

    ome = xml_tools.ome_from_xml(OME_MULTI)
    assert len(ome.images) == 2
    assert [c.name for c in ome.images[0].pixels.channels] == ["DAPI", "CD3 & CD8", None]
    assert ome.images[0].pixels.big_endian is None
    assert ome.images[0].pixels.physical_size_x is None
    assert ome.images[1].pixels.type.name == "FLOAT"


@pytest.mark.parametrize("text", [APERIO, PHILIPS, QPTIFF, IMAGEJ, ""])
def test_ome_from_xml_rejects_non_ome(text):
    with pytest.raises(Exception):
        xml_tools.ome_from_xml(text)


# Parity with bs4 #

def _bs4_soup(text, features):
    bs4 = pytest.importorskip("bs4")
    pytest.importorskip("lxml")
    return bs4.BeautifulSoup(text, features=features)


@pytest.mark.parametrize("text", TEXT_SAMPLES)
def test_html_like_matches_bs4_lxml(text):
    ref = _bs4_soup(text, "lxml")
    new = xml_tools.parse_html_like(text)

    ref_name, new_name = ref.find("name"), new.find("name")
    assert (ref_name is None) == (new_name is None)
    if ref_name is not None:
        assert ref_name.text == new_name.text

    ref_ch, new_ch = ref.find_all("channel"), new.find_all("channel")
    assert len(ref_ch) == len(new_ch)
    for r, n in zip(ref_ch, new_ch):
        assert r.has_attr("max") == n.has_attr("max")
        if r.has_attr("max"):
            assert r["max"] == n["max"]

    ref_r, new_r = ref.find_all("response"), new.find_all("response")
    assert [x.getText("response") for x in ref_r] == [x.getText("response") for x in new_r]


@pytest.mark.parametrize("text", [s for s in TEXT_SAMPLES if s != BROKEN])
def test_xml_like_matches_bs4_xml(text):
    ref = _bs4_soup(text, "xml")
    new = xml_tools.parse_xml_like(text)
    for pattern in ["^Name$", "^Channel$"]:
        r = ref.findAll(re.compile(pattern, re.I))
        n = new.findAll(re.compile(pattern, re.I))
        assert [x.text for x in r] == [x.text for x in n]
        for t in ["Name", "name"]:
            assert [x.has_attr(t) for x in r] == [x.has_attr(t) for x in n]
            assert [x.get(t) for x in r] == [x.get(t) for x in n]


# Parity with ome-types #

def _assert_same_ome(xml):
    ome_types = pytest.importorskip("ome_types")
    ref = ome_types.from_xml(xml)
    new = xml_tools.ome_from_xml(xml)
    assert len(ref.images) == len(new.images)
    for ri, ni in zip(ref.images, new.images):
        rp, np_ = ri.pixels, ni.pixels
        for attr in ["size_x", "size_y", "size_z", "size_c", "size_t",
                     "big_endian", "physical_size_x", "physical_size_y"]:
            assert getattr(rp, attr) == getattr(np_, attr), attr
        assert rp.type.value == np_.type.value
        assert rp.type.name == np_.type.name
        assert [c.name for c in rp.channels] == [c.name for c in np_.channels]
        assert [c.samples_per_pixel for c in rp.channels] == [c.samples_per_pixel for c in np_.channels]


@pytest.mark.parametrize("xml", [OME_IHC, OME_MULTI])
def test_ome_matches_ome_types(xml):
    _assert_same_ome(xml)


def test_ome_matches_ome_types_on_example_files():
    descs = _example_ome_descriptions()
    if len(descs) == 0:
        pytest.skip("example datasets not available")
    for d in descs:
        _assert_same_ome(d)


def test_original_xml_roundtrip_is_stable():
    """metadata.original_xml is now the raw xml instead of ome_types' to_xml().
    Writers re-parse it with ome-types, which must give the same output."""
    ome_types = pytest.importorskip("ome_types")
    for xml in [OME_IHC, OME_MULTI, *_example_ome_descriptions()]:
        once = ome_types.from_xml(xml).to_xml()
        twice = ome_types.from_xml(once).to_xml()
        assert once == twice
