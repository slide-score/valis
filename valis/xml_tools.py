"""Standard-library helpers for reading slide metadata.

These replace the small parts of BeautifulSoup (bs4 + lxml) and ome-types
that VALIS uses when *reading* image descriptions, so that reading slides
does not require those packages:

* :func:`parse_html_like` mimics ``BeautifulSoup(text, features="lxml")``:
  lenient parsing, element and attribute names lower-cased.
* :func:`parse_xml_like` mimics ``BeautifulSoup(text, features="xml")``:
  case-preserving XML parsing (namespaces are dropped, local names kept).
* :func:`ome_from_xml` is a read-only subset of ``ome_types.from_xml``
  that exposes the attributes VALIS reads from OME-XML
  (``images[i].pixels.size_x``, ``.type.value``, ``.channels[j].name``, ...).

Writing OME-XML still uses ome-types (optional extra ``ometiff``).
"""

import re
import xml.etree.ElementTree as ElementTree
from html.parser import HTMLParser


_XML_DECLARATION = re.compile(r"^\ufeff?\s*<\?xml[^>]*\?>")


def _etree_fromstring(text):
    """`ElementTree.fromstring` for already-decoded text.

    The XML declaration is dropped first: the text is already decoded, and
    expat rejects str input that declares e.g. encoding="utf-16".
    """
    if isinstance(text, bytes):
        return ElementTree.fromstring(text)

    return ElementTree.fromstring(_XML_DECLARATION.sub("", text, count=1))


# BeautifulSoup-like tree #
#-------------------------#

class Node(object):
    """Minimal stand-in for a BeautifulSoup ``Tag``."""

    __slots__ = ("name", "attrs", "children", "parent")

    def __init__(self, name, attrs=None, parent=None):
        self.name = name
        self.attrs = dict(attrs) if attrs else {}
        self.children = []
        self.parent = parent

    def _iter_strings(self):
        for c in self.children:
            if isinstance(c, str):
                yield c
            else:
                yield from c._iter_strings()

    @property
    def text(self):
        """All text inside this element, like ``Tag.text``."""
        return "".join(self._iter_strings())

    def getText(self, separator="", strip=False):
        """Like ``Tag.get_text``: the text pieces joined with `separator`"""
        strings = self._iter_strings()
        if strip:
            strings = [x.strip() for x in strings]
            strings = [x for x in strings if len(x) > 0]

        return separator.join(strings)

    get_text = getText

    def has_attr(self, key):
        return key in self.attrs

    def get(self, key, default=None):
        return self.attrs.get(key, default)

    def __getitem__(self, key):
        return self.attrs[key]

    def descendants(self):
        for c in self.children:
            if not isinstance(c, str):
                yield c
                yield from c.descendants()

    def find_all(self, name):
        """Descendant elements whose name equals `name`, or matches it
        (``re.search``) if `name` is a compiled regular expression."""
        if isinstance(name, str):
            return [n for n in self.descendants() if n.name == name]

        return [n for n in self.descendants() if name.search(n.name) is not None]

    findAll = find_all

    def find(self, name):
        found = self.find_all(name)
        if len(found) == 0:
            return None

        return found[0]


# Elements that never have content in HTML (lxml's HTML parser knows these)
_HTML_VOID = {"area", "base", "basefont", "bgsound", "br", "col", "embed",
              "frame", "hr", "img", "input", "isindex", "keygen", "link",
              "meta", "param", "source", "track", "wbr"}


class _HTMLTreeBuilder(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("[document]")
        self.current = self.root

    def _new_node(self, tag, attrs):
        attrs = [(k, "" if v is None else v) for k, v in attrs]
        node = Node(tag, attrs, parent=self.current)
        self.current.children.append(node)
        return node

    def handle_starttag(self, tag, attrs):
        node = self._new_node(tag, attrs)
        if tag not in _HTML_VOID:
            self.current = node

    def handle_startendtag(self, tag, attrs):
        self._new_node(tag, attrs)

    def handle_endtag(self, tag):
        node = self.current
        while node is not self.root and node.name != tag:
            node = node.parent

        if node is not self.root:
            # Close `node` and any unclosed elements inside it
            self.current = node.parent

    def handle_data(self, data):
        self.current.children.append(data)


def parse_html_like(text):
    """Leniently parse markup, like ``BeautifulSoup(text, features="lxml")``.

    Element and attribute names are lower-cased. Never raises on malformed
    input; plain text simply yields a tree without elements.
    """
    builder = _HTMLTreeBuilder()
    builder.feed(text)
    builder.close()

    return builder.root


def _local_name(tag):
    return tag.rsplit("}", 1)[-1]


def _etree_to_node(elem, parent):
    node = Node(_local_name(elem.tag),
                [(_local_name(k), v) for k, v in elem.attrib.items()],
                parent=parent)
    if elem.text:
        node.children.append(elem.text)
    for child in elem:
        if not isinstance(child.tag, str):
            # Comments / processing instructions
            if child.tail:
                node.children.append(child.tail)
            continue
        node.children.append(_etree_to_node(child, node))
        if child.tail:
            node.children.append(child.tail)

    return node


def parse_xml_like(text):
    """Parse XML, like ``BeautifulSoup(text, features="xml")``.

    Names keep their case, namespaces are dropped (local names only). If
    `text` is not well-formed XML, falls back to :func:`parse_html_like`.
    """
    try:
        root_elem = _etree_fromstring(text)
    except ElementTree.ParseError:
        return parse_html_like(text)

    doc = Node("[document]")
    doc.children.append(_etree_to_node(root_elem, doc))

    return doc


# Read-only OME-XML #
#-------------------#

# ome_types.model.PixelType member names, keyed by value
_PIXEL_TYPE_NAMES = {
    "int8": "INT8", "int16": "INT16", "int32": "INT32",
    "uint8": "UINT8", "uint16": "UINT16", "uint32": "UINT32",
    "float": "FLOAT", "double": "DOUBLE",
    "complex": "COMPLEXFLOAT", "double-complex": "COMPLEXDOUBLE",
    "bit": "BIT",
}


class OmePixelType(object):
    """Stand-in for ``ome_types.model.PixelType`` (has ``.value`` and ``.name``)."""

    __slots__ = ("value", "name")

    def __init__(self, value):
        if value not in _PIXEL_TYPE_NAMES:
            raise ValueError(f"Unknown OME pixel type {value!r}")
        self.value = value
        self.name = _PIXEL_TYPE_NAMES[value]

    def __eq__(self, other):
        return isinstance(other, OmePixelType) and other.value == self.value

    def __repr__(self):
        return f"<PixelType.{self.name}: {self.value!r}>"


class OmeChannel(object):
    def __init__(self, elem):
        self.id = elem.get("ID")
        self.name = elem.get("Name")
        self.samples_per_pixel = _opt(elem, "SamplesPerPixel", int)


class OmePixels(object):
    def __init__(self, elem):
        self.id = elem.get("ID")
        self.dimension_order = elem.get("DimensionOrder")
        self.type = OmePixelType(_req(elem, "Type"))
        self.size_x = int(_req(elem, "SizeX"))
        self.size_y = int(_req(elem, "SizeY"))
        self.size_z = int(_req(elem, "SizeZ"))
        self.size_c = int(_req(elem, "SizeC"))
        self.size_t = int(_req(elem, "SizeT"))
        self.big_endian = _opt(elem, "BigEndian", _xsd_bool)
        self.physical_size_x = _opt(elem, "PhysicalSizeX", float)
        self.physical_size_y = _opt(elem, "PhysicalSizeY", float)
        self.physical_size_z = _opt(elem, "PhysicalSizeZ", float)
        self.physical_size_x_unit = elem.get("PhysicalSizeXUnit")
        self.physical_size_y_unit = elem.get("PhysicalSizeYUnit")
        self.channels = [OmeChannel(c) for c in elem if _local_name(c.tag) == "Channel"]


class OmeImage(object):
    def __init__(self, elem):
        self.id = elem.get("ID")
        self.name = elem.get("Name")
        pixels = [c for c in elem if _local_name(c.tag) == "Pixels"]
        if len(pixels) == 0:
            raise ValueError(f"OME Image {self.id} has no Pixels element")
        self.pixels = OmePixels(pixels[0])


class OmeInfo(object):
    """Read-only subset of ``ome_types.OME``."""

    def __init__(self, xml):
        self._xml = xml
        root = _etree_fromstring(xml)
        if _local_name(root.tag) != "OME":
            raise ValueError(f"Root element is {_local_name(root.tag)!r}, not 'OME'")
        self.creator = root.get("Creator")
        self.images = [OmeImage(c) for c in root if _local_name(c.tag) == "Image"]

    def to_xml(self):
        """The original OME-XML string."""
        return self._xml


def ome_from_xml(xml):
    """Parse OME-XML into an :class:`OmeInfo`.

    Raises if `xml` is not well-formed XML, the root is not an ``OME``
    element, or an Image lacks the required Pixels attributes, the cases in
    which ``ome_types.from_xml`` also fails.
    """
    if isinstance(xml, bytes):
        xml = xml.decode("utf-8")

    return OmeInfo(xml)


def _xsd_bool(v):
    v = v.strip().lower()
    if v in ("true", "1"):
        return True
    if v in ("false", "0"):
        return False
    raise ValueError(f"Invalid boolean {v!r}")


def _req(elem, key):
    v = elem.get(key)
    if v is None:
        raise ValueError(f"OME {_local_name(elem.tag)} is missing required attribute {key}")
    return v


def _opt(elem, key, cast):
    v = elem.get(key)
    if v is None:
        return None
    return cast(v)
