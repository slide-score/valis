import types

import numpy as np
import pytest

from valis import slide_tools

matplotlib = pytest.importorskip("matplotlib")
# colour-science (imported by test_color_conv) puts a MagicMock in
# sys.modules["matplotlib"] when matplotlib is not installed
if not isinstance(matplotlib, types.ModuleType):
    pytest.skip("matplotlib is not installed", allow_module_level=True)


def test_gist_rainbow_matches_matplotlib():
    cmap = matplotlib.colormaps["gist_rainbow"]
    rng = np.random.default_rng(0)
    for x in [np.linspace(0, 1, 200), np.linspace(0, 1, 1000), np.array([0.0, 1.0]), rng.random(10000)]:
        expected = cmap(x)[..., 0:3]
        np.testing.assert_allclose(slide_tools.gist_rainbow(x), expected, rtol=0, atol=1e-6)


def test_channel_colors_match_matplotlib():
    from valis import preprocessing, viz
    # More colors than pass the brightness filter get shuffled randomly, so stay below that
    for n_colors in [1, 3, 7, 20, 100]:
        all_colors = matplotlib.colormaps["gist_rainbow"](np.linspace(0, 1, max(200, n_colors)))[..., 0:3]
        jch = preprocessing.rgb2jch(all_colors)
        all_colors = all_colors[(jch[..., 0] >= 0.5) & (jch[..., 1] >= 0.2)]
        expected = (255*viz.get_n_colors(all_colors, n_colors)).astype(np.uint8)
        np.testing.assert_array_equal(slide_tools.get_matplotlib_channel_colors(n_colors), expected)
