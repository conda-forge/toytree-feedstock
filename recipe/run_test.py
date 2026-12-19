"""Exercise the installed conda package, including default PNG/PDF export."""
import importlib.util
import json
import tempfile
from importlib.metadata import metadata
from pathlib import Path

import cairocffi
import toytree
from PIL import Image

package = metadata("toytree")
assert toytree.__version__ == package["Version"]
assert package["License-Expression"] == "BSD-3-Clause"
assert "LICENSE.txt" in package.get_all("License-File", [])
for optional in ("numba", "torch", "pyro"):
    assert importlib.util.find_spec(optional) is None, optional

tree = toytree.tree("((a:0.1,b:0.1):0.1,c:0.2,d:0.2);")
tree.set_node_data("rate", {"a": 2.0}, metadata={"association": "edge"}, inplace=True)
parsed = toytree.tree(tree.write(features=["rate"], include_metadata=True))
assert "rate" in parsed.edge_features
assert parsed.get_nodes("a")[0].rate == 2.0
alignment = tree.pcm.simulate_sequence_alignment(
    nsites=200, model=toytree.infer.NucleotideModel("JC69"), seed=42,
)
result = toytree.infer.infer_distance_tree(alignment, full=True)
assert set(result["tree"].get_tip_labels()) == set(tree.get_tip_labels())
assert "diagnostics" in result

canvas, _, _ = tree.draw(width=400, height=250)
with tempfile.TemporaryDirectory() as tmp:
    directory = Path(tmp)
    for suffix in ("html", "svg", "pdf", "png"):
        # Default backend: users need neither an extra package nor a flag.
        toytree.save(canvas, directory / f"tree.{suffix}", background_color="white")
    assert "<svg" in (directory / "tree.svg").read_text()
    # Toyplot emits an embeddable HTML fragment, not a complete HTML document.
    html = (directory / "tree.html").read_text()
    assert "<div" in html and "<svg" in html
    pdf = (directory / "tree.pdf").read_bytes()
    assert pdf.startswith(b"%PDF") and len(pdf) > 1000
    with Image.open(directory / "tree.png") as image:
        assert image.size == (400, 250)
        extrema = image.convert("RGB").getextrema()
        assert all(low < 100 and high == 255 for low, high in extrema), extrema

print(json.dumps({
    "toytree": toytree.__version__,
    "cairo": cairocffi.cairo_version_string(),
    "formats": ["html", "svg", "pdf", "png"],
    "optional_compute_backends": "not installed",
}))
