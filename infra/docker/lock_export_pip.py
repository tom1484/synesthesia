"""Print name==version for every distribution installed by pip (not conda)."""
import importlib.metadata as md

rows = set()
for dist in md.distributions():
    installer = (dist.read_text("INSTALLER") or "").strip()
    name = dist.metadata["Name"]
    if installer == "pip" and name.lower() != "pip":
        rows.add("%s==%s" % (name.lower(), dist.version))
print("\n".join(sorted(rows)))
