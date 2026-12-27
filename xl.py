"""Read simple .xlsx files with the standard library only."""
import re, zipfile
from xml.etree import ElementTree as T
N = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
def rows(path, sheet=1):
    z = zipfile.ZipFile(path); s = []
    if "xl/sharedStrings.xml" in z.namelist():
        s = ["".join(t.text or "" for t in i.iter("{%s}t" % N["m"])) for i in T.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", N)]
    out = []
    for r in T.fromstring(z.read(f"xl/worksheets/sheet{sheet}.xml")).iterfind(".//m:row", N):
        row = {}
        for c in r.findall("m:c", N):
            v = c.find("m:v", N)
            if v is not None: row[re.match("[A-Z]+", c.get("r"))[0]] = s[int(v.text)] if c.get("t") == "s" else v.text
        if row: out.append(row)
    return out
