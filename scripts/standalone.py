"""Publish the measured report as a portable HTML reading copy."""

import base64, re, mistune
from pathlib import Path

render = mistune.create_markdown(plugins=["table"])
style = """body{max-width:970px;margin:42px auto;padding:0 4%;font:16px/1.58 system-ui;color:#172e47}h1{font-size:38px;letter-spacing:-1px}h2{border-top:1px solid #ccd7e4;padding-top:24px;color:#164897}img{max-width:100%;height:auto}table{font-size:14px;border-collapse:collapse;display:block;overflow:auto;font-variant-numeric:tabular-nums}td,th{padding:7px 11px;text-align:right}th{background:#1b3d60;color:white}tr:nth-child(even){background:#eff4fa}strong{color:#124f9e}a{color:#205eb4}p{max-width:86ch}section{break-inside:avoid} @media print{body{font-size:11pt}table{font-size:9pt}img{max-height:70vh}h2,h3{break-after:avoid}}"""
intro = Path("README.md").read_text(encoding="utf8").split("## Same meter")[0]
body = (
    intro
    + "\n![Transfer matrix](figures/04_transfer_matrix.png)\n\n![Protocol](figures/01_transfer_protocol.svg)\n\n"
    + Path("docs/results.md")
    .read_text(encoding="utf8")
    .replace("# Results and diagnostics", "## Results and diagnostics")
    + "\n![Examples](figures/05_forecast_examples.png)\n\n"
    + Path("docs/literature.md").read_text(encoding="utf8")
)
body = body.replace("../figures/", "figures/")
body = re.sub(r"(?<!!)\[([^\]]+)\]\((?!http)[^)]+\)", r"\1", body)


def embed(m):
    p = Path(m[1])
    mime = "image/svg+xml" if p.suffix == ".svg" else "image/png"
    return (
        'src="data:'
        + mime
        + ";base64,"
        + base64.b64encode(p.read_bytes()).decode()
        + '"'
    )


ht = re.sub(r'src="(figures/[^"]+)"', embed, render(body))
assert ht.count('src="data:') == 10
Path("TransferTime-report.html").write_text(
    '<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TransferTime | Results</title><style>'
    + style
    + "</style><body>"
    + ht
    + "</body></html>",
    encoding="utf8",
)
