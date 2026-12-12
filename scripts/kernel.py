"""One isolated IPython kernel per notebook, without network sockets."""

from ipykernel.inprocess.manager import InProcessKernelManager
from IPython.utils.capture import capture_output
import sys, nbformat as nb, base64

manager = InProcessKernelManager()
manager.start_kernel()
book = nb.read(sys.argv[1], as_version=4)
for cell in book.cells:
    if cell.cell_type != "code":
        continue
    with capture_output() as capture:
        result = manager.kernel.shell.run_cell(cell.source, store_history=True)
    result.raise_error()
    cell.execution_count = result.execution_count
    cell.outputs = []
    for channel in ["stdout", "stderr"]:
        text = getattr(capture, channel)
        if text:
            cell.outputs.append(nb.v4.new_output("stream", name=channel, text=text))
    for item in capture.outputs:
        data = {
            k: base64.b64encode(v).decode() if isinstance(v, bytes) else v
            for k, v in item.data.items()
        }
        cell.outputs.append(
            nb.v4.new_output("display_data", data=data, metadata=item.metadata)
        )
    assert cell.outputs
nb.validate(book)
nb.write(book, sys.argv[1])
manager.shutdown_kernel()
