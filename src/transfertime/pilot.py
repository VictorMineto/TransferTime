from .data import prepare, dump
from .training import build, tensor, clock, train
import torch

if __name__ == "__main__":
    torch.set_num_threads(1)
    d, i = prepare("ETWX")
    out = {}
    for k in "ETWX":
        df = d[k][i[k]["S"]]
        w = tensor(df)
        v = tensor(df, part="val")
        for net in ["TCN", "NBEATS", "LSTM"]:
            m = build(net, 17, "pre")
            start = clock()
            h, _ = train(m, w, "pre", 1000, 17, 16, val=v)
            sec = clock() - start
            out[k + net] = dict(
                seconds=sec, validation=[z[2] for z in h if z[2] != None]
            )
            print(k, net, round(sec, 2), out[k + net]["validation"][::4], flush=True)
            dump("runs/pilot.json", out)
