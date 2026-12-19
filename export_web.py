"""Export dashboard models and reference test cases. Requires onnx==1.18.0."""
from pathlib import Path
import numpy as np
import torch
from experiment import models, dataset

out=Path("docs")
out.mkdir(exist_ok=True)
x,y,split=dataset()
cases=torch.cat([x[split:],y[split:]],1)
cases.numpy().astype("<f4").tofile(out/"cases.bin")
for key, net in models().items():
    if net is None:
        continue
    with np.load(f"weights/{key}.npz",allow_pickle=False) as weights:
        net.load_state_dict({k:torch.from_numpy(weights[k]) for k in weights.files})
    net.eval()
    torch.onnx.export(net,x[:1],str(out/f"{key}.onnx"),input_names=["image"],output_names=["output"],opset_version=17,dynamo=False)
    print(key, "exported")
