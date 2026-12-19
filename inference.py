import streamlit as st
import numpy as np
import torch
from experiment import models, predict


@st.cache_resource
def trained():
    nets = models()
    for key, model in nets.items():
        if model is not None:
            with np.load("weights/" + key + ".npz", allow_pickle=False) as state:
                model.load_state_dict(
                    {k: torch.from_numpy(state[k]) for k in state.files}
                )
            model.eval()
    return nets


def show():
    st.subheader("Try the bundled reference weights")
    from experiment import dataset

    images, _, split = dataset()
    x = images[split:][st.slider("Synthetic test case", 0, len(images) - split - 1)][
        None
    ]
    with torch.no_grad():
        a, b = [
            predict(n, x)[0, 0].numpy() for n in trained().values() if n is not None
        ]
    for col, im, title in zip(
        st.columns(4),
        [x[0, 0].numpy(), a, b, abs(a - b)],
        ["Phantom", "U-Net", "Gated U-Net", "Absolute disagreement"],
    ):
        col.image(im, caption=title, width="stretch")
    st.caption(
        "Disagreement is a diagnostic comparison of the two models. It is not calibrated uncertainty."
    )
