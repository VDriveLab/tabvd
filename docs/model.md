# TabVD-Small-v1.0

## Architecture

One network of 36.7 M parameters serves both tasks. Its trunk, shared by the two tasks, has three parts:

- neighbour statistics: for every cell, a summary of the labels of the context rows with the closest values in the same
  column, added to the embedding of the cell;
- a row embedding of 6 pairs of column and row blocks, with QK-normalized attention over the columns and the rows of a
  table and induced attention over the context rows;
- 16 in-context learning layers, in which every row attends to the labeled context rows.

An attention read-out over the context rows' labels gives the prediction:

- classification: the attention mass on each class of the context rows gives the class probabilities;
- regression: the attention mass on 100 bins of the context targets gives the predictive distribution, which is
  returned as 999 quantiles; `predict` returns their mean.

## Training data

The weights were trained on synthetic tables only; no real table is used in training. The generator of these tables
is built to resemble real data: besides tables of independent rows it produces time series, long-horizon tasks and
grouped data, among others.

## Model weights

The weights are one safetensors file (`tabvd-small-v1.0.safetensors`, about 147 MB) holding the tensors and a metadata
header with the configuration. They are not part of this package.

- `from_pretrained("tabvd-small-v1.0")` downloads the revision of the model's Hugging Face repository that this
  version of the package pins (`tabvd.MODELS["tabvd-small-v1.0"].revision`, set in `tabvd/hub.py`) once and reads
  it from the Hugging Face cache afterwards, so a later change of that repository does not change what an
  installed package loads. Name the model, as the examples do: `from_pretrained()` without an argument loads the
  package's default (`tabvd.hub.DEFAULT_MODEL`), which may change between versions of the package.
- To use a local copy, pass its path to `from_pretrained` / `load_network`, or set the environment variable
  `TABVD_WEIGHTS` to it (it is used when `from_pretrained` gets no argument). `huggingface_hub.hf_hub_download(
  "vdrivelab/tabvd-small-v1.0", "tabvd-small-v1.0.safetensors")` downloads the file and returns its path.
- A weights file names its network architecture, and the package holds one file per model generation under
  `tabvd.architectures` (`tabvd_v1_0.py` for TabVD-Small-v1.0), each with the whole network and no import from the rest
  of the package. A released architecture file is never edited and a new generation is a new file, so a later version
  of the package still loads the earlier models. The sizes of a network (width, layers, heads) are values in the
  header of the weights file, not code.
- A file of a newer model than the installed package knows is refused with a message that says so.
- `tabvd.save_network` writes a network, for example a fine-tuned one, in the same file format.
