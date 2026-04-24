# Assignment 2
# Natural Language Processing
# Steven Glass

## How to run this code

You must create and activate the environment from the YAML file. From the root of the directory, run

```bash
conda env create -f environment.yml
conda activate nlp-assign2
```

The investigation into training, plotting, and classifying using the embeddings is done in /notebooks.
In order to run these notebooks, launch Jupyter using the command

```bash
jupyter lab
```

And proceed to navigate to the notebooks folder, and run the entire notebook with the "restart and run all" button.

Note: train.ipynb will take a very long time to run, but the final model is saved as cbow_25_no_CW.pt under /notebooks, so the code in plots.ipynb and classification.ipynb just uses that.