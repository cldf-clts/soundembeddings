# Comparing Data- and Theory-Driven Vector Representation of Sounds

This repository contains the relevant code and data for replicating our study titled "Comparing the Potential of Data- and Theory-Driven Vector Representations of Sounds for Historical and Typological Language Comparison".

## Preliminaries

The package makes use of the [CLTS](https://clts.clld.org) catalog under the hood. You need a clone of the CLTS repository on your system:

```
git clone --depth 1 https://github.com/cldf-clts/clts
```

## Replication

### Inferring Correspondence Patterns

Install the required dependencies by running

```
pip install -e .[copa]
```

and follow the instructions of the [README](/copa/README.md) file in the directory.

### Training the Sound Embeddings

First, clone the Lexibank data to the root directory.

```
git clone --depth 1 https://github.com/lexibank/lexibank-analysed/
```

Then install the required dependencies by running

```
pip install -e .[train]
```

Then run the training script:

```
python train.py
```

### Evaluation and Visualization

Install the required dependencies by running

```
pip install -e .[eval]
```

Then run the evaluation script:

```
python eval/compare_copa_lexibank.py
```
