# ViT on MNIST with Hugging Face Transformers

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SeninAndrew/vit-mnist-transformers/blob/main/vit_mnist_colab.ipynb)

A minimal example that trains a small Vision Transformer
(`transformers.ViTForImageClassification`, ~139k parameters, random init)
on MNIST using `transformers.Trainer`, and reports test accuracy before and
after training.

## Run

```bash
pip install -r requirements.txt
python train_vit_mnist.py
```

Runs in about a minute on a 4-core CPU; no GPU needed.

## Results (3 epochs, CPU)

|        | test accuracy | test loss |
|--------|--------------:|----------:|
| before | 0.1046        | 2.3120    |
| after  | 0.9700        | 0.1015    |

"Before" is the randomly initialised model, so roughly chance (1 in 10).
More epochs or a larger model (`hidden_size`, `num_hidden_layers`) usually
gets above 98%.

## Colab

`vit_mnist_colab.ipynb` is the same example as a notebook, with plots of
predictions before and after training. [Open it in Google Colab](https://colab.research.google.com/github/SeninAndrew/vit-mnist-transformers/blob/main/vit_mnist_colab.ipynb),
optionally switch to a GPU runtime, then run all cells.
