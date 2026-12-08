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

50 epochs take about 13 minutes on a 4-core CPU (no GPU needed); set
`num_train_epochs=3` for a 1-minute run that reaches ~97%.

## Results (50 epochs, CPU)

|        | test accuracy | test loss |
|--------|--------------:|----------:|
| before | 0.1046        | 2.3120    |
| after  | **0.9865**    | 0.0766    |

"Before" is the randomly initialised model, so roughly chance (1 in 10).

| epoch | 3 | 10 | 20 | 35 | 50 |
|---|---:|---:|---:|---:|---:|
| test accuracy | 0.955 | 0.978 | 0.981 | 0.986 | 0.9865 |

Accuracy levels off around epoch 35 while training loss falls to ~0.0001: the
model memorises the training set. Data augmentation or smaller patches
(`patch_size=4`) are the next things to try for ~99%. A 3-epoch run gets 0.970.

## Colab

`vit_mnist_colab.ipynb` is the same example as a notebook, with plots of
predictions before and after training and a grid of every test-set mistake. [Open it in Google Colab](https://colab.research.google.com/github/SeninAndrew/vit-mnist-transformers/blob/main/vit_mnist_colab.ipynb),
optionally switch to a GPU runtime, then run all cells.

## Demo

Draw a digit and try the trained model in your browser:
https://huggingface.co/spaces/seninandrew/vit-mnist-demo
(model: https://huggingface.co/seninandrew/vit-mnist)
