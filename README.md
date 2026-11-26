# Statistical ML Algorithms from Scratch

Implementations of core machine-learning algorithms written from first principles, completed for
CSE 6740 Computational Data Analysis at Georgia Tech (Fall 2026). Classical methods use NumPy only;
deep generative models use PyTorch without high-level model classes.

| Notebook | What's implemented | Highlights |
|---|---|---|
| [01 – K-means & EM](01-kmeans-em/kmeans_em.ipynb) | K-means (vectorized assignment/update, convergence), EM for Bernoulli mixtures | Numerically stable log-sum-exp posteriors, random restarts scored by marginal log-likelihood, fit to real 2023-24 NBA 3-point data |
| [02 – Classifiers from scratch](02-classifiers-from-scratch/classifiers_from_scratch.ipynb) | Stable softmax, multiclass logistic regression, linear SVM, RBF-kernel SVM, CART decision tree, 2-hidden-layer MLP with manual backprop, GP classifier (bonus) | Inductive-bias comparison across four datasets; on XOR, linear models stay near chance while nonlinear models reach 95–96% |
| [03 – CNN, VAE, DDPM](03-cnn-vae-ddpm/cnn_vae_ddpm.ipynb) | CNN classifier, saliency maps, variational autoencoder, U-Net DDPM (unconditional and classifier-free guidance) | 97.4% MNIST test accuracy from 5k images; pixel permutation cuts CNN accuracy 97.9% → 89.8% but barely moves an MLP |

## Running

```bash
pip install numpy scipy scikit-learn matplotlib torch torchvision
jupyter notebook
```

Notebooks were developed in Google Colab; outputs are saved so results are viewable on GitHub without re-running.
Assignment autograder tests are not included.

## Note

Problem statements and scaffolding were provided by the CSE 6740 course staff; the implementations and analysis are my own.
