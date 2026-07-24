# Variational Neural Surfacing of 3D Sketches

Fork of Variational Neural Surfacing of 3D Sketches. ACM Transactions on Graphics (SIGGRAPH Asia 2025).

**Fork details**

Implemented two stages of speedups.

1. Grid dump onto CPU every iteration disabled with --slim-output
2. Pytorch native marching cubes and others, grid does not leave GPU

Results:

repeat 1/2
  running step1-upstream [r1] ...   74.6s  init  442.5ms  smooth  807.3ms
  running step2-fork-main [r1] ...   52.5s  init  224.3ms  smooth  578.4ms
  running step3-pytorch [r1] ...   41.2s  init  200.4ms  smooth  372.9ms
repeat 2/2
  running step1-upstream [r2] ...   75.0s  init  448.0ms  smooth  804.5ms
  running step2-fork-main [r2] ...   52.6s  init  225.1ms  smooth  576.5ms
  running step3-pytorch [r2] ...   41.5s  init  200.6ms  smooth  372.7ms


[**Project Page**](https://zytadam.github.io/publications/vns/) &nbsp;/ [**Paper**](https://dl.acm.org/doi/10.1145/3757377.3763900)

> [!IMPORTANT]
> **Errata — Comparison results in NeuralSketch2Surf ([Ye et al., 2025](https://hal.science/hal-05615004/))**
>
> Due to a file format I/O bug, the comparison results for our method (VNS) in the above paper are incorrect — our actual results are significantly better. We apologize for the error. Their corrected paper with the correct comparison will be provided on the authors' website. Corrected results are available below.
>
> **[View corrected VNS results](https://zytadam.github.io/vns-results/)**

![RP](assets/RP.jpg)

### 1. Requirements

Our code uses [PyTorch](https://pytorch.org/).

The code was tested with Python 3.11, torch 2.5.1, CUDA 12.1 on Ubuntu 22.04.


### 2. Reconstruction of a 3D sketch

1. Put your data (*.obj) to ./data/sdf/input, some data already exists. We recommend applying a resampling preprocessing if your sketch consists of a mass of tiny segments.

2. Switch to the folder surface_reconstruction, run ./run_sdf_recon.py to reconstruct the surface. **The script will reconstruct all shapes under the ./data/sdf/input (\*.obj) files**

```
cd surface_reconstruction
python run_sdf_recon.py
```

**Results mesh are saved in ./surface_reconstruction/log/sdf/object_name/mesh**



### Acknowledgements

This code is heavily based of [Neural Singular Hessian](https://github.com/bearprin/Neural-Singular-Hessian).

Thanks to their impressive work.

### Bibtex

```bash
@inproceedings{Zhang2025VariationalNS,
  title={Variational Neural Surfacing of 3D Sketches},
  author={Yutao Zhang and Stephanie Wang and Mikhail Bessmeltsev},
  journal={Proceedings of the SIGGRAPH Asia 2025 Conference Papers},
  year={2025},
  month=dec,
  doi={10.1145/3757377.3763900}
}
```



