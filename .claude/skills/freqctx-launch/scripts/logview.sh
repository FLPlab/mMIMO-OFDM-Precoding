#!/bin/bash
# Dernieres lignes utiles d'un log freqctx (bruit TensorFlow / CUDA retire).
# usage : logview.sh <log> [n=20]
grep -v -E 'oneDNN|cpu_feature_guard|rebuild TensorFlow|RequestsDependencyWarning|warnings\.warn\(|absl::InitializeLog|gpu_bfc_allocator|gpu_device\.cc|cuda_solvers|cuda_dnn|cuda_blas|cuda_fft|computation_placer|casting an input of type complex|^[IWE]0000 ' "$1" \
  | tail -n "${2:-20}"
