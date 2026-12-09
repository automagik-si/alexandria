#!/bin/sh
set -eu
umask 077
cd /opt/alex-stt
export CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HOME=/opt/alex-stt/hf-cache
export OMP_NUM_THREADS=2 CUDA_MODULE_LOADING=LAZY
export PYTORCH_ALLOC_CONF=expandable_segments:True CUDNN_CONV_WSCAP_DBG=32
export CUBLAS_WORKSPACE_CONFIG=:4096:2
exec flock -n /opt/alex-stt/service.lock /opt/alex-stt-venv/bin/python /opt/alex-stt/supervise.py
